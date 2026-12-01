# =========================================================================
# Copyright (C) 2025. The FuxiCTR Library. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# =========================================================================
""" This model implements the paper: Yifan Wang and Yifei Du, FLMNet:
    Self-Ensemble Distillation from Masks to Seeds for Single-Tower CTR
    Prediction, Arxiv 2025.
    [PDF] https://arxiv.org/abs/2610.26143

    This file implements the closed-form (CF) variant only. The infinite-mask
    self-ensemble behaviour of a stochastic-depth-style masked network is
    computed analytically from one clean forward pass (Prop 4.1 + Theorem 4.2):
    because every gate reads ``x_0`` only, the clean logit IS the ensemble mean,
    and the ensemble variance admits a constructive non-negative evaluation.
    No mask sampling happens at training or inference time.
"""

import math
import torch
import torch.nn.functional as F
from torch import nn
from fuxictr.pytorch.models import BaseModel
from fuxictr.pytorch.layers import FeatureEmbedding

# Exact 3-point probabilists' Gauss-Hermite rule used by the softplus
# Jensen-gap surrogate A(z_bar, V_hat) (hardcoded nodes; see FLMNet README).
GH_XI = (0.0, -math.sqrt(3.0), math.sqrt(3.0))
GH_LAMBDA = (2.0 / 3.0, 1.0 / 6.0, 1.0 / 6.0)


class GroupedLinearGate(nn.Module):
    """Coordinate-group recalibration gate ``F(x_0) = 1 + beta ⊙ (W_g x_{0,g})``.

    One square linear table ``W_g`` per coordinate group; the flattened
    embedding is split into ``fgroups`` equal-width groups (falling back to a
    single full-width table when it does not divide evenly). ``beta`` starts at
    zero so every gate is the identity at initialization. Gates always read the
    ORIGINAL ``x_0`` -- this is load-bearing: it keeps the masked ensemble mean
    closed-form (Prop 4.1).

    Args:
        width (int): Flattened embedding width ``h``.
        fgroups (int): Number of coordinate groups (linear tables). Default: ``2``.
    """

    def __init__(self, width, fgroups=2):
        super(GroupedLinearGate, self).__init__()
        self.fgroups = fgroups if width % fgroups == 0 else 1
        self.group_size = width // self.fgroups
        self.beta = nn.Parameter(torch.zeros(width))
        self.tables = nn.Parameter(torch.empty(self.fgroups, self.group_size, self.group_size))
        nn.init.xavier_normal_(self.tables)

    def forward(self, x0):
        """Compute the gate values.

        Args:
            x0 (torch.Tensor): Flattened embedding of shape ``(batch, width)``.

        Returns:
            torch.Tensor: Gate tensor of shape ``(batch, width)``.
        """
        if self.fgroups == 1:
            return 1.0 + self.beta * F.linear(x0, self.tables.squeeze(0))
        x_groups = x0.split(self.group_size, dim=-1)
        gate_groups = [
            1.0 + self.beta[i * self.group_size:(i + 1) * self.group_size]
                 * F.linear(x_groups[i], self.tables[i])
            for i in range(self.fgroups)
        ]
        return torch.cat(gate_groups, dim=-1)


class FLMNetTower(nn.Module):
    """Single-tower FLMNet backbone with the closed-form self-ensemble penalty.

    Args:
        num_fields (int): Number of feature fields ``C``.
        field_dim (int): Embedding output dim per field ``d`` (``h = C * d``).
        tower_layers (int): Number of gated layers ``L`` (1..8). Default: ``3``.
        gate_m (int): Number of gate units per field ``M``. Default: ``5``.
        kappa (float): Weight of the closed-form self-ensemble penalty. Default: ``2.0``.
        mask_rho (float): Mask drop probability ``rho`` (0 <= rho < 1). Default: ``0.1``.
        fgroups (int): Coordinate groups per gate linear table. Default: ``2``.
        fdepth (int): Field recalibration applications on ``x_0``. Default: ``2``.
    """

    def __init__(self, num_fields, field_dim, tower_layers=3, gate_m=5, kappa=2.0,
                 mask_rho=0.1, fgroups=2, fdepth=2):
        super(FLMNetTower, self).__init__()
        assert 0 <= mask_rho < 1, "mask_rho must be in [0, 1)."
        assert 1 <= tower_layers <= 8, "tower_layers must be in [1, 8]."
        self.num_fields = num_fields
        self.field_dim = field_dim
        self.width = num_fields * field_dim
        self.tower_layers = tower_layers
        self.kappa = kappa
        self.mask_rho = mask_rho
        self.omega = mask_rho / (1.0 - mask_rho) if mask_rho > 0 else 0.0
        # field recalibration: fdepth gate applications, all reading x_0
        self.recal_gates = nn.ModuleList(
            [GroupedLinearGate(self.width, fgroups) for _ in range(fdepth)])
        # one gate per tower layer, also reading x_0 only
        self.layer_gates = nn.ModuleList(
            [GroupedLinearGate(self.width, fgroups) for _ in range(tower_layers)])
        # field-local gate units: r_{l,f} = ReLU(A_l x'_{0,f} + b_l), A_l in R^{M x d}
        self.gate_A = nn.Parameter(torch.empty(tower_layers, gate_m, field_dim))
        self.gate_b = nn.Parameter(torch.zeros(tower_layers, gate_m))
        # mixer to tower width: g_l = U_l r_l + c_l, U_l in R^{h x (C*M)}
        self.mixer_U = nn.Parameter(torch.empty(tower_layers, self.width, num_fields * gate_m))
        self.mixer_c = nn.Parameter(torch.zeros(tower_layers, self.width))
        # linear readout head: z_bar = w . x_L + b_0
        self.readout_w = nn.Parameter(torch.empty(1, self.width))
        self.readout_b = nn.Parameter(torch.zeros(1))
        self.init_weights()

    def init_weights(self):
        """Xavier-initialize the tower tables and the readout head."""
        nn.init.xavier_normal_(self.gate_A)
        nn.init.xavier_normal_(self.mixer_U)
        nn.init.xavier_normal_(self.readout_w.view(1, -1))

    def forward(self, x0):
        """Single clean forward pass (plus the analytic penalty when training).

        Args:
            x0 (torch.Tensor): Flattened embedding of shape ``(batch, h)``.

        Returns:
            tuple: ``(logit, cf_penalty)`` where ``cf_penalty`` is a per-sample
                tensor when training with ``kappa > 0`` and ``None`` otherwise
                (eval/inference is a single clean forward pass).
        """
        x0p = x0
        recal_factor = 1.0
        for gate in self.recal_gates:  # F_0 = prod of fdepth gate applications
            recal_factor = recal_factor * gate(x0)
        x0p = x0 * recal_factor

        batch_size = x0.size(0)
        x = x0p
        gate_factors, mixers = [], []
        for l in range(self.tower_layers):
            gate = self.layer_gates[l](x0)  # F_l reads x_0 only
            x_field = x0p.view(batch_size, self.num_fields, self.field_dim)
            r = F.relu(torch.einsum("bfd,kd->bfk", x_field, self.gate_A[l]) + self.gate_b[l])
            g = F.linear(r.view(batch_size, -1), self.mixer_U[l]) + self.mixer_c[l]
            layer_factor = gate * (1.0 + g)  # E_l = F_l (1 + g_l)
            x = x * layer_factor
            gate_factors.append(gate)
            mixers.append((r, layer_factor))
        logit = F.linear(x, self.readout_w, self.readout_b)

        cf_penalty = None
        if self.training and self.kappa > 0:
            cf_penalty = self.closed_form_penalty(x0p, logit, gate_factors, mixers)
        return logit, cf_penalty

    def closed_form_variance(self, x0p, gate_factors, mixers):
        """Closed-form ensemble variance V_hat (Prop 4.1 + Thm 4.2).

        V_hat = V_diag + V_off evaluated in its constructive non-negative form
        (no subtraction cancellation):
          - diagonal: D_l = B_l D_{l-1} + Pi_{l-1} * gap_l with
            B_l = (1 + w)(E_l^2 + w K_l), gap_l = w E_l^2 + (1 + w) w K_l,
            Pi_l = prod E^2, K_l = (U_l ⊙ U_l)(r_l^2) ⊙ F_l^2, and
            V_diag = sum_j a_j^2 D_{L,j} with a = w ⊙ x'_0.
          - off-diagonal: per-layer prefix x suffix products of E (no division).

        Args:
            x0p (torch.Tensor): Recalibrated input ``x'_0`` of shape ``(batch, h)``.
            gate_factors (list): Per-layer gate tensors ``F_l``.
            mixers (list): Per-layer ``(r_l, E_l)`` tuples.

        Returns:
            torch.Tensor: Per-sample variance of shape ``(batch,)``.
        """
        batch_size = x0p.size(0)
        omega = self.omega
        a = self.readout_w * x0p  # (batch, h)

        # constructive diagonal recursion
        v_diag = torch.zeros_like(a)
        prefix_e2 = torch.ones_like(a)
        k_terms = []
        for l in range(self.tower_layers):
            r_l, e_l = mixers[l]
            k_l = (r_l ** 2).view(batch_size, -1) @ (self.mixer_U[l] ** 2).T * gate_factors[l] ** 2
            k_terms.append(k_l)
            e2_l = e_l ** 2
            b_l = (1.0 + omega) * (e2_l + omega * k_l)
            gap_l = omega * e2_l + (1.0 + omega) * omega * k_l
            v_diag = b_l * v_diag + prefix_e2 * gap_l
            prefix_e2 = prefix_e2 * e2_l
        v_diag = (a ** 2 * v_diag).sum(dim=-1)

        # off-diagonal: prefix x suffix products of E (no division)
        suffix = torch.ones_like(a)
        suffix_products = [None] * self.tower_layers
        for l in range(self.tower_layers - 1, -1, -1):
            suffix_products[l] = suffix
            suffix = suffix * mixers[l][1]
        prefix = torch.ones_like(a)
        v_off = torch.zeros_like(v_diag)
        for l in range(self.tower_layers):
            r_l, e_l = mixers[l]
            p_minus_l = prefix * suffix_products[l]  # product of E's over all layers except l
            q = a * p_minus_l * gate_factors[l]
            uq = q @ self.mixer_U[l]  # (batch, C*M)
            t1 = ((r_l ** 2) * (uq ** 2).view(batch_size, self.num_fields, -1)).sum(dim=(1, 2))
            t2 = ((a * p_minus_l) ** 2 * k_terms[l]).sum(dim=-1)
            v_off = v_off + omega * (t1 - t2)
            prefix = prefix * e_l

        variance = torch.clamp(v_diag + v_off, min=0.0)
        return variance

    def closed_form_penalty(self, x0p, logit, gate_factors, mixers):
        """Softplus Jensen-gap surrogate A(z_bar, V_hat) at the exact 3-point
        probabilists' Gauss-Hermite nodes (hardcoded; see README).

        Args:
            x0p (torch.Tensor): Recalibrated input ``x'_0`` of shape ``(batch, h)``.
            logit (torch.Tensor): Clean logits ``z_bar`` of shape ``(batch, 1)``.
            gate_factors (list): Per-layer gate tensors ``F_l``.
            mixers (list): Per-layer ``(r_l, E_l)`` tuples.

        Returns:
            torch.Tensor: Per-sample penalty of shape ``(batch, 1)``.
        """
        variance = self.closed_form_variance(x0p, gate_factors, mixers)
        sigma = torch.sqrt(variance).view(-1, 1)  # (batch, 1) to align with the logit
        penalty = torch.zeros_like(logit)
        for xi, lam in zip(GH_XI, GH_LAMBDA):
            penalty = penalty + lam * (F.softplus(logit + xi * sigma) - F.softplus(logit))
        return penalty


class FLMNet(BaseModel):
    """ The FLMNet model class.

    Args:
        feature_map (FeatureMap): A FeatureMap instance used to store feature specs (e.g., vocab_size).
        model_id (str): Equivalent to model class name by default, which is used in config to determine
            which model to call. Default: ``"FLMNet"``.
        gpu (int): gpu device used to load model. ``-1`` means cpu. Default: ``-1``.
        learning_rate (float): learning rate for training. Default: ``1e-3``.
        embedding_dim (int): embedding dimension of features ``d``. Default: ``10``.
        tower_layers (int): number of gated layers ``L`` (1..8). Default: ``3``.
        gate_m (int): number of gate units per field ``M`` (1..20). Default: ``5``.
        kappa (float): weight of the closed-form self-ensemble penalty. Default: ``2.0``.
        mask_rho (float): mask drop probability of the analytical ensemble. Default: ``0.1``.
        fgroups (int): coordinate groups per gate linear table. Default: ``2``.
        fdepth (int): field recalibration applications on ``x_0``. Default: ``2``.
        embedding_regularizer (str or None): regularization term used for embedding parameters. Default: ``None``.
        net_regularizer (str or None): regularization term used for network parameters. Default: ``None``.
        **kwargs: Additional keyword arguments.
    """

    def __init__(self,
                 feature_map,
                 model_id="FLMNet",
                 gpu=-1,
                 learning_rate=1e-3,
                 embedding_dim=10,
                 tower_layers=3,
                 gate_m=5,
                 kappa=2.0,
                 mask_rho=0.1,
                 fgroups=2,
                 fdepth=2,
                 embedding_regularizer=None,
                 net_regularizer=None,
                 **kwargs):
        super(FLMNet, self).__init__(feature_map,
                                     model_id=model_id,
                                     gpu=gpu,
                                     embedding_regularizer=embedding_regularizer,
                                     net_regularizer=net_regularizer,
                                     **kwargs)
        self.feature_map = feature_map
        self.embedding_dim = embedding_dim
        self.kappa = kappa
        self.embedding_layer = FeatureEmbedding(feature_map, embedding_dim)
        num_fields = feature_map.num_fields
        width = feature_map.sum_emb_out_dim()  # h = C * d, QNN pattern
        assert width % num_fields == 0, \
            "FLMNet requires a uniform embedding output dim across fields " \
            "(got width={} for {} fields).".format(width, num_fields)
        self.tower = FLMNetTower(num_fields,
                                 field_dim=width // num_fields,
                                 tower_layers=tower_layers,
                                 gate_m=gate_m,
                                 kappa=kappa,
                                 mask_rho=mask_rho,
                                 fgroups=fgroups,
                                 fdepth=fdepth)
        self.compile(kwargs["optimizer"], kwargs["loss"], learning_rate)
        self.reset_parameters()
        self.model_to_device()

    def forward(self, inputs):
        """Forward pass of FLMNet.

        Args:
            inputs: Model inputs.

        Returns:
            dict: Dictionary containing ``y_pred`` (and ``logit`` /
                ``cf_penalty`` when the closed-form branch is active).
        """
        X = self.get_inputs(inputs)
        x0 = self.embedding_layer(X, flatten_emb=True)
        logit, cf_penalty = self.tower(x0)
        return_dict = {"y_pred": self.output_activation(logit), "logit": logit}
        if cf_penalty is not None:
            return_dict["cf_penalty"] = cf_penalty
        return return_dict

    def add_loss(self, return_dict, y_true):
        """BCE-with-logits on the clean logit plus the self-ensemble penalty.

        Loss = BCEWithLogits(z_bar, y) + kappa * mean(A(z_bar, V_hat)); the
        penalty term is present only when the training-time closed-form branch
        produced it.

        Args:
            return_dict (dict): Model forward outputs.
            y_true (torch.Tensor): Ground-truth labels.

        Returns:
            torch.Tensor: Loss value.
        """
        loss = F.binary_cross_entropy_with_logits(return_dict["logit"],
                                                  y_true, reduction="mean")
        if self.training and self.kappa > 0 and "cf_penalty" in return_dict:
            loss = loss + self.kappa * return_dict["cf_penalty"].mean()
        return loss
