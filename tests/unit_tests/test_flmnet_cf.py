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
""" Numerical oracles for the FLMNet closed-form self-ensemble penalty.

These tests validate the closed-form math (Prop 4.1 + Theorem 4.2 of
arXiv:2610.26143) on synthetic tensors, no datasets required:
  a. analytic V_hat vs a dense, slow reference that materializes all products,
  b. analytic V_hat vs the Monte-Carlo variance of masked forwards (3 sigma),
  c. Monte-Carlo mean over masks == clean forward logit (Prop 4.1),
  d. exact 3-point probabilists' Gauss-Hermite surrogate values,
  e. rho = 0 degeneracy (V_hat = 0 and penalty = 0),
  f. eval-mode single clean pass (closed-form branch not executed),
  g. full-model shapes, finite training loss and gradient flow through the
     host BaseModel interface.
"""

import os
import math
import importlib.util

import pytest

try:
    import torch
    import torch.nn.functional as F
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

if HAS_TORCH:
    # Exercise pre-existing package modules, not only the new zoo code.
    import fuxictr
    from fuxictr.pytorch.models import BaseModel
    from fuxictr.pytorch.layers import FeatureEmbedding
    from fuxictr.pytorch.torch_utils import seed_everything

    _mod_path = os.path.abspath(os.path.join(
        os.path.dirname(__file__), "..", "..", "model_zoo", "FLMNet", "src", "FLMNet.py"))
    _spec = importlib.util.spec_from_file_location("flmnet_zoo", _mod_path)
    flmnet_mod = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(flmnet_mod)

NUM_FIELDS = 4
FIELD_DIM = 5
BATCH = 8
TOWER_LAYERS = 3
GATE_M = 6
MASK_RHO = 0.1
MC_SAMPLES = 2000


class MockFeatureMap:
    """Minimal FeatureMap stand-in: C categorical fields with uniform dim d."""

    def __init__(self, num_fields=NUM_FIELDS, embedding_dim=FIELD_DIM):
        self.dataset_id = "tiny_test"
        self.labels = ["clk"]
        self.group_id = None
        self.num_fields = num_fields
        self.default_emb_dim = embedding_dim
        self.features = {
            "field_{}".format(i): {"source": "user", "type": "categorical",
                                   "vocab_size": 20 + i, "padding_idx": 0}
            for i in range(num_fields)
        }

    def sum_emb_out_dim(self, feature_source=[]):
        return self.num_fields * self.default_emb_dim


def build_model(tmp_path, **overrides):
    params = {
        "optimizer": "adam",
        "loss": "binary_crossentropy",
        "model_root": str(tmp_path),
        "metrics": ["AUC"],
        "verbose": 0,
        # must match MockFeatureMap.default_emb_dim so the flattened width adds up
        "embedding_dim": FIELD_DIM,
    }
    params.update(overrides)
    model = flmnet_mod.FLMNet(MockFeatureMap(), **params)
    # the host ``fit`` loop sets this before any train_step call (default 10.0)
    model._max_gradient_norm = 10.0
    return model


def perturb_gate_betas(tower, scale=0.1, seed=77):
    """Move gate betas off their zero init so F_l != 1 in the oracle tests."""
    gen = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for gate in list(tower.recal_gates) + list(tower.layer_gates):
            gate.beta.add_(torch.randn(gate.beta.shape, generator=gen) * scale)


def make_inputs(batch=BATCH, seed=2024):
    gen = torch.Generator().manual_seed(seed)
    inputs = {
        "field_{}".format(i): torch.randint(1, 20 + i, (batch,), generator=gen)
        for i in range(NUM_FIELDS)
    }
    inputs["clk"] = torch.randint(0, 2, (batch,), generator=gen).float()
    return inputs


def capture_tower_internals(tower):
    """Run a clean forward while recording the real CF intermediates."""
    captured = {}
    orig_variance = tower.closed_form_variance

    def spy(x0p, gate_factors, mixers):
        captured["x0p"] = x0p.detach().clone()
        captured["gate_factors"] = [g.detach().clone() for g in gate_factors]
        captured["mixers"] = [(r.detach().clone(), e.detach().clone()) for r, e in mixers]
        return orig_variance(x0p, gate_factors, mixers)

    tower.closed_form_variance = spy
    return captured


def dense_reference_variance(tower, x0p, gate_factors, mixers):
    """Slow per-element Theorem-4.2 evaluation that materializes the products."""
    omega = tower.omega
    batch, width = x0p.shape
    a = tower.readout_w * x0p
    e_stack = torch.stack([e for _, e in mixers], dim=0)          # (L, B, h)
    k_stack = torch.stack([
        (r ** 2).view(batch, -1) @ (tower.mixer_U[l] ** 2).T * gate_factors[l] ** 2
        for l, (r, _) in enumerate(mixers)], dim=0)               # (L, B, h)

    # diagonal: materialize prod B and prod E^2 per coordinate
    b_stack = (1.0 + omega) * (e_stack ** 2 + omega * k_stack)
    prod_b = b_stack.prod(dim=0)
    prod_e2 = (e_stack ** 2).prod(dim=0)
    v_diag = (a ** 2 * (prod_b - prod_e2)).sum(dim=-1)

    # off-diagonal: materialize the product of E's over all layers except l
    v_off = torch.zeros(batch)
    for l in range(tower.tower_layers):
        keep = [t for t in range(tower.tower_layers) if t != l]
        p_minus_l = e_stack[keep].prod(dim=0)
        r_l = mixers[l][0]
        q = a * p_minus_l * gate_factors[l]
        uq = q @ tower.mixer_U[l]
        t1 = ((r_l ** 2) * (uq ** 2).view(batch, tower.num_fields, -1)).sum(dim=(1, 2))
        t2 = ((a * p_minus_l) ** 2 * k_stack[l]).sum(dim=-1)
        v_off = v_off + omega * (t1 - t2)
    return v_diag + v_off


def masked_logit_samples(tower, x0, num_samples, rho, seed=1234):
    """Monte-Carlo masked forwards (elementwise inverted-scaled masks)."""
    gen = torch.Generator().manual_seed(seed)
    scale = 1.0 / (1.0 - rho)
    samples = []
    for _ in range(num_samples):
        recal = 1.0
        for gate in tower.recal_gates:
            recal = recal * gate(x0)
        x0p = x0 * recal
        x = x0p
        for l in range(tower.tower_layers):
            gate_f = tower.layer_gates[l](x0)
            x_field = x0p.view(x0.size(0), tower.num_fields, tower.field_dim)
            r = F.relu(torch.einsum("bfd,kd->bfk", x_field, tower.gate_A[l]) + tower.gate_b[l])
            n = torch.where(torch.rand(r.shape, generator=gen) < rho,
                            torch.zeros(()), torch.ones(()) * scale)
            m = torch.where(torch.rand(gate_f.shape, generator=gen) < rho,
                            torch.zeros(()), torch.ones(()) * scale)
            g = F.linear((n * r).view(x0.size(0), -1), tower.mixer_U[l]) + tower.mixer_c[l]
            x = m * x * gate_f * (1.0 + g)
        samples.append(F.linear(x, tower.readout_w, tower.readout_b).squeeze(-1))
    return torch.stack(samples, dim=0)  # (K, B)


@pytest.mark.skipif(not HAS_TORCH, reason="PyTorch is not available")
class TestFLMNetClosedForm:

    @pytest.fixture
    def tower_and_internals(self, tmp_path):
        seed_everything(2024)
        model = build_model(tmp_path, tower_layers=TOWER_LAYERS, gate_m=GATE_M,
                            mask_rho=MASK_RHO)
        perturb_gate_betas(model.tower)
        model.train()
        x0 = torch.randn(BATCH, model.tower.width) * 0.5
        captured = capture_tower_internals(model.tower)
        logit, penalty = model.tower(x0)
        return model, model.tower, x0, logit, penalty, captured

    def test_variance_matches_dense_reference(self, tower_and_internals):
        """(a) analytic V_hat vs dense materialized products, within 1%."""
        _, tower, _, _, _, captured = tower_and_internals
        v_hat = tower.closed_form_variance(captured["x0p"],
                                           captured["gate_factors"],
                                           captured["mixers"])
        v_ref = dense_reference_variance(tower, captured["x0p"],
                                         captured["gate_factors"], captured["mixers"])
        assert torch.allclose(v_hat, v_ref, rtol=0.01,
                              atol=1e-4 * v_ref.abs().max().item())

    def test_variance_matches_monte_carlo(self, tower_and_internals):
        """(b) analytic V_hat within 3 sigma of the masked-ensemble variance."""
        _, tower, x0, _, _, captured = tower_and_internals
        v_hat = tower.closed_form_variance(captured["x0p"],
                                           captured["gate_factors"],
                                           captured["mixers"])
        samples = masked_logit_samples(tower, x0, MC_SAMPLES, MASK_RHO)
        mc_var = samples.var(dim=0)
        mc_se = mc_var * math.sqrt(2.0 / MC_SAMPLES)  # std error of the variance estimate
        assert ((v_hat - mc_var).abs() <= 3.0 * mc_se + 1e-8).all()

    def test_mean_over_masks_equals_clean_forward(self, tower_and_internals):
        """(c) Prop 4.1: the clean logit is the mean over the mask ensemble."""
        _, tower, x0, logit, _, _ = tower_and_internals
        samples = masked_logit_samples(tower, x0, MC_SAMPLES, MASK_RHO)
        mc_mean = samples.mean(dim=0)
        mc_se = samples.std(dim=0) / math.sqrt(MC_SAMPLES)
        assert ((mc_mean - logit.squeeze(-1)).abs() <= 4.0 * mc_se + 1e-6).all()

    def test_gauss_hermite_surrogate_exact(self, tower_and_internals, monkeypatch):
        """(d) with softplus mocked as z^2, the 3-node surrogate equals sigma^2
        exactly, i.e. sum_i lam_i*xi_i^2 = 1 and sum_i lam_i*xi_i = 0."""
        _, tower, _, logit, _, captured = tower_and_internals
        variance = tower.closed_form_variance(captured["x0p"],
                                              captured["gate_factors"],
                                              captured["mixers"])
        monkeypatch.setattr(torch.nn.functional, "softplus", lambda t: t * t)
        penalty = tower.closed_form_penalty(captured["x0p"], logit,
                                            captured["gate_factors"],
                                            captured["mixers"])
        assert torch.allclose(penalty.squeeze(-1), variance, rtol=1e-5, atol=1e-8)

    def test_gauss_hermite_formula_literal(self, tower_and_internals):
        """(d) the penalty equals the literal 3-point GH sum with real softplus."""
        _, tower, _, logit, _, captured = tower_and_internals
        variance = tower.closed_form_variance(captured["x0p"],
                                              captured["gate_factors"],
                                              captured["mixers"])
        sigma = torch.sqrt(variance).view(-1, 1)
        expected = torch.zeros_like(logit)
        for xi, lam in zip(flmnet_mod.GH_XI, flmnet_mod.GH_LAMBDA):
            expected = expected + lam * (F.softplus(logit + xi * sigma) - F.softplus(logit))
        penalty = tower.closed_form_penalty(captured["x0p"], logit,
                                            captured["gate_factors"],
                                            captured["mixers"])
        assert torch.allclose(penalty, expected, rtol=1e-6, atol=1e-8)

    def test_variance_is_non_negative(self, tower_and_internals):
        """Constructive form: V_hat >= 0 with perturbed (non-identity) gates."""
        _, tower, _, _, _, captured = tower_and_internals
        v_hat = tower.closed_form_variance(captured["x0p"],
                                           captured["gate_factors"],
                                           captured["mixers"])
        assert (v_hat >= 0).all()

    def test_rho_zero_is_degenerate(self, tmp_path):
        """(e) rho = 0 => V_hat = 0 and penalty = 0."""
        seed_everything(2024)
        model = build_model(tmp_path, tower_layers=TOWER_LAYERS, gate_m=GATE_M,
                            mask_rho=0.0)
        perturb_gate_betas(model.tower)
        model.train()
        x0 = torch.randn(BATCH, model.tower.width) * 0.5
        logit, penalty = model.tower(x0)
        assert penalty is not None
        assert penalty.abs().max().item() < 1e-12
        captured = capture_tower_internals(model.tower)
        model.tower(x0)
        v_hat = model.tower.closed_form_variance(captured["x0p"],
                                                 captured["gate_factors"],
                                                 captured["mixers"])
        assert v_hat.abs().max().item() < 1e-12

    def test_eval_mode_is_single_clean_pass(self, tmp_path, monkeypatch):
        """(f) eval forward never executes the closed-form branch."""
        seed_everything(2024)
        model = build_model(tmp_path)
        model.eval()

        def forbidden(*args, **kwargs):
            raise AssertionError("closed-form branch executed in eval mode")

        monkeypatch.setattr(model.tower, "closed_form_penalty", forbidden)
        inputs = make_inputs()
        with torch.no_grad():
            return_dict = model(inputs)
        assert "cf_penalty" not in return_dict
        assert return_dict["y_pred"].shape == (BATCH, 1)


@pytest.mark.skipif(not HAS_TORCH, reason="PyTorch is not available")
class TestFLMNetModelIntegration:
    """Exercise the new model through the pre-existing BaseModel interface."""

    def test_model_builds_on_host_api(self, tmp_path):
        model = build_model(tmp_path)
        assert isinstance(model, BaseModel)
        assert isinstance(model.embedding_layer, FeatureEmbedding)
        assert model.tower.width == NUM_FIELDS * FIELD_DIM

    def test_training_step_shapes_loss_and_grads(self, tmp_path):
        seed_everything(2024)
        model = build_model(tmp_path, tower_layers=TOWER_LAYERS, gate_m=GATE_M,
                            kappa=2.0, mask_rho=MASK_RHO)
        perturb_gate_betas(model.tower)  # beta=0 init gives tables exactly-zero grad
        model.train()
        inputs = make_inputs(batch=16)
        y_true = model.get_labels(inputs)

        return_dict = model.forward(inputs)
        assert return_dict["y_pred"].shape == (16, 1)
        assert "cf_penalty" in return_dict

        loss = model.compute_loss(return_dict, y_true)
        assert torch.isfinite(loss).item()

        # add_loss = BCEWithLogits(logit, y) + kappa * mean(cf_penalty)
        expected = F.binary_cross_entropy_with_logits(
            return_dict["logit"], y_true, reduction="mean") \
            + model.tower.kappa * return_dict["cf_penalty"].mean()
        assert torch.allclose(loss, expected, rtol=1e-6)

        loss.backward()
        # grads flow to the kappa-relevant tower params and to the embedding
        for name in ["gate_A", "mixer_U", "readout_w"]:
            param = getattr(model.tower, name)
            assert param.grad is not None and param.grad.abs().sum().item() > 0, name
        gate_param = model.tower.layer_gates[0].tables
        assert gate_param.grad is not None and gate_param.grad.abs().sum().item() > 0
        emb_weight = model.embedding_layer.embedding_layer.embedding_layers["field_0"].weight
        assert emb_weight.grad is not None and emb_weight.grad.abs().sum().item() > 0

    def test_train_step_runs(self, tmp_path):
        seed_everything(2024)
        model = build_model(tmp_path)
        model.train()
        inputs = make_inputs(batch=16)
        loss = model.train_step(inputs)
        assert torch.isfinite(loss).item()
