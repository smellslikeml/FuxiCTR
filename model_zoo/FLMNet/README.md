# FLMNet

**FLMNet: Self-Ensemble Distillation from Masks to Seeds for Single-Tower CTR Prediction**
Yifan Wang and Yifei Du. [arXiv:2610.26143](https://arxiv.org/abs/2610.26143) (MIT license).

This directory implements the **closed-form (CF) variant only**. FLMNet is a
single-tower CTR model whose training objective adds a *closed-form
self-ensemble penalty*: the behaviour of a stochastic-depth-style masked
network under an infinite mask ensemble is computed analytically from one
clean forward pass — no mask sampling at training **or** inference time.

## Method summary

- **Embedding**: host `FeatureEmbedding` over categorical IDs, dim `d`;
  flattened input `x_0 ∈ R^h` with `h = C·d` (`C` = number of fields).
- **Field recalibration** (applied `fdepth` times): `x'_0 = x_0 ⊙ F_0` with
  gates `F_i = 1 + β_i ⊙ (W_i x_0)`; `W_i` are square linear tables, one per
  coordinate group (`fgroups` equal-width groups of the flattened embedding).
  `β` is zero-initialized (identity start), `W` Xavier-initialized.
- **Tower** (`L` layers of width `h`, `M = gate_m` gate units per field):
  1. field-local gate units `r_l = ReLU(A_l x'_{0,f} + b_l)`
     (einsum over `(batch, field, d) × (M, d)`),
  2. mixer to tower width `g_l = U_l r_l + c_l`,
  3. gated residual update `x_l = x_{l−1} ⊙ F_l ⊙ (1 + g_l)`, where every gate
     `F_l` **reads `x_0` only** — this is what makes the ensemble mean
     closed-form (Prop 4.1).
- **Readout**: linear head `z̄ = w · x_L + b_0`.
- **Closed-form self-ensemble penalty** (paper §4, Prop 4.1 + Thm 4.2):
  because the gates read `x_0` only, the clean logit equals the
  infinite-mask-ensemble mean. The ensemble variance `V̂ = V_diag + V_off` is
  evaluated in its constructive non-negative form (diagonal recursion
  `D_l = B_l D_{l−1} + Π_{l−1}·gap_l`; off-diagonal via prefix×suffix products
  of the layer factors `E_l = F_l(1+g_l)`, no division). The penalty is the
  softplus Jensen-gap surrogate under an exact 3-point probabilists'
  Gauss–Hermite rule:
  `A(z̄, V̂) = Σ_i λ_i·[softplus(z̄ + ξ_i√V̂) − softplus(z̄)]` with
  `(ξ, λ) = (0, 2/3), (−√3, 1/6), (+√3, 1/6)`.
- **Loss**: `BCEWithLogits(z̄, y) + κ·mean(A(z̄, V̂))`; the CF terms are computed
  only when `self.training and κ > 0` — eval/inference is a single clean
  forward pass.

## Config keys

| key | meaning | default |
|---|---|---|
| `embedding_dim` | embedding dim `d` | 10 |
| `tower_layers` | number of tower layers `L` (1..8) | 3 |
| `gate_m` | gate units per field `M` (1..20) | 5 |
| `kappa` | weight `κ` of the self-ensemble penalty | 2.0 |
| `mask_rho` | mask drop probability `ρ` | 0.1 |
| `fgroups` | coordinate groups per gate table | 2 |
| `fdepth` | recalibration applications on `x_0` | 2 |

## Benchmark recipes (CF variant)

Standard BARS splits (`criteo_x1`, `avazu_x1`, `kkbox_x1`, `frappe_x1`,
`ml1m_x1`), fixed `fgroups=2`, `fdepth=2`, `mask_rho=0.1`, embedding init
std `1e-4`, seed `110000`:

| dataset | L | M | κ | d | batch | epochs | note |
|---|---|---|---|---|---|---|---|
| criteo_x1 | 4 | 5 | 2 | 10 | 4096 | 40 | early_stop_patience=2 |
| avazu_x1 | 3 | 5 | 0.25 | 10 | 4096 | 20 | |
| kkbox_x1 | 2 | 5 | 3 | 128 | 10000 | 22+8 | see note on cosine annealing below |
| frappe_x1 | 2 | 13 | 1 | 10 | 1024 | — | FuxiCTR early-stop rule |
| ml1m_x1 | 2 | 13 | 1 | 16 | 1024 | — | FuxiCTR early-stop rule |

Notes:
- `FLMNet_default` in `config/model_config.yaml` is the config template
  carrying the criteo_x1 recipe; point `dataset_id` at the target block in
  `config/dataset_config.yaml` to run another dataset.
- The kkbox_x1 reference recipe ends with an 8-epoch cosine-annealing phase.
  The host training API has no LR-scheduler hook, so this phase is **not**
  implemented here; the shipped config uses the constant-LR schedule.

## Attribution

The FLMNet method and reference implementation are by **Yifan Wang and Yifei
Du** (MIT license, github.com/ivanna10240823-rgb/flmnet); the reference
implementation acknowledges FuxiCTR and BARS. This port re-expresses the
method on the FuxiCTR v2 PyTorch API (it does not vendor the standalone-torch
reference), implementing the CF variant only — the KD variant, the
QNN-RNG-discard reproduction hack, the custom `avazu_x1r` re-split, weight-EMA
evaluation, and diagnostics buffers are intentionally out of scope.

**Recipe disclosure**: these zoo configs run the standard BARS splits
**without** the paper's weight-EMA evaluation, so absolute metrics will **not**
match the paper exactly. Zoo results land via the [BARS leaderboard
flow](https://github.com/openbenchmark/BARS).

## How to run

```bash
cd model_zoo/FLMNet
python run_expid.py --config ./config/ --expid FLMNet_test --gpu -1
```

Numerical oracles for the closed-form math live in
`tests/unit_tests/test_flmnet_cf.py` (dense-reference parity, Monte-Carlo
variance agreement, mean-over-masks == clean forward, exact Gauss–Hermite
nodes, ρ=0 degeneracy, eval-mode single pass, shape/grad checks).
