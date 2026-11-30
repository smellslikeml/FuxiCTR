# FLMNet validation note

## What was implemented vs the brief

- **Call site / layout**: new `model_zoo/FLMNet/` per the brief's exact layout
  (`README.md`, `config/model_config.yaml`, `config/dataset_config.yaml`,
  `fuxictr_version.py`, `run_expid.py` — the latter two copied **verbatim**
  from `model_zoo/WuKong/` —, `src/FLMNet.py`, `src/__init__.py`), plus
  `tests/unit_tests/test_flmnet_cf.py` and ONE additive row in the root
  `README.md` model table. Nothing else touched; `.github/` untouched.
- **Model**: `FLMNet(BaseModel)` following the WuKong/QNN zoo patterns —
  `FeatureEmbedding(feature_map, embedding_dim)` with flattened
  `x_0 = feature_map.sum_emb_out_dim()` (`h = C·d`, QNN pattern), `forward`
  returns a dict with sigmoid `"y_pred"` (+ `"logit"`, and `"cf_penalty"` only
  when the training-time CF branch runs), and **`add_loss` overridden** to
  `BCEWithLogits(z̄, y) + κ·mean(A(z̄, V̂))`.
- **CF math**: gates read `x_0` only (Prop 4.1); variance evaluated in the
  constructive non-negative form (diagonal recursion `D_l = B_l D_{l−1} +
  Π_{l−1}·gap_l`, off-diagonal via prefix×suffix products of `E_l`, no
  division); softplus Jensen-gap surrogate at the exact hardcoded 3-point
  probabilists' Gauss–Hermite nodes `(ξ,λ) = (0,2/3), (−√3,1/6), (+√3,1/6)`;
  CF terms computed only when `self.training and κ > 0`. No mask sampling
  anywhere; no KD variant, no weight-EMA, no diagnostics buffers (out of
  scope per brief).
- **Configs**: `Base` + `FLMNet_test` (tiny_parquet, 1 epoch, bs 32) +
  `FLMNet_default` (criteo_x1 recipe template, `dataset_id: TBD`), fixed
  `fgroups=2, fdepth=2, mask_rho=0.1, seed=110000`, embedding init std `1e-4`
  (the host `FeatureEmbedding` default initializer). The full 5-dataset recipe
  table is disclosed in `model_zoo/FLMNet/README.md`.

## Deviations / interpretation notes (all documented in `model_zoo/FLMNet/README.md`)

1. **"fgroups C×C linear tables"**: implemented as `fgroups` equal-width
   square tables over slices of the flattened embedding (which reduces to
   per-field `d×d` tables when `fgroups = C`). The brief's phrasing is only
   self-consistent in that degenerate case; the equal-width split generalizes
   it and preserves the load-bearing property that gates read `x_0` only.
2. **Loss**: the brief says `BCEWithLogits(z̄, y)`; the host `add_loss`
   contract (`self.loss_fn(y_pred, y_true)`) would apply BCE to sigmoid
   outputs. We override `add_loss` to use `binary_cross_entropy_with_logits`
   on the returned logit directly, exactly as the brief specifies.
3. **kkbox_x1 cosine-annealing phase (22+8 ep)**: the host fit loop exposes no
   LR-scheduler hook and host code is out of bounds, so the shipped config
   uses a constant LR; the deviation is disclosed in the model README.
4. **ml1m_x1 recipe**: documented in the README table; the brief's
   `dataset_config.yaml` list only includes tiny_parquet + criteo/avazu/kkbox/
   frappe blocks, so there is no `ml1m_x1` dataset block.
5. **Root README row number**: the guardrails require README edits to be
   append-only (no renumbering of existing rows), so FLMNet's row is inserted
   after QNN as "42" while the Behavior-sequence DIN row also carries 42.
   Renumbering is left to the human editor when opening the upstream PR.

## Validation — what ran, and what could NOT run in this environment

**Environment limitation (honest disclosure)**: this execution environment
has **no PyTorch installation** and its tooling gate **denies package
installation** (`pip install fuxictr[torch]==2.3.10` / `pip install torch` were
blocked before execution). `fuxictr` 2.3.10 itself is installed, and numpy is
available. Therefore:

- ❌ `pytest tests/unit_tests/test_flmnet_cf.py` — **NOT executed** (requires torch).
- ❌ CPU smoke `python run_expid.py --expid FLMNet_test` — **NOT executed** (requires torch).

These are **not** "passed" — they are unexecuted due to the environment
block above and must be run by a contributor (commands below) before merge.

To de-risk the closed-form math, the exact Theorem-4.2 formulas implemented in
`src/FLMNet.py` were mirrored 1:1 in a numpy prototype (identical recursion,
identical prefix/suffix off-diagonal terms, identical Gauss–Hermite rule,
elementwise inverted-scaled dropout masks at ρ=0.1) and validated:

```
[a] constructive vs dense: max rel diff = 5.320e-16      (recursion == materialized products)
[b] MC 3-sigma: |Vhat-mcvar|/(3*se) max = 0.768 -> PASS  (K=20000 masked forwards)
    scaled re-check: max |Vhat-mcvar|/(3se) = 0.49
[c] Prop 4.1: max |mean(clean-mask ensemble) - clean logit| = 4.3e-04
    (within MC noise of the exact equality; consistent to ~1.5 sigma of the MC mean)
[d] GH check max diff: 0.00e+00                          (exact 3-node formula)
[e] rho=0 => V_hat max abs = 0.00e+00
```

Additionally: all emitted Python files pass `python -m py_compile`, and the
shipped configs were merged with the host's own
`fuxictr.utils.load_config(config_dir, 'FLMNet_test')` and verified
(model/dataset/hyperparameters resolve correctly, including `tiny_parquet`
resolving to `../../data/` with the in-repo fixture).

### Contributor validation commands (must run with `pip install fuxictr[torch]==2.3.10`)

```bash
pytest tests/unit_tests/test_flmnet_cf.py
cd model_zoo/FLMNet && python run_expid.py --expid FLMNet_test --gpu -1
```

The `tiny_parquet` fixture (`data/tiny_parquet/` with a pre-built
`feature_map.json`, 14 categorical fields) resolves via
`config/dataset_config.yaml` (`data_root: ../../data/`, parquet format), which
skips `build_dataset` in `run_expid.py` and loads the feature map directly.

## Self-review summary

- **Call site**: no host file was modified; the integration surface is
  `fuxictr/pytorch/models/rank_model.py::BaseModel` (`forward` return-dict
  contract, `train_step -> compute_loss -> add_loss` hook, `output_activation`,
  `get_inputs`/`get_labels`) and `fuxictr/pytorch/layers/FeatureEmbedding`
  (`flatten_emb=True` flattening, `sum_emb_out_dim` width) — both used
  unmodified, mirroring `model_zoo/WuKong/src/WuKong.py` and
  `model_zoo/QNN/src/QNN.py`.
- **Brief asks vs implemented**: everything in scope implemented; deviations
  1–5 above are interpretation notes or documented limitations, not stubs.
- **Intentionally out of scope (per brief)**: KD variant, QNN-RNG-discard
  hack, custom `avazu_x1r` re-split, weight-EMA evaluation, reference
  `data.py` registries, diagnostics buffers.
- **Stubbed / incomplete (routes to follow-up)**: none in code; the two
  unexecuted validation commands above are environment-blocked follow-ups.
