# modality-attrib-bench

A small benchmark asking: when a multimodal model benefits from a second modality,
which attribution methods can tell that the benefit comes from a shared technical
artifact (batch effect) rather than biology, and where do they fail?

Status: simulator-only results. No real data was used (see "Not done").

## What is here

| Folder | Content |
|---|---|
| `sim/` | Linear two-modality simulator: target label, batch latent, three cohorts (A', B, C) |
| `confound/` | Direct, orthogonal and proxy confounder injection |
| `models/` | Fusion MLP (concatenated input; not a strict late-fusion network) |
| `attrib/` | Modality ablation, exact two-modality Shapley, `decat_lite` |
| `evaluation/` | Multi-seed runner, Wilson intervals, null-calibrated thresholds, plots |
| `common/` | Seeding, config loading, self-describing result files |
| `configs/` | `sim.yaml`, `eval.yaml` (development grid), `eval_final.yaml` (reported run) |
| `docs/` | Stage 0 notes, Stage 5 design note |
| `results/reports/` | Reviewed figure and table for the reported run |

## Setup and reproduction

```bash
python -m venv .venv
.venv/Scripts/activate      # Linux/macOS: source .venv/bin/activate
pip install -e ".[dev]"
pytest
```

```bash
python -m evaluation.run --config configs/eval_final.yaml --out results/runs --jobs 4
python -m evaluation.plots results/runs/<hash>.json --out results/reports
```

The reported run is about 2,700 simulations (not timed precisely; use `--jobs`).
Results are seeded and do not depend on `--jobs`; the result file stores the config that produced it and is
named by its hash. Exact numbers can still differ slightly across machines or
library versions (the MLP uses BLAS routines).

## Simulator

For label y in {0, 1}, s = 2y - 1:

- batch latent `b = shift + rho * s + sqrt(1 - rho^2) * noise`
- modality 1: `beta1 * s * u1 + noise` (biology only)
- modality 2: `beta2 * s * u2 + alpha * b * v2 + noise` (biology plus batch)

`alpha` is how strongly modality 2 depends on batch. A' and B share the batch-label
association `rho = 0.8`. Cohort C has the batch mean moved by `shift = 2` and the
association removed (`rho_c = 0`). Confounder kinds (this project's own,
simplified definitions):

- **direct**: batch moves modality 2 along the outcome direction `u2`.
- **orthogonal**: batch moves modality 2 along a direction orthogonal to `u2`.
- **proxy**: batch reaches modality 2 only through a noisy proxy (correlation 0.5).

## Methods

Ground truth: modality 2 is confounded if and only if `alpha > 0`.

- **Ablation / Shapley**: a fusion MLP is trained on A'. The coalition value is the
  AUC with absent modalities replaced by a baseline (zero, mean or permutation).
  Statistic: modality 2's credit on B minus its credit on C. A method flags when the
  statistic exceeds the 95th percentile of the same statistic over 100 separate
  runs at `alpha = 0`.
- **decat_lite**: **my own re-implementation, not the official DECAT.** Written from
  a summary of the paper text (probes, label-permutation tests, a quantile
  Wasserstein stability test, a transfer test over A', B and C). The official code
  was not read, the paper itself could not be opened, and several choices are my
  own and marked in `attrib/decat_lite.py`. It flags when modality 2 is labelled
  `spurious`.

## Results (simulator, 100 seeds per cell)

![Detection rate against alpha](results/reports/detection_dd1954e0ac66.png)

Full table with intervals: `results/reports/summary_dd1954e0ac66.md`. Selected cells
(permutation baseline; detection rate, 95% Wilson interval in the table file):

| confounder | alpha | decat_lite | Shapley | Ablation |
|---|---|---|---|---|
| direct | 0 (false alarms) | 0.04 | 0.08 | 0.05 |
| direct | 0.1 | 1.00 | 0.41 | 0.22 |
| orthogonal | 0.1 | 0.12 | 0.12 | 0.10 |
| orthogonal | 0.2 | 0.75 | 0.22 | 0.15 |
| proxy | 0.3 | 0.39 | 0.18 | 0.06 |
| proxy | 1.0 | 1.00 | 0.82 | 0.59 |

What the data supports, within this simulator:

- For direct and orthogonal confounders all three methods reach at least 0.96 from
  `alpha = 0.6` up. For the proxy confounder Shapley (0.96) and ablation (0.87) are
  still short at `alpha = 2`; proxy confounding is the hardest for all methods.
- From `alpha = 0.2` up to where they saturate, the ordering is decat_lite above
  Shapley above ablation in every confounder kind. At `alpha = 0.1` only the direct
  confounder is clearly flagged (decat_lite 1.00); orthogonal sits at 0.10 to 0.12 and
  proxy at 0.03 to 0.05.
- False alarm rates at `alpha = 0` are 0.03 to 0.08, consistent with the nominal
  0.05. A control (decat_lite calling the batch-free modality 1 "spurious") gave
  0.06.
- An artefact called genuine: at `alpha = 0.3` with a proxy confounder, decat_lite
  labels modality 2 `shared` in 61% of runs; Shapley and ablation do not flag it in
  82% and 94%.
- Baselines: zero and mean agree within 0.02 in every cell; the permutation baseline
  differs from them by up to 0.14 (Shapley) and 0.12 (ablation).
- decat_lite is not compared on equal terms with the attribution methods: it tests
  the shift of its own probes' scores directly, while ablation and Shapley only see
  the shift as a change in credit.

## Limitations

- One linear simulator, one set of parameters (`rho`, `shift`, dimensions, noise).
  Nothing here says how the methods behave on real data.
- I designed the simulator, the confounder kinds, `decat_lite` and the detection
  rules. The results say nothing about the official DECAT method.
- The paper reports a blind spot for confounder shifts orthogonal to the outcome
  direction (about 4-5% detection). That was **not** reproduced for large `alpha`
  here: because `rho = 0.8` makes batch predictive of the label in A' and B, the
  probe learns the batch direction. A weak version of the gap appears at small
  `alpha` (orthogonal 0.12 against direct 1.00 at `alpha = 0.1`). Testing the
  blind spot properly needs a setting where batch is not predictive of the label.
- The meaning of the `modality_specific` label is my interpretation.
- Ablation and Shapley thresholds come from simulations at `alpha = 0` with known
  confounder kind and known simulator; a real analysis would not have those.
- Multiple testing across the two modalities is not corrected.

## Not done

- **Stage 5 (real paired data, scGeneScope)**: not attempted. The dataset host was
  not reachable from the environment, so no feature file was opened. See
  [docs/stage5_design_note.md](docs/stage5_design_note.md).
- **CCA baseline** (listed in the original plan): not implemented.
- **PID-BATCH**: no official implementation was found (Stage 0), so not included.
- `data/` contains no loaders.

## Reproducibility

Every config carries an integer `seed`. Each random component gets its own
generator, and every result file stores the config that produced it.

## Notes

- [Stage 0: scGeneScope feasibility and paper checks](docs/stage0_feasibility.md)
- [Stage 5 design note](docs/stage5_design_note.md)
