# modality-attrib-bench

> **Question:** When a second modality helps a multimodal model, can attribution methods tell a shared batch artifact from biology?
>
> **Result:** In the main simulator run (ρ = 0.8), my DECAT-style re-implementation (`decat_lite`) flags the artifact at lower strengths than Shapley or ablation; proxy confounding is the hardest for all three.
>
> **Limitation:** Simulator only, no real data; `decat_lite` is not the official DECAT and is not compared with the attribution methods on equal terms.

A small benchmark asking: when a multimodal model benefits from a second modality,
which attribution methods can tell that the benefit comes from a shared technical
artifact (batch effect) rather than biology, and where do they fail?

Status: simulator-only results. No real data was used (see "Not done"). Everything
below the main results section ("Further runs") was added after the main run.

## What is here

| Folder | Content |
|---|---|
| `sim/` | Linear two-modality simulator: target label, batch latent, three cohorts (A', B, C) |
| `confound/` | Direct, orthogonal and proxy confounder injection |
| `models/` | Fusion MLP (concatenated input, the main model), late fusion, CCA |
| `attrib/` | Modality ablation, exact two-modality Shapley, `decat_lite`, `decat_aligned` |
| `evaluation/` | Multi-seed runner, Wilson intervals, null-calibrated thresholds, plots |
| `common/` | Seeding, config loading, self-describing result files |
| `configs/` | `sim.yaml`, `eval.yaml` (development grid), `eval_final.yaml` (main reported run), `eval_*.yaml` (further runs, see below) |
| `docs/` | Stage 0 notes, Stage 5 design note, comparison with the official DECAT code |
| `results/reports/` | Figures and tables (`detection_<hash>.png`, `summary_<hash>.md`) for each reported run |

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

The main run is about 2,700 simulations (not timed precisely; use `--jobs`).
Finished simulations are cached next to the result (`cache_<hash>.jsonl`), so an
interrupted run resumes when started again.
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
  Wasserstein stability test, a transfer test over A', B and C). It was written
  before the official code was read and is unchanged since; the paper itself could
  not be opened, and several choices are my own and marked in `attrib/decat_lite.py`.
  It flags when modality 2 is labelled `spurious`.
- **decat_aligned**: my second implementation, written after reading the official
  code (`attrib/decat_aligned.py`, differences in `docs/decat_comparison.md`). Also
  not official and not independent of it. Same flagging rule (`S2_spurious`).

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
- From `alpha = 0.2` up to where they saturate, the ordering (MLP model) is decat_lite
  above Shapley above ablation in every confounder kind. At `alpha = 0.1` only the direct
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

## Further runs (branch stage5/official-comparison)

New components: `decat_aligned` (my implementation of the official DECAT definitions,
written after reading the official code; not official, not independent), a CCA
model and a late-fusion model next to the early-fusion MLP, and a `rho = 0` setting.

**Blind-spot test, `rho = 0`** (batch carries no label information; 100 seeds;
`results/reports/summary_cf1618e71979.md`). Detection rate, permutation baseline:

| confounder | alpha | decat_lite | decat_aligned | Shapley | Ablation |
|---|---|---|---|---|---|
| direct | 0.25 | 1.00 | 1.00 | 0.07 | 0.05 |
| orthogonal | 0.25 | 0.15 | 0.08 | 0.08 | 0.07 |
| orthogonal | 1 | 0.55 | 0.32 | 0.12 | 0.09 |
| orthogonal | 4 | 0.73 | 0.56 | 0.16 | 0.10 |
| proxy | 1 | 0.54 | 0.33 | 0.05 | 0.02 |

- With `rho = 0` the attribution methods essentially do not detect the confounder
  (at most 0.16): batch carries no label credit, so the B-versus-C credit drop is
  not informative. The cohort-shift methods still detect a direct confounder
  (1.00 from `alpha = 0.25`) but do much worse for orthogonal and proxy ones.
  This reproduces the blind-spot pattern qualitatively; it is far less extreme
  than the paper's 4-5%, and my own `decat_lite` is less blind than `decat_aligned`.
- Direct confounder at `alpha = 4`: detection falls (0.48 and 0.41). Cause, checked
  with `decat_aligned` on modality 2 alone (60 seeds): the batch term has variance
  16 along the signal direction against a label signal of 0.5, so probes fitted on A'
  and B are noisy and agree little on C (Spearman 0.38 against a null bound of 0.41
  at 1000 samples per cohort). It is a power loss from sample size, not a flaw in the
  rule: S2 rate is 0.33 at n=1000, 0.88 at 2000 and 1.00 at 4000 and 8000. The
  labels move to `indeterminate` and `no_signal`, not to `shared`.
  `decat_lite` behaves the same way (spurious rate 0.47, 0.97, 1.00, 1.00 at the
  same four sizes; 60 seeds), so the drop is not specific to `decat_aligned`. The
  4000-sample run below confirms it.

**Same blind-spot test with 4000 samples per cohort** (60 seeds;
`configs/eval_blindspot_rho0_n4000.yaml`, `results/reports/summary_4cdae2baf1e1.md`).
Direct confounder at `alpha = 4`: decat_lite 1.00 and decat_aligned 1.00 (0.48 and
0.41 with 1000 samples), so that drop was a sample-size effect. What did not go away:
orthogonal confounders still plateau well below 1 (decat_lite 0.67, decat_aligned
0.47 at `alpha = 4`), so the blind spot itself is not a sample-size artefact; Shapley
and ablation stay at 0.15 to 0.17. The proxy confounder still falls at `alpha = 4`
(0.48 and 0.37, from 0.73 and 0.63 at `alpha = 1`). This is **not** the direct-case
mechanism. Checked with `decat_aligned` on modality 2 alone (`rho = 0`, 60 seeds,
1000 samples): for proxy the transfer test passes at every alpha (CI lower bound
0.91 against a null bound of 0.41), so the probes are fine; what fails is the
quantile-shift test, whose statistic sits at the null (0.021 to 0.026 against a null
bound of 0.029). The proxy moves by `2 * proxy_corr = 1` batch standard deviations
whatever `alpha` is, and the probe only sees the part of it along the label
direction, so the shift is barely visible. Most runs get `S4_modality_specific`
(37 to 48 of 60) rather than spurious. More samples do not fix it (S2 rate 0.20, 0.43,
0.27 at 1000, 2000, 4000 samples; noisy at 60 seeds). Why the rate falls with alpha
(0.38, 0.33, 0.20 at alpha 1, 2, 4) I did not establish.

**Intermediate `rho = 0.4`** (60 seeds, 1000 samples;
`configs/eval_rho04.yaml`, `results/reports/summary_b5586b8e3d37.md`). Orthogonal
confounder, detection rate at `alpha = 1` (permutation baseline):

| rho | decat_lite | decat_aligned | Shapley | Ablation |
|---|---|---|---|---|
| 0 (100 seeds) | 0.55 | 0.32 | 0.12 | 0.09 |
| 0.1 (60 seeds) | 0.97 | 0.72 | 0.12 | 0.10 |
| 0.2 (60 seeds) | 1.00 | 1.00 | 0.22 | 0.13 |
| 0.4 (60 seeds) | 1.00 | 1.00 | 0.78 | 0.70 |

At `rho = 0.4` the orthogonal blind spot is already gone for both cohort-shift
methods (1.00 from `alpha = 0.5` for decat_lite, 0.98 for decat_aligned), while
Shapley and ablation recover gradually (orthogonal: Shapley 0.30, 0.78, 0.93 at
`alpha` 0.5, 1, 2). So in this simulator the blind spot of the cohort-shift methods needs batch to
be almost exactly unrelated to the label: decat_lite already reaches 0.97 at
`rho = 0.1` and decat_aligned 1.00 at `rho = 0.2` (`results/reports/summary_13382407517f.md`
and `summary_6e72a6250f47.md`, orthogonal and proxy only). The attribution methods
recover much more slowly (Shapley 0.12, 0.22, 0.78 at `rho` 0.1, 0.2, 0.4). The
proxy confounder stays the hardest (decat_lite 0.82 at `alpha = 1`, Shapley 0.22,
ablation 0.08). False alarms at `alpha = 0`: 0.02 to 0.08. The `rho = 0` row
comes from a larger run (100 seeds, `alpha` grid up to 4), the others from 60 seeds.
The jump between `rho = 0` and `0.1` is steep but smooth underneath. Checked with
`decat_aligned` on modality 2 alone (orthogonal, `alpha = 1`, 60 seeds, 1000 samples),
for `rho` = 0, 0.02, 0.05, 0.1, 0.2: spurious rate 0.30, 0.40, 0.50, 0.85, 0.98; cosine
between the A' probe and the batch direction 0.04, 0.05, 0.07, 0.11, 0.20; quantile-shift
statistic 0.025, 0.028, 0.036, 0.056, 0.100 against a null bound of 0.029. A small
batch-label correlation lets the probe pick up the batch direction in proportion to
`rho`, and the statistic crosses its null bound at `rho` of about 0.02 to 0.05. The
`rho = 0` point sits just below that bound, so it is not a separate regime.
The same check for `decat_lite` (same setting, 60 seeds, 200 permutations): spurious
rate 0.55, 0.53, 0.75, 0.98, 1.00 for `rho` = 0, 0.02, 0.05, 0.1, 0.2; mean class-conditional
W1 0.129, 0.137, 0.163, 0.236, 0.430; median stability p-value 0.030, 0.025, 0.010,
0.010, 0.010 (flag needs p < 0.05). Same picture, smooth in `rho` and already about
half-way at `rho = 0`, which fits `decat_lite` being less blind than `decat_aligned`
there. Mean AUC of the probes is flat (0.75), so the change is in the shift statistic,
not in how well the probes predict the label. The proxy confounder rises with `rho` too but stays well below 1 for
Shapley and ablation.

**decat_lite against decat_aligned, `rho = 0.8`** (60 seeds;
`results/reports/summary_2721b18fc77d.md`). Both detect direct confounding from
`alpha = 0.1` to `0.2`. For orthogonal and proxy confounders decat_aligned is a
little less sensitive (orthogonal at `alpha = 0.2`: 0.72 against 0.55; proxy at
`alpha = 0.3`: 0.33 against 0.20), with intervals that overlap in several cells.
Attribution methods are slower than both (proxy at `alpha = 1`: Shapley 0.77,
ablation 0.57). False alarm 0.02 to 0.08.

**Other models** (50 seeds, `results/reports/summary_483678604bc4.md` late fusion,
`summary_494056b50115.md` CCA): the overall pattern is the same. Shapley above
ablation holds clearly only for the MLP; differences elsewhere are mostly inside
the noise (interval half-width about 0.12).

## Limitations

- One linear simulator, one set of parameters (`rho`, `shift`, dimensions, noise).
  Nothing here says how the methods behave on real data.
- I designed the simulator, the confounder kinds, `decat_lite` and the detection
  rules. The results say nothing about the official DECAT method.
- The paper's blind spot for shifts orthogonal to the outcome direction is not
  visible at `rho = 0.8` (batch is then predictive of the label and the probe picks
  up the batch direction). It is visible at `rho = 0`; see "Further runs" below.
- `decat_lite`'s `modality_specific` label is not the official S4; see
  [docs/decat_comparison.md](docs/decat_comparison.md).
- Ablation and Shapley thresholds come from simulations at `alpha = 0` with known
  confounder kind and known simulator; a real analysis would not have those.
- Multiple testing across the two modalities is not corrected.

## Not done

- Reading the DECAT paper itself (arXiv not reachable); the official code was read
  instead (`docs/decat_comparison.md`).
- **Stage 5 (real paired data, scGeneScope)**: not attempted. The dataset host was
  not reachable from the environment, so no feature file was opened. See
  [docs/stage5_design_note.md](docs/stage5_design_note.md).
- **PID-BATCH**: no official implementation was found (Stage 0), so not included.
- `data/` contains no loaders.

## Reproducibility

Every config carries an integer `seed`. Each random component gets its own
generator, and every result file stores the config that produced it.

## Notes

- [Stage 0: scGeneScope feasibility and paper checks](docs/stage0_feasibility.md)
- [Stage 5 design note](docs/stage5_design_note.md)
