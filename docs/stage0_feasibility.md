# Stage 0: feasibility and paper checks (checked 2026-12-01)

## Verdict

Using precomputed features, scGeneScope looks feasible on a workstation with
32 GB RAM, provided the files are read in chunks or backed mode. This is an
estimate from file sizes: no data file has been downloaded or opened.
It is **not** a drop-in replacement for the simulator (see "Design risks").

## scGeneScope facts

Sources: [paper](https://proceedings.neurips.cc/paper_files/paper/2025/file/ce02df43d66626bb7087ec699e20c7ea-Paper-Datasets_and_Benchmarks_Track.pdf)
(text extracted from the PDF),
[dataset](https://huggingface.co/datasets/altoslabs/scGeneScope) (file listing API),
[code](https://github.com/altoslabs/scGeneScope) (link taken from the paper; not read).

- License: CC BY-NC 4.0 (non-commercial). No access gate was seen.
- U2-OS cells, 28 compounds plus DMSO.
- 627,704 scRNA-seq profiles and 716,767 single-cell image crops.
- Five replicate pairs: three in Round 1, two in Round 2. Within a pair, one
  replicate is imaged and the other is sequenced.
- Modalities are matched by treatment only. The benchmark pairs cells at random
  within a treatment.
- Official split: one Round 1 replicate each for train, validation and
  within-experiment test; all of Round 2 is the held-out experiment test.
- PCA and scVI "fit to train" were fitted on the training replicate only.

| Component | Size (GB, 10^9 bytes) |
|---|---|
| Image features, ViT-L, both rounds | 29.5 |
| Image features, ViT-H, both rounds | 36.9 |
| Image features, ResNet-50 or ResNet-152, both rounds | 58.9 each |
| RNA features, scVI n200, both rounds | 6.9 |
| RNA features, geneformer / scGPT / UCE, both rounds | 24.8 / 27.3 / 29.5 |
| RNA features, PCA 2000, both rounds | 70.0 |
| RNA measured (`.h5ad`), both rounds | 77.9 |
| Raw image archives (26 `plate.zip` files) | 117.5 |

Smallest candidate pair: ViT-L plus scVI n200, about 36 GB. Files can be
downloaded individually. Unverified: whether feature files are per cell, which
metadata columns they carry, and which data scVI n200 was fitted on.

## Design risks

1. **Round 2 confounds treatment with batch.** Treatments were processed in
   groups of seven in consecutive batches. The authors advise against splitting
   Round 2 between train and test.
2. **Round 1 also has sub-batches** of 14 treatments each, processed on the same
   day. Whether this matters for a given treatment pair must be checked.
3. **No cell-level or sample-level pairing.** Methods that need matched samples
   (for example a cross-modal agreement statistic) only see pairing at the level
   of treatment and replicate.
4. **Few independent units.** There are five replicate pairs. Cells within a
   replicate are not independent, so cell-level permutation tests would
   overstate significance.
5. **29 classes, while this benchmark is binary.** Treatment pairs must be
   chosen by a rule fixed before looking at results.
6. **Cohorts.** A possible layout: representation training on replicate 1,
   A' = replicate 2, B = replicate 3, C = Round 2. B differs from A' only
   within one experiment, and nothing guarantees that the shift in C is a scaled
   version of the shift in B.

## Paper checks

Provenance: the DECAT and PID points come from an automated read of the arXiv
HTML pages and were not re-checked by hand. Verify them against the paper before
quoting any number.

### DECAT ([arXiv 2605.31504](https://arxiv.org/abs/2605.31504))

- Confirmed: post-hoc and model-agnostic; shared / spurious / no-signal /
  modality-specific (plus "indeterminate"); frozen embeddings; linear probes;
  permutation tests; Wasserstein quantile statistic.
- Confirmed blind spots: about 4-5% detection when the cohort shift is not
  aligned with the batch-outcome direction (rho_b = 0, a random direction);
  5-20% strict accuracy for proxy confounding (60-75% under the paper's
  conservative scoring for factorized models).
- "Validated only on TCGA and a linear simulator" needs qualification: the paper
  also lists a nonlinear sensitivity analysis and H&E-only experiments.
- **A transfer statistic (`P_transfer`) is necessary for the shared, spurious
  and modality-specific labels.** It compares probes trained on A' and on B,
  both evaluated on C. Probes, permutations and Wasserstein stability alone do
  not reproduce the decision rules.
- The spurious label requires both transfer above its null and an unstable
  Wasserstein statistic.
- Not resolved from the text read: exact formulas for the alignment statistics,
  some permutation counts, bootstrap interval level, probe settings.
- Official code exists ([dst53/DECAT](https://github.com/dst53/DECAT),
  Apache-2.0). It has not been read. `decat_lite` is an independent
  re-implementation from the paper text and must be labelled as such.

### PID ([arXiv 2302.12247](https://arxiv.org/abs/2302.12247))

- Redundancy, uniqueness and synergy: confirmed.
- The paper does not call absolute values "unreliable"; it says estimates can
  differ considerably and are most useful for relative comparison.
- It states that different representations can give very different values.
- No batch or cohort-shift treatment was found in the parts read; the
  limitations appendix was not read.
- [Official code](https://github.com/pliang279/PID) exists. No `PID-BATCH` was
  seen in its README or top-level folders. Its "Batch" estimator means
  minibatch amortization. No wider search was made, so PID-BATCH stays out of
  scope unless an official implementation is found.

### MorphoHELM ([arXiv 2605.15383](https://arxiv.org/abs/2605.15383))

Checked against text extracted from the PDF: each retrieval task is scored at
four stringency levels (no restriction, not same batch, not same source, not
same plate layout).

## Decision

Stages 1-4 use the simulator. Stage 5 is attempted only after the feature files
have been opened and the metadata confirms a usable cohort layout.
