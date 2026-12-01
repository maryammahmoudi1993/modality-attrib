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
