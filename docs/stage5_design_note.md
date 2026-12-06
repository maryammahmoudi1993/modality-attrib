# Stage 5: porting the pipeline to scGeneScope (design note, not attempted)

Status: **not attempted.** No scGeneScope file was downloaded or opened. From
the session where this was written, the dataset host (`huggingface.co`) was not
reachable, so the Stage 0 condition "feature files have been opened and the
metadata confirms a usable cohort layout" could not be met. Everything below
is a plan built on the Stage 0 notes (`stage0_feasibility.md`), which are
themselves estimates from file sizes and the paper text.

## What would have to be true first

1. The ViT-L image features and scVI n200 RNA features (about 36 GB together)
   can be downloaded and read on a workstation with 32 GB RAM, in chunks.
2. Feature files are per cell and carry replicate, round, treatment and plate
   columns. Unverified.
3. It is known which data the scVI representation was fitted on. If it saw
   cohort C, it leaks C into the embeddings.

## Proposed cohort layout (from the Stage 0 notes)

- Representation training: replicate 1 (Round 1).
- A': replicate 2. B: replicate 3. C: Round 2.
- The authors advise against splitting Round 2 between train and test, so C
  stays whole.

## Why this is not a drop-in of the simulator experiment

- **No ground truth.** In the simulator the planted confounder is known, so a
  detection rate exists. On real data the batch structure is natural and its
  contribution to the second modality is unknown. A detection rate cannot be
  computed. What can be reported: which labels the methods assign, and whether
  methods agree.
- **Semi-synthetic option.** To keep ground truth, add a controlled batch-like
  shift to the real features of one modality (direct, proxy or orthogonal, with
  strength alpha) and run the same evaluation. This keeps real covariance
  structure and a known truth, at the price of an injected rather than natural
  effect.
- **Treatment pairs.** The data has 29 classes and this benchmark is binary.
  A pair-selection rule must be fixed before looking at any result.
- **Non-independence.** Cells inside a replicate are not independent, and there
  are five replicate pairs. Permutation tests must permute at the level of
  replicate or treatment, not cells, or significance is overstated.
- **Pairing.** Modalities are matched by treatment only, not by cell. Methods
  that need matched samples see pairing at treatment level.
- **Round 2 confounds treatment with batch** (treatments run in groups of
  seven in consecutive batches), so a C-cohort shift can come from the
  treatment itself.

## Decision

Keep the simulator results as the deliverable. Revisit Stage 5 only with a
machine that can reach the dataset, and start by opening the metadata of the
feature files before writing any code.
