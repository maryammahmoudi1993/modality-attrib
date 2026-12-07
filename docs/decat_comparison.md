# decat_lite compared with the official DECAT code

Read on 2026-12-07 from `github.com/dst53/decat` at commit `7620c3a` (Apache-2.0).
Only read, never run. The paper itself could not be opened from this environment,
so everything below comes from the code and its docstrings, not from the paper.

`attrib/decat_lite.py` was written **before** reading this code, from the summary in
`stage0_feasibility.md`. It has not been changed since, so the results already
reported in the README are for that version.

## Official decision procedure (`decision/scenario_classifier.py`)

Applied per modality. Inputs are five null-referenced quantities:

- `signal_present`: a label-permutation gate (p < 0.05).
- `A_norm`: cross-modal agreement of shared embeddings for the **same patient**
  (matched pairs against mismatched pairs), against a permutation null.
- `P_transfer`: Spearman correlation, **on cohort C**, of the scores of two probes
  trained independently on A' and on B. It needs no labels from C. Bootstrap lower
  bound against a null made by retraining probes on label-shuffled A' and B.
- `D_quantile^task`: W1 distance between B and C after projecting onto the A' probe
  direction and mapping scores to quantiles of A' (ECDF of A'). Null: shuffle
  cohort membership of pooled B and C scores.
- `Delta_shared`: only for factorized models.

Order of rules:

1. `S2` (spurious): `P_transfer` above null **and** `D_quantile` **not** within null.
   Checked **before** the signal gate, so it can fire without individual signal.
2. no signal -> `S3`.
3. `S1` (shared): `A_norm` above null, `P_transfer` above null, `D_quantile` within null.
4. `S4` (modality-specific): `P_transfer` above null and `D_quantile` within null
   (and not S1, i.e. `A_norm` not above null).
5. otherwise `indeterminate`.

## Differences that matter

| Point | Official | decat_lite |
|---|---|---|
| Cross-modal evidence | `A_norm` is required for S1 | none |
| Meaning of "shared" | signal independently seen in the other modality, stable | stable and transferring only |
| Meaning of "modality-specific" | stable, transferring, **not** shared (S4) | signal that does **not** transfer to C |
| Transfer | probe agreement on C, label-free | AUC on C against C labels |
| Stability | quantile W1 on the A' probe direction, A'-referenced | class-conditional W1 on raw probe scores, two probes, Bonferroni |
| Rule order | S2 before the signal gate | signal gate first |
| Nulls | bootstrap CIs, 1000 permutations | AUC and W1 permutation p-values, 200 permutations |
| Indeterminate | fall-through | p-value band |

Consequences for the reported results:

- decat_lite's `spurious` label is the closest match to S2 (transfers but is
  unstable), so the **detection** curves are the most comparable part. They are
  still not the same test.
- decat_lite's `shared` label corresponds to official S1 **or** S4. The
  "false shared claim" rate therefore mixes two verdicts that the official method
  separates.
- decat_lite's `modality_specific` label is not S4. By the official rules a signal
  that does not transfer and has no cross-modal support ends in `indeterminate`
  (or S3). The label was a misreading on my part and the README says so.
- The official README states the blind spot itself: S2 is detectable only when the
  B-to-C shift has a component along the outcome-predictive direction. The official
  code computes the cosine between the mean shift and the probe direction
  (`_alignment_score`) for exactly this reason.

## What was done about it

`attrib/decat_aligned.py` follows the official definitions above (Spearman
`P_transfer`, A'-referenced `D_quantile`, S2-before-S3 ordering, ridge probes). It
was written by me after reading the official code, from the definitions, not copied.
It is **not** the official implementation and it is not independent of it.
decat_lite is kept unchanged so that the earlier results stay valid.
