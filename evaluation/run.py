"""Evaluation: how often does each method flag the planted batch confounder?

For every (confounder kind, alpha, seed) one simulation is drawn, one fusion
model is trained on cohort A', and every method produces a verdict about
modality 2 (the modality that depends on batch when alpha > 0).

Methods and their detection rule
--------------------------------
decat_lite          flags when modality 2 is labelled "spurious".
ablation_<base>     statistic S = drop_2 on B  minus  drop_2 on C.
shapley_<base>      statistic S = phi_2  on B  minus  phi_2  on C.

For ablation and Shapley a statistic alone is not a verdict, so a threshold is
set from separate runs at alpha = 0 (different seeds from the evaluation
seeds): the ``threshold_level`` quantile of S. The method flags when S exceeds
it. B is an in-distribution cohort and C the shifted one, so S measures how
much of modality 2's credit disappears under the batch shift.

Reported rates (all with Wilson intervals over seeds)
----------------------------------------------------
detection            share of runs flagged. At alpha = 0 this is the false
                     alarm rate.
false_shared_claim   only for alpha > 0. For decat_lite: share labelled
                     "shared" (the artefact is called genuine). For the
                     threshold methods: share NOT flagged. The two are not the
                     same event: decat_lite has other non-flag labels.
"""

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from attrib.ablation import ablation
from attrib.decat_aligned import cross_modal_agreement, decat_aligned
from attrib.decat_lite import decat_lite
from attrib.shapley import shapley_two
from attrib.value import ValueFn
from common.repro import config_hash, load_config, save_result, spawn_rngs
from evaluation.metrics import null_threshold, rate
from models.cca import CCAShared
from models.factory import make_model
from sim.simulator import SimConfig, simulate

# Streams here must differ from the simulator's: spawn_rngs derives children
# positionally from the seed, so reusing the sim seed would reuse its streams.
_EVAL_SEED_OFFSET = 1_000_003
_STREAMS = ["perm", "decat"]


def run_one(cfg: dict, confounder: str, alpha: float, seed: int) -> dict:
    """One simulation, one trained model, all methods."""
    sim = simulate(SimConfig(seed=seed, alpha=alpha, confounder=confounder, **cfg["sim"]))
    A, B, C = (sim.cohorts[k] for k in ("A_prime", "B", "C"))
    rngs = spawn_rngs(seed + _EVAL_SEED_OFFSET, _STREAMS)
    model = make_model(cfg.get("model", "fusion_mlp"), seed).fit(A.X1, A.X2, A.y)
    ref_means = (A.X1.mean(axis=0), A.X2.mean(axis=0))

    stats: dict[str, float] = {}
    auc_full = {}
    for base in cfg["baselines"]:
        phi2, drop2 = {}, {}
        for name, cohort in (("B", B), ("C", C)):
            value = ValueFn(
                model=model,
                X1=cohort.X1,
                X2=cohort.X2,
                y=cohort.y,
                baseline=base,
                ref_means=ref_means,
                rng=rngs["perm"],
                n_perm=cfg["n_perm_shapley"],
            )
            phi2[name] = shapley_two(value)["phi_2"]
            ab = ablation(value)
            drop2[name] = ab["drop_2"]
            auc_full[name] = ab["v_full"]
        stats[f"shapley_{base}"] = phi2["B"] - phi2["C"]
        stats[f"ablation_{base}"] = drop2["B"] - drop2["C"]

    variants = cfg.get("decat_variants", ["lite"])
    row = {
        "confounder": confounder,
        "alpha": float(alpha),
        "seed": int(seed),
        "stats": {k: float(v) for k, v in stats.items()},
        "auc_full_B": float(auc_full["B"]),
        "auc_full_C": float(auc_full["C"]),
    }
    per_modality = {
        m: {k: (getattr(c, attr), c.y) for k, c in sim.cohorts.items()}
        for m, attr in ((1, "X1"), (2, "X2"))
    }
    if "lite" in variants:
        for m in (1, 2):
            res = decat_lite(
                per_modality[m],
                rngs["decat"],
                n_perm=cfg["n_perm_decat"],
                alpha=cfg["decat_alpha"],
                margin=cfg["decat_margin"],
            )
            row[f"decat_label_{m}"] = res.label
            if m == 2:
                row["decat_p_stab_2"] = float(res.p_stab)
                row["decat_p_transfer_2"] = float(res.p_transfer)
    if "aligned" in variants:
        cca = CCAShared(cfg.get("cca_components", 5)).fit(A.X1, A.X2)
        U, V = cca.embed(B.X1, B.X2)
        anorm = cross_modal_agreement(U, V, cfg["n_perm_decat"], rngs["decat"])
        for m in (1, 2):
            res = decat_aligned(
                per_modality[m],
                rngs["decat"],
                anorm=anorm,
                n_perm=cfg["n_perm_decat"],
                alpha=cfg["decat_alpha"],
            )
            row[f"decat_aligned_label_{m}"] = res.label
    return row


def _log(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


def _run_task(args: tuple) -> dict:
    return run_one(*args)


def _run_many(
    tasks: list[tuple], n_jobs: int, cache: Path | None = None, tag: str = ""
) -> list[dict]:
    """Run tasks in order. Results do not depend on ``n_jobs``: every run is
    seeded on its own and results are returned in task order.

    With ``cache`` (a jsonl file) each finished run is appended at once, and runs
    already in the file are not repeated, so an interrupted evaluation resumes.
    The file is only valid for one config (its name carries the config hash).
    """

    def key(task):
        _, conf, alpha, seed = task
        return f"{tag}|{conf}|{alpha!r}|{seed}"

    done: dict[str, dict] = {}
    if cache is not None and cache.exists():
        for line in cache.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                done[rec["key"]] = rec["row"]
    todo = [t for t in tasks if key(t) not in done]

    def results():
        if n_jobs <= 1:
            for t in todo:
                yield _run_task(t)
            return
        with ProcessPoolExecutor(max_workers=n_jobs) as pool:
            yield from pool.map(_run_task, todo, chunksize=4)

    handle = None
    if cache is not None:
        cache.parent.mkdir(parents=True, exist_ok=True)
        handle = open(cache, "a", encoding="utf-8")
    try:
        for t, row in zip(todo, results()):
            done[key(t)] = row
            if handle is not None:
                handle.write(json.dumps({"key": key(t), "row": row}) + "\n")
                handle.flush()
    finally:
        if handle is not None:
            handle.close()
    return [done[key(t)] for t in tasks]


def evaluate(
    cfg: dict, verbose: bool = False, n_jobs: int = 1, cache_dir: str | Path | None = None
) -> dict:
    base_seed = cfg["seed"]
    cache = None if cache_dir is None else Path(cache_dir) / f"cache_{config_hash(cfg)}.jsonl"
    variants = cfg.get("decat_variants", ["lite"])
    decat_methods = [f"decat_{v}" for v in variants]
    methods = decat_methods + [
        f"{kind}_{b}" for kind in ("ablation", "shapley") for b in cfg["baselines"]
    ]

    # 1) null runs at alpha = 0 on their own seeds -> thresholds
    thresholds: dict[str, dict[str, float]] = {m: {} for m in methods if m not in decat_methods}
    for conf in cfg["confounders"]:
        null_rows = _run_many(
            [
                (cfg, conf, 0.0, base_seed + 1000 + i)
                for i in range(cfg["n_calibration_seeds"])
            ],
            n_jobs,
            cache,
            "cal",
        )
        for m in thresholds:
            thresholds[m][conf] = null_threshold(
                [r["stats"][m] for r in null_rows], cfg["threshold_level"]
            )
        if verbose:
            _log(f"calibrated {conf}")

    # 2) evaluation runs
    rows, summary = [], []
    for conf in cfg["confounders"]:
        for alpha in cfg["alphas"]:
            these = _run_many(
                [(cfg, conf, alpha, base_seed + i) for i in range(cfg["n_seeds"])],
                n_jobs,
                cache,
                "eval",
            )
            rows.extend(these)
            for m in methods:
                if m == "decat_lite":
                    flagged = [r["decat_label_2"] == "spurious" for r in these]
                    shared = [r["decat_label_2"] == "shared" for r in these]
                elif m == "decat_aligned":
                    flagged = [r["decat_aligned_label_2"] == "S2_spurious" for r in these]
                    shared = [r["decat_aligned_label_2"] == "S1_shared" for r in these]
                else:
                    flagged = [r["stats"][m] > thresholds[m][conf] for r in these]
                    shared = [not f for f in flagged]
                entry = {
                    "confounder": conf,
                    "alpha": float(alpha),
                    "method": m,
                    "detection": rate(flagged),
                }
                if alpha > 0:
                    entry["false_shared_claim"] = rate(shared)
                summary.append(entry)
            # control: a decat variant should not call the batch-free modality 1 spurious
            for v, flag in (("lite", "spurious"), ("aligned", "S2_spurious")):
                if v in variants:
                    summary.append(
                        {
                            "confounder": conf,
                            "alpha": float(alpha),
                            "method": f"decat_{v}_modality1_control",
                            "detection": rate(
                                [r[f"decat_{'aligned_' if v == 'aligned' else ''}label_1"] == flag for r in these]
                            ),
                        }
                    )
            if verbose:
                _log(f"done {conf} alpha={alpha}")

    return {"thresholds": thresholds, "summary": summary, "rows": rows}


def main(argv=None) -> Path:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default="configs/eval.yaml")
    parser.add_argument("--out", default="results")
    parser.add_argument("--jobs", type=int, default=1, help="worker processes")
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    metrics = evaluate(cfg, verbose=True, n_jobs=args.jobs, cache_dir=args.out)
    path = save_result(args.out, cfg, metrics)
    _log(f"saved {path}")
    return path


if __name__ == "__main__":
    main()
