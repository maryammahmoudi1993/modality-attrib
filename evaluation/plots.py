"""Figure and summary table from a saved evaluation result.

    python -m evaluation.plots results/runs/<hash>.json --out results/reports

Draws detection rate against alpha, one panel per confounder kind, with Wilson
intervals over seeds, and writes a markdown table with the same numbers.
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# Colour-blind-safe (Okabe-Ito) and distinguishable by marker as well.
STYLE = {
    "decat_lite": ("decat_lite (own re-implementation)", "#D55E00", "o"),
    "decat_aligned": ("decat_aligned (follows official definitions)", "#CC79A7", "D"),
    "shapley": ("Shapley, B vs C credit drop", "#0072B2", "s"),
    "ablation": ("Ablation, B vs C credit drop", "#009E73", "^"),
}


def _series(summary, conf, method):
    rows = sorted(
        (e for e in summary if e["confounder"] == conf and e["method"] == method),
        key=lambda e: e["alpha"],
    )
    return (
        [e["alpha"] for e in rows],
        [e["detection"]["rate"] for e in rows],
        [e["detection"]["lo"] for e in rows],
        [e["detection"]["hi"] for e in rows],
    )


def make_figure(result: dict, out_path: Path, baseline: str = "permutation") -> None:
    summary = result["metrics"]["summary"]
    confounders = result["config"]["confounders"]
    n = result["config"]["n_seeds"]
    fig, axes = plt.subplots(
        1, len(confounders), figsize=(4.2 * len(confounders), 3.8), sharey=True
    )
    if len(confounders) == 1:
        axes = [axes]
    for ax, conf in zip(axes, confounders):
        for key, (label, colour, marker) in STYLE.items():
            method = key if key.startswith("decat") else f"{key}_{baseline}"
            x, y, lo, hi = _series(summary, conf, method)
            if not x:
                continue
            ax.fill_between(x, lo, hi, color=colour, alpha=0.15, linewidth=0)
            ax.plot(x, y, color=colour, marker=marker, markersize=4, linewidth=1.6, label=label)
        ax.axhline(0.05, color="0.5", linestyle=":", linewidth=1)
        ax.set_title(conf)
        ax.set_xlabel("alpha (batch dependence of modality 2)")
        ax.set_ylim(-0.02, 1.02)
        ax.grid(alpha=0.25)
    axes[0].set_ylabel("detection rate (alpha = 0: false alarm rate)")
    axes[0].legend(loc="lower right", fontsize=7.5, frameon=False)
    sim = result["config"]["sim"]
    model = result["config"].get("model", "fusion_mlp")
    fig.suptitle(
        f"Flagging the planted batch confounder in modality 2 "
        f"(model {model}, rho = {sim['rho']}, {n} seeds per point, 95% Wilson bands, "
        f"dotted line = 0.05; {baseline} baseline)",
        fontsize=9,
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def make_table(result: dict, baseline: str = "permutation") -> str:
    summary = result["metrics"]["summary"]
    cfg = result["config"]
    present = {e["method"] for e in summary}
    methods = [
        m
        for m in ("decat_lite", "decat_aligned", f"shapley_{baseline}", f"ablation_{baseline}")
        if m in present
    ]
    lines = [
        f"Detection rate (95% Wilson interval), {cfg['n_seeds']} seeds per cell, "
        f"baseline = {baseline}. alpha = 0 is the false alarm rate.",
        "",
    ]
    for conf in cfg["confounders"]:
        lines += [f"### {conf}", ""]
        lines.append("| alpha | " + " | ".join(methods) + " |")
        lines.append("|---|" + "---|" * len(methods))
        for a in cfg["alphas"]:
            cells = []
            for m in methods:
                e = next(
                    e
                    for e in summary
                    if e["confounder"] == conf and e["alpha"] == a and e["method"] == m
                )["detection"]
                cells.append(f"{e['rate']:.2f} [{e['lo']:.2f}, {e['hi']:.2f}]")
            lines.append(f"| {a:g} | " + " | ".join(cells) + " |")
        lines.append("")
    return "\n".join(lines)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("result")
    parser.add_argument("--out", default="results/reports")
    parser.add_argument("--baseline", default="permutation")
    args = parser.parse_args(argv)
    result = json.loads(Path(args.result).read_text(encoding="utf-8"))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    digest = result["config_hash"]
    make_figure(result, out / f"detection_{digest}.png", args.baseline)
    (out / f"summary_{digest}.md").write_text(
        make_table(result, args.baseline) + "\n", encoding="utf-8"
    )
    print(f"wrote {out}/detection_{digest}.png and summary_{digest}.md")


if __name__ == "__main__":
    main()
