# modality-attrib-bench

A small benchmark asking: when a multimodal model benefits from a second modality,
which attribution methods can tell that the benefit comes from a shared technical
artifact (batch effect) rather than biology, and where do they fail?

Status: scaffold and data feasibility check. No benchmark results yet.

## Layout

| Folder | Content |
|---|---|
| `sim/` | Linear two-modality simulator with target and batch latents |
| `confound/` | Direct, proxy and orthogonal confounder injection |
| `models/` | CCA baseline, late-fusion MLP |
| `attrib/` | Ablation, two-modality Shapley, `decat_lite` |
| `evaluation/` | Detection rates, false shared claims, plots with intervals |
| `common/` | Seeding, configs, result records |
| `data/` | Dataset loaders (code only) |
| `configs/` | Experiment configs |
| `docs/` | Notes |

## Setup

```bash
python -m venv .venv
.venv/Scripts/activate      # Linux/macOS: source .venv/bin/activate
pip install -e ".[dev]"
pytest
```

## Reproducibility

Every config carries an integer `seed`. Each random component gets its own
generator, and every result file stores the config that produced it.

## Notes

- [Stage 0: scGeneScope feasibility and paper checks](docs/stage0_feasibility.md)
