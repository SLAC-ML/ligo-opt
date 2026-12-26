# Fabry–Perot cavity optimization

The current workflow uses an MLP and Bayesian algorithm execution (BAX) to
choose mirror radii of curvature. Finesse evaluates each proposed geometry
and four perturbations. The next round uses those measurements to update
the surrogate.

## Start with Abbot

Run the MeanBAX campaign from the repository root. Choose a new output
directory for each run. The following command performs a three-design CPU check.

```bash
/home/xuesi.ma/.conda/envs/ligoopt/bin/python run.py --device cpu --initial-designs 2 --rounds 3 --run-dir MLP/abbot/runs/smoke_01
```

See the [BAX guide](MLP/abbot/README.md) for setup and commands. The
[method comparison](MLP/abbot/method_comparison/report.md) compares
InfoBAX, ensemble MeanBAX, greedy MeanBAX and Nelder–Mead on the same
five starting designs.

| Task | Entry point |
| --- | --- |
| Choose a design using Abbot InfoBAX | [Comparison loop](MLP/abbot/method_comparison/compare.py) |
| Run a standalone MeanBAX campaign | [Campaign runner](run.py) |
| Inspect the physical objective | [Finesse reference maps](finesse_model_test/initial_model_test_report.md) |
| Review cavity setup and beam tracing | [Geometry helpers](utils/cavity_geometry.py) |

## Other workflows

The [pointwise MLP](MLP/README.md) and [stencil](MLP/stencil/README.md)
experiments remain available. The archived [PSO driver](archive/run.py) runs the
[earlier PSO workflow](archive/PSO.md). The [archive](archive/README.md)
contains the GP, GNN and direct-cost implementations and early stencil findings.
