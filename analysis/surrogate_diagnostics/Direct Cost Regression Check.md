# Direct cost regression check
Finesse 3.0.0 ground truth · 2026-11-11

Skip the gain model and let a neural network learn ($R_{ITM}$, $R_{ETM}$) → cost directly, from at most 300 training points. The single question: were the earlier inaccurate cost predictions caused by a model that is not powerful enough?

**The model is not the bottleneck.** A plain 3 × 64 MLP trained on 300 points in a capped log space, averaged over an ensemble of 5 networks (D6), predicts the cost on the test plateau with a median error of 0.29%–0.45% and a p90 of 2.8%–7.2%, and picks the true optimum on the grid or a point within 0.12% of it. Each network trains in about 15 s. The cost derived from the project's gain MLP had a median test error of 30–43×. The inaccuracy therefore comes from the gain → cost step, not from a weak network. When learning the cost directly, the transform is what matters: regress in log space and cap the high-cost cliffs.

## Summary

| Run | Target transform | Training points | Ensemble | Plateau error, median | Plateau error, p90 | Grid regret |
|----|----|----|----|----|----|----|
| D0 | Raw C | 300 | 1 | Invalid | Invalid | 29.323% |
| D1 | log₁₀ C | 300 | 1 | 3.888% | 18.765% | 1440.870% |
| D2 | log₁₀ C | 100 | 1 | 2.310% | 12.685% | 1.381% |
| D3 | log₁₀ min(C, 0.1) | 300 | 1 | 0.898%–1.278% | 5.920%–9.028% | 0.000%–62.665% |
| D4 | log₁₀ min(C, 0.1) | 100 | 1 | 0.300%–2.686% | 6.185%–18.453% | 0.000%–1.174% |
| D5 | log₁₀ min(C, 0.02) | 300 | 1 | 0.418%–1.176% | 3.726%–7.612% | 0.010%–0.311% |
| D6 | log₁₀ min(C, 0.02) | 300 | 5 | 0.289%–0.453% | 2.799%–7.222% | 0.000%–0.120% |
| D7 | log₁₀ min(C, 0.1) | 300 | 5 | 0.552%–0.841% | 4.407%–5.083% | 0.021%–0.120% |

Errors are \|Ĉ − C\| / C on the test set. Runs with several seeds show the range over 3 different training sets. Grid regret: how much higher the true cost of the grid point chosen by the predicted cost is than the true minimum on the 50 × 50 grid (0 means the true optimum was chosen).

## Data and evaluation

- Ground truth comes from Finesse 3.0.0 through the project's own simulation path. The cost follows `utils/calc.py` with detector `p_ITM_p2_i`.
- Training points: N lockable designs drawn at random from 8192 random designs. 15% of them form a validation set, used only to choose the checkpoint and for the loss curves.
- Fixed test set: the 826 lockable designs among another 1024 random designs, never used in training. 624 of them are on the plateau ($P_{D}$ \> 282 W), where the optimum lies.
- Unlockable designs (C = ∞) are left out of the regression. At prediction time the cavity stability test returns ∞ directly, so nothing needs to be learned there.
- Inputs: ($R_{ITM}$, $R_{ETM}$) scaled linearly to \[−1, 1\]. Network and training in float64. Optimizer: full-batch Adam (learning rate 3×10⁻³ with cosine decay to 10⁻⁵, 6000 steps), then 1000 L-BFGS iterations. Each network trains in about 15 s on 4 CPU cores of iana.
- **Cost range and the log.** Over lockable designs the cost runs from 0.00246 to 16.4 in the training pool (0.00246 to 12.1 in the test set), about 3.8 decades; about 21% of points have C \> 0.02 and about 15% have C \> 0.1. The cost can never be 0: its 0.5/$P_{D}$ term guarantees C ≥ 0.5/282.09 W ≈ 0.00177, so the log is safe. The only singularity is C = ∞ for unlockable designs, which are left out. The capped target log₁₀ min(C, c) simply maps every C \> c to log₁₀ c.
- **Checkpoint selection.** The validation loss is evaluated every 10 Adam steps and every 20 L-BFGS iterations over the whole run, and the final model is the parameter state with the lowest validation loss. L-BFGS starts from the best Adam checkpoint. If its validation loss never beats that checkpoint (e.g. D5, set 1), the L-BFGS result is discarded and the Adam checkpoint is kept. On the loss-curve x-axis, values up to 6000 are Adam steps and values beyond are L-BFGS iterations, so "step 6200" means L-BFGS iteration 200.
- **Ensemble.** Five networks share the same training/validation split but start from different random initializations. Each is trained completely and independently, and each picks its own checkpoint by validation loss. At prediction time every network outputs log₁₀Ĉ; the five values are averaged and mapped back, i.e. the prediction is the geometric mean of the five predicted costs.

## Experiments

Blue shows log₁₀ cost from −2.65 to −1. Orange shows relative error from 0 to 10%. Darker colors indicate higher values, with values above each maximum shown at full intensity. Gray cells are unlockable or excluded from error evaluation by the cost cap. White dots mark training points. Black and white rings mark the true and predicted minima, respectively. Dotted lines mark selected checkpoints.

### D0 · Regress raw C

Without a transform, the cost spans four decades and the fit is dominated by the high-cost cliffs: median test error 44×, and 342 test points get negative predictions.

255 fit and 45 validation points. Standardized target Raw C. Network with 8,577 parameters per member, SiLU and float64, layers 2 → 64 → 64 → 64 → 1. Adam for 6000 steps, then 1000 L-BFGS iterations. First set training time on four cores was 14.1 s. Selected steps (counting both phases) were 6300.

| Set | Median, all | Plateau median | Plateau p90 | Grid regret | Invalid predictions | Rank correlation |
|----|----|----|----|----|----|----|
| 1 | 4448.291% | Invalid | Invalid | 29.323% | 342 | 0.1747 |

![D0 cost maps, errors and loss curves](report_assets/direct-D0.png)

### D1 · log₁₀C, 300 points

Taking the log brings the plateau median error down to 3.9%, but the validation loss rises steadily after step 430. The network overfits the cliffs, which span several decades, and the ripples between them create a false minimum on the grid (regret 14×).

255 fit and 45 validation points. Standardized target log₁₀ C. Network with 8,577 parameters per member, SiLU and float64, layers 2 → 64 → 64 → 64 → 1. Adam for 6000 steps, then 1000 L-BFGS iterations. First set training time on four cores was 13.9 s. Selected steps (counting both phases) were 430.

| Set | Median, all | Plateau median | Plateau p90 | Grid regret | Invalid predictions | Rank correlation |
|----|----|----|----|----|----|----|
| 1 | 5.352% | 3.888% | 18.765% | 1440.870% | 0 | 0.9904 |

![D1 cost maps, errors and loss curves](report_assets/direct-D1.png)

### D2 · log₁₀C, 100 points

The same setup with 100 points: plateau median 2.3%, p90 13%, regret 1.4%. The cliffs still limit the accuracy.

85 fit and 15 validation points. Standardized target log₁₀ C. Network with 8,577 parameters per member, SiLU and float64, layers 2 → 64 → 64 → 64 → 1. Adam for 6000 steps, then 1000 L-BFGS iterations. First set training time on four cores was 10.8 s. Selected steps (counting both phases) were 6080.

| Set | Median, all | Plateau median | Plateau p90 | Grid regret | Invalid predictions | Rank correlation |
|----|----|----|----|----|----|----|
| 1 | 3.059% | 2.310% | 12.685% | 1.381% | 0 | 0.9896 |

![D2 cost maps, errors and loss curves](report_assets/direct-D2.png)

### D3 · Capped: log₁₀ min(C, 0.1), 300 points

For the optimizer, any C ≥ 0.1 (over 40 times the optimum) only needs to be recognized as bad. With the cap the cliffs leave the regression: plateau median error 0.90%–1.3%, and 94–99% of points with C ≥ 0.1 are flagged as high. One of the three training sets still picks a wrong grid point (regret 63%).

255 fit and 45 validation points. Standardized target log₁₀ min(C, 0.1). Network with 8,577 parameters per member, SiLU and float64, layers 2 → 64 → 64 → 64 → 1. Adam for 6000 steps, then 1000 L-BFGS iterations. First set training time on four cores was 13.9 s. Selected steps (counting both phases) were 6200.

| Set | Median, all | Plateau median | Plateau p90 | Grid regret | Invalid predictions | Rank correlation |
|----|----|----|----|----|----|----|
| 1 | 1.964% | 1.278% | 6.993% | 1.955% | 0 | 0.993 |
| 2 | 1.533% | 1.154% | 5.920% | 0.000% | 0 | 0.9972 |
| 3 | 1.488% | 0.898% | 9.028% | 62.665% | 0 | 0.9805 |

Rank correlation uses only points below the cap.

| Set | Median below cap | p90 below cap | High costs detected |
|-----|------------------|---------------|---------------------|
| 1   | 1.520%           | 11.354%       | 94.017%             |
| 2   | 1.260%           | 9.984%        | 94.872%             |
| 3   | 1.081%           | 17.275%       | 99.145%             |

![D3 cost maps, errors and loss curves](report_assets/direct-D3.png)

### D4 · Cap 0.1, 100 points

100 points also work: plateau median 0.30%–2.7%, with more variation between training sets.

85 fit and 15 validation points. Standardized target log₁₀ min(C, 0.1). Network with 8,577 parameters per member, SiLU and float64, layers 2 → 64 → 64 → 64 → 1. Adam for 6000 steps, then 1000 L-BFGS iterations. First set training time on four cores was 10.9 s. Selected steps (counting both phases) were 7000.

| Set | Median, all | Plateau median | Plateau p90 | Grid regret | Invalid predictions | Rank correlation |
|----|----|----|----|----|----|----|
| 1 | 0.550% | 0.300% | 6.185% | 0.000% | 0 | 0.9969 |
| 2 | 3.818% | 2.686% | 12.654% | 1.174% | 0 | 0.9879 |
| 3 | 2.450% | 1.613% | 18.453% | 0.357% | 0 | 0.9937 |

Rank correlation uses only points below the cap.

| Set | Median below cap | p90 below cap | High costs detected |
|-----|------------------|---------------|---------------------|
| 1   | 0.375%           | 15.972%       | 90.598%             |
| 2   | 3.006%           | 21.348%       | 87.179%             |
| 3   | 1.899%           | 25.815%       | 92.308%             |

![D4 cost maps, errors and loss curves](report_assets/direct-D4.png)

### D5 · Cap 0.02, 300 points

Lowering the cap to 0.02 (about 8 times the optimum) leaves less than one decade to regress precisely: plateau median 0.42%–1.2%, p90 3.7%–7.6%, grid regret ≤ 0.31%.

255 fit and 45 validation points. Standardized target log₁₀ min(C, 0.02). Network with 8,577 parameters per member, SiLU and float64, layers 2 → 64 → 64 → 64 → 1. Adam for 6000 steps, then 1000 L-BFGS iterations. First set training time on four cores was 14.6 s. Selected steps (counting both phases) were 2020.

| Set | Median, all | Plateau median | Plateau p90 | Grid regret | Invalid predictions | Rank correlation |
|----|----|----|----|----|----|----|
| 1 | 1.526% | 1.176% | 3.771% | 0.311% | 0 | 0.998 |
| 2 | 0.661% | 0.418% | 3.726% | 0.054% | 0 | 0.9989 |
| 3 | 0.872% | 0.549% | 7.612% | 0.010% | 0 | 0.9887 |

Rank correlation uses only points below the cap.

| Set | Median below cap | p90 below cap | High costs detected |
|-----|------------------|---------------|---------------------|
| 1   | 1.204%           | 4.696%        | 99.435%             |
| 2   | 0.434%           | 4.803%        | 99.435%             |
| 3   | 0.560%           | 7.716%        | 99.435%             |

![D5 cost maps, errors and loss curves](report_assets/direct-D5.png)

### D6 · Cap 0.02, 300 points, ensemble of 5 (final configuration)

Averaging removes the occasional wiggles of single networks: plateau median error 0.29%–0.45%, p90 2.8%–7.2%. All three training sets pick the true optimum on the grid or a point within 0.12% of it.

255 fit and 45 validation points. Standardized target log₁₀ min(C, 0.02). Network with 8,577 parameters per member, SiLU and float64, layers 2 → 64 → 64 → 64 → 1. Adam for 6000 steps, then 1000 L-BFGS iterations. First set training time on four cores was 72.9 s. Selected steps (counting both phases) were 2020, 6040, 2360, 1480, 4440.

| Set | Median, all | Plateau median | Plateau p90 | Grid regret | Invalid predictions | Rank correlation |
|----|----|----|----|----|----|----|
| 1 | 0.654% | 0.453% | 2.993% | 0.120% | 0 | 0.9987 |
| 2 | 0.445% | 0.289% | 2.799% | 0.021% | 0 | 0.9991 |
| 3 | 0.746% | 0.393% | 7.222% | 0.000% | 0 | 0.992 |

Rank correlation uses only points below the cap.

| Set | Median below cap | p90 below cap | High costs detected |
|-----|------------------|---------------|---------------------|
| 1   | 0.464%           | 5.057%        | 99.435%             |
| 2   | 0.310%           | 3.064%        | 98.870%             |
| 3   | 0.414%           | 7.308%        | 99.435%             |

![D6 cost maps, errors and loss curves](report_assets/direct-D6.png)

### D7 · Cap 0.1, ensemble of 5 (control)

Ensemble only, cap left at 0.1: plateau median 0.55%–0.84%, about twice the error of D6. Both the lower cap and the ensemble contribute.

255 fit and 45 validation points. Standardized target log₁₀ min(C, 0.1). Network with 8,577 parameters per member, SiLU and float64, layers 2 → 64 → 64 → 64 → 1. Adam for 6000 steps, then 1000 L-BFGS iterations. First set training time on four cores was 72.8 s. Selected steps (counting both phases) were 6200, 6720, 1800, 1230, 6020.

| Set | Median, all | Plateau median | Plateau p90 | Grid regret | Invalid predictions | Rank correlation |
|----|----|----|----|----|----|----|
| 1 | 1.296% | 0.841% | 4.407% | 0.098% | 0 | 0.9971 |
| 2 | 1.092% | 0.769% | 5.083% | 0.021% | 0 | 0.9984 |
| 3 | 0.872% | 0.552% | 4.547% | 0.120% | 0 | 0.9977 |

Rank correlation uses only points below the cap.

| Set | Median below cap | p90 below cap | High costs detected |
|-----|------------------|---------------|---------------------|
| 1   | 0.976%           | 10.160%       | 96.581%             |
| 2   | 0.861%           | 9.026%        | 95.726%             |
| 3   | 0.656%           | 8.281%        | 100.000%            |

![D7 cost maps, errors and loss curves](report_assets/direct-D7.png)

Scripts and results: `/sdf/group/mli/zhezhang/projects/ligo-opt-env/ml/direct/` (`exp_direct_cost.py`; configs in `cfg/`, results in `out/`).
