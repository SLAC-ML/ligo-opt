# Four optimizers, five shared starting designs
Finesse arm cavity · 25% perturbation · Seed 0

**Nelder–Mead** found the lowest verified cost (0.6147625). MeanBAX · ensemble reached the 0.1% threshold first, at design 19. Nelder–Mead used the least logged time to complete the 65 additional measurements.

The notebook’s 50 × 50 grid reached 0.6151120 at ITM -2205.43 m and ETM 2153.16 m. A negative gap means a measured design beat that sampled reference. One run per method leaves seed-to-seed variation unknown.

## How quickly did each method approach the minimum?

| Method             | Best cost ↓ | Gap      | Best design | ≤1% | ≤0.5% | ≤0.1% |
|--------------------|-------------|----------|-------------|-----|-------|-------|
| Nelder–Mead        | 0.6147625   | -0.0568% | 62          | 9   | 20    | 23    |
| MeanBAX · greedy   | 0.6147753   | -0.0547% | 28          | 10  | 10    | 25    |
| MeanBAX · ensemble | 0.6151137   | +0.0003% | 53          | 16  | 17    | 19    |
| InfoBAX            | 0.6153920   | +0.0455% | 31          | 14  | 31    | 31    |

The last three columns give the first design number at or below each threshold. A dash means the target was never reached. All design counts include the first five measurements. ![Best measured cost gap versus design count and logged time for all four methods.](report_assets/report-1.png) Gap = 100 × (best cost / grid minimum − 1). The vertical axis is linear within ±0.2% and logarithmic beyond. The time axis on the right uses a log scale. Each curve stops with its last measurement.

## Logged time for 65 new designs

| Method             | Training (s) | Search (s) | Finesse (s) | Total (s) |
|--------------------|--------------|------------|-------------|-----------|
| Nelder–Mead        | 0.0          | 0.0        | 92.8        | 92.9      |
| MeanBAX · greedy   | 96.2         | 9.8        | 118.4       | 224.5     |
| MeanBAX · ensemble | 145.8        | 19.5       | 99.8        | 265.1     |
| InfoBAX            | 138.3        | 399.0      | 90.4        | 627.7     |

Stage times exclude the shared starting sample, startup outside these stages and the separate recommendation checks. The greedy campaign ran earlier. The other methods ran concurrently, so server load and first-fit setup affect this comparison.

## Where each method sampled

White lines connect successive measurements after initialization. The dark star marks the grid minimum and the outlined red diamond marks each method’s best measurement.

○ Initial designs   ▲ Optimizer proposals   □ Random fallbacks   Gray cells have no finite notebook value. ![Measured trajectories over the notebook grid.](report_assets/report-2.png)

## Near the notebook minimum

![Measured trajectories over the notebook grid near the minimum.](report_assets/report-3.png) The full maps saturate at cost 100. Close-ups saturate at 5% above the grid minimum. Lines entering from an edge connect to measurements outside the displayed region.

## Best measured geometries

| Method             | ITM ROC (m) | ETM ROC (m) | ITM spot (mm) | ETM spot (mm) |
|--------------------|-------------|-------------|---------------|---------------|
| Nelder–Mead        | -2187.41    | 2187.29     | 49.003        | 49.000        |
| MeanBAX · greedy   | -2182.85    | 2187.93     | 49.043        | 49.169        |
| MeanBAX · ensemble | -2230.56    | 2148.59     | 49.903        | 47.878        |
| InfoBAX            | -2169.87    | 2230.97     | 47.594        | 49.088        |

## Weighted cost contributions

| Method             | Perturbation | Coating Brownian | Internal TEM₀₀ loss |
|--------------------|--------------|------------------|---------------------|
| Nelder–Mead        | 0.0727421    | 0.541952         | 6.86146e-05         |
| MeanBAX · greedy   | 0.073904     | 0.540795         | 7.61745e-05         |
| MeanBAX · ensemble | 0.0714869    | 0.543535         | 9.21552e-05         |
| InfoBAX            | 0.0657902    | 0.549556         | 4.54247e-05         |

The objective adds 25% normalized perturbation sensitivity to 75% normalized beam cost. Beam cost equally weights the Brownian proxy and internal round-trip loss. The nominal design sets both reference costs. Each measurement includes nominal power, four ±0.33% curvature perturbations with fixed nominal input beam, and nominal beam radii.

## Prediction accuracy at the proposed geometries

| Surrogate          | Random / 65 | All MdAPE | Selected MdAPE | Underestimates / 65 |
|--------------------|-------------|-----------|----------------|---------------------|
| MeanBAX · greedy   | 9           | 0.154%    | 0.136%         | 45                  |
| MeanBAX · ensemble | 10          | 0.062%    | 0.051%         | 22                  |
| InfoBAX            | 0           | 29.485%   | 29.485%        | 23                  |

MdAPE is the median absolute percentage error in cost before Finesse verification. Both columns exclude initialization. The selected column also excludes random fallbacks. The methods visit different regions, so these errors describe their own choices. Nelder–Mead evaluates Finesse directly.

## How well did the models learn the same low-cost region?

After refitting on each campaign’s 70 designs, the three models predicted costs for the same 18 notebook cells within 1% of the grid minimum. This diagnostic uses the notebook only for evaluation. It has no effect on search or ranking.

| Surrogate | Prediction at grid winner | Regional MdAPE | Median member SD |
|----|----|----|----|
| MeanBAX · greedy | 0.6167509 | 0.342% | — |
| MeanBAX · ensemble | 0.6175342 | 0.273% | 0.000605 |
| InfoBAX | 0.6819821 | 8.673% | 0.006247 |

Regional MdAPE compares each predicted cost to that cell’s Finesse value. Median member SD summarizes the spread of the five individual cost predictions at each cell, in cost units.

## Separate check after design 70

Each surrogate was refit on all 70 measurements. The lowest predicted cost on the stable grid seeded a bounded Nelder–Mead refinement. One extra Finesse evaluation per surrogate verified the resulting recommendation. These three checks are outside all rankings and budgets above.

| Model              | ITM (m)  | ETM (m) | Prediction | Verified  | Δ vs. best | Member SD |
|--------------------|----------|---------|------------|-----------|------------|-----------|
| MeanBAX · greedy   | -2255.90 | 2141.41 | 0.6150439  | 0.6157462 | +0.000971  | —         |
| MeanBAX · ensemble | -2239.77 | 2163.89 | 0.6156676  | 0.6155854 | +0.000472  | 0.000122  |
| InfoBAX            | -2341.27 | 2293.07 | 0.6285275  | 0.6352808 | +0.019889  | 0.005255  |

Δ = verified recommendation cost minus the best in-budget measurement. Member SD is the population standard deviation of the five networks’ individual costs at the recommended geometry. It measures disagreement, with no calibration guarantee.

## Search rules

**Nelder–Mead** started with the three best non-collinear initial points. It cached exact repeats, rejected unstable geometries and restarted in another region after convergence. It used 57 new designs in the first simplex search.

**Greedy and ensemble MeanBAX** searched the stable part of a 500 × 500 grid and refined the minimum continuously. A normalized distance below 0.001 to an existing measurement triggered a random unmeasured stable grid point. Greedy used a single MLP. The ensemble averaged each of the six decoded physical predictions before applying the cost.

**InfoBAX** used Abbot to score information gain about the set within 1% of the minimum on each of five sampled surfaces. It chose among 179,806 stable grid points. Each hypothetical update used 100 epochs on a copy of the ensemble, with a matched control fit.

Each surrogate used fresh 2 → 64 → 64 → 6 SiLU networks and 1,000 full-batch Adam updates at 0.001 per round. The four signed power differences use signed logs and the two beam radii use logs. Both ensembles shared the same seed schedule and double-precision Abbot trainer. The archived greedy run used single precision and the original PyTorch trainer. Training-point agreement can be high with only five examples. Ensemble disagreement was checked at the proposed designs.

Measurements · `MLP/abbot/method_comparison/` and `MLP/abbot/runs/initial_sweep/n05_w025`. Reference · `finesse_model_test/initial_model_test.ipynb`, 1,997 finite cells from `perturbation_brownian_rtl_tem0_r170mm_50x50_ab6ac3ae52d3.npz`.
