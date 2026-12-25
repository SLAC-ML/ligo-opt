# How the cavity minimum moves as perturbation weight rises

The lowest-cost geometry changes 27 times across 1,001 weight settings. From beam-only to perturbation-only scoring, the winning ITM radius of curvature moves from −2,095 to −2,756 m and the ETM radius from 2,102 to 2,714 m.

## Explore the minimum

The beam term takes the remaining weight and splits it equally between coating Brownian noise and internal round-trip loss (RTL). The heatmap uses a fixed logarithmic scale across all settings.

At 50% perturbation weight the minimum is 0.470202 at ITM -2370.73 m and ETM 2357.24 m. Perturbation contributes 0.060609, Brownian noise 0.40959 and RTL 4.8862 × 10⁻⁸.

![Cost maps at 0%, 50% and 100% perturbation weight](report_assets/weight_sweep.png)

Stars mark minima. See the [complete sweep](results/perturbation_brownian_rtl_tem0_r170mm_50x50_ab6ac3ae52d3_sweep.md) for all winning weight ranges.

## Where the winning geometry changes

The ITM radius becomes more negative in steps. The ETM radius rises overall, with three early reversals at 8.9%, 23.2% and 33.7%. The 49.9–53.5% interval contains the 50% reference case. The last switch occurs at 96.6%.

![ITM and ETM radii of curvature for the minimum at each perturbation weight.](report_assets/initial_model_test_report-1.png)

Each contribution includes its weight and normalization. Compare geometries across rows, since each total uses a different objective.

| Weight | ITM (m)  | ETM (m) | Perturbation | Brownian | RTL        | Total    |
|--------|----------|---------|--------------|----------|------------|----------|
| 0%     | -2095.22 | 2102.14 | 0            | 0.63051  | 0.028643   | 0.659157 |
| 25%    | -2205.43 | 2153.16 | 0.077765     | 0.53722  | 0.00012522 | 0.615112 |
| 50%    | -2370.73 | 2357.24 | 0.060609     | 0.40959  | 4.8862e-08 | 0.470202 |
| 75%    | -2591.14 | 2561.33 | 0.062407     | 0.21991  | 2.4579e-10 | 0.282322 |
| 100%   | -2756.45 | 2714.39 | 0.077781     | 0        | 0          | 0.077781 |

### All 28 winning geometries and their weight ranges

Ranges include both endpoints on the 0.1 percentage point sampling grid.

| Sampled weights | ITM ROC (m) | ETM ROC (m) |
|-----------------|-------------|-------------|
| 0.0–3.1%        | -2095.22    | 2102.14     |
| 3.2–8.8%        | -2095.22    | 2153.16     |
| 8.9–14.1%       | -2150.33    | 2102.14     |
| 14.2–20.4%      | -2150.33    | 2153.16     |
| 20.5–23.1%      | -2150.33    | 2204.18     |
| 23.2–25.5%      | -2205.43    | 2153.16     |
| 25.6–30.5%      | -2205.43    | 2204.18     |
| 30.6–33.6%      | -2205.43    | 2255.20     |
| 33.7–34.7%      | -2260.53    | 2204.18     |
| 34.8–39.3%      | -2260.53    | 2255.20     |
| 39.4–42.7%      | -2260.53    | 2306.22     |
| 42.8–46.9%      | -2315.63    | 2306.22     |
| 47.0–49.8%      | -2315.63    | 2357.24     |
| 49.9–53.5%      | -2370.73    | 2357.24     |
| 53.6–55.9%      | -2370.73    | 2408.27     |
| 56.0–59.2%      | -2425.84    | 2408.27     |
| 59.3–61.6%      | -2425.84    | 2459.29     |
| 61.7–64.6%      | -2480.94    | 2459.29     |
| 64.7–67.0%      | -2480.94    | 2510.31     |
| 67.1–69.8%      | -2536.04    | 2510.31     |
| 69.9–72.6%      | -2536.04    | 2561.33     |
| 72.7–75.2%      | -2591.14    | 2561.33     |
| 75.3–78.9%      | -2591.14    | 2612.35     |
| 79.0–81.5%      | -2646.24    | 2612.35     |
| 81.6–86.4%      | -2646.24    | 2663.37     |
| 86.5–89.5%      | -2701.35    | 2663.37     |
| 89.6–96.5%      | -2701.35    | 2714.39     |
| 96.6–100.0%     | -2756.45    | 2714.39     |

## Four cost maps at 50% perturbation

The three contributions sum to the combined cost at each geometry. The star marks the same combined minimum across all four panels. The dashed line marks 1 ppm internal RTL. Each panel has its own color scale.

![Weighted RTL, Brownian, perturbation and combined cost maps at 50 percent perturbation.](report_assets/initial_model_test_report-2.png)

At the selected reference weight, Brownian noise contributes about 87.1% of the minimum cost. Perturbation contributes 12.9% and RTL contributes less than 0.0001%.

The notebook evaluates 1,997 finite geometries. Perturbation sums absolute power changes per metre from four ±0.33% curvature shifts. The beam term averages the Brownian proxy relative to 26 m⁻¹ and internal TEM₀₀ loss relative to 1 ppm for 170 mm apertures. Each term is normalized to its value at the nominal geometry (−1934 m, 2245 m) before mixing. The minima are discrete grid results.

Source · `finesse_model_test/initial_model_test.ipynb` and `perturbation_brownian_rtl_tem0_r170mm_50x50_ab6ac3ae52d3.npz`
