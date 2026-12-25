# Perturbation and beam cost sweep

The optimal geometry changes 27 times across 1,001 settings on the 50 × 50 grid. Each row below covers a consecutive range of sampled weights with the same winning geometry. The two costs are the minima at the first and last weights of that range.

For perturbation weight $w$, the combined cost is $wP + (1-w)B$, where $P$ is the perturbation cost and $B$ is the average of the normalized Brownian and round-trip loss terms. Between the two endpoints of each row, the winning cost varies linearly. The sweep samples weights every 0.1 percentage point.

![Cost maps at three perturbation weights](../report_assets/weight_sweep.png)

Stars mark the winning grid cells. Gray cells have no finite evaluation. All three maps share a logarithmic scale.

| Perturbation (%) | ITM ROC (m) | ETM ROC (m) | First cost | Last cost |
|---|---:|---:|---:|---:|
| 0.0–3.1 | -2095.22 | 2102.14 | 0.65915736 | 0.66424365 |
| 3.2–8.8 | -2095.22 | 2153.16 | 0.66438024 | 0.65825152 |
| 8.9–14.1 | -2150.33 | 2102.14 | 0.65814045 | 0.65160132 |
| 14.2–20.4 | -2150.33 | 2153.16 | 0.65139004 | 0.63346922 |
| 20.5–23.1 | -2150.33 | 2204.18 | 0.63316882 | 0.62281402 |
| 23.2–25.5 | -2205.43 | 2153.16 | 0.62240929 | 0.61308498 |
| 25.6–30.5 | -2205.43 | 2204.18 | 0.61264749 | 0.58908359 |
| 30.6–33.6 | -2205.43 | 2255.20 | 0.58859075 | 0.57245605 |
| 33.7–34.7 | -2260.53 | 2204.18 | 0.57191589 | 0.56649788 |
| 34.8–39.3 | -2260.53 | 2255.20 | 0.56593839 | 0.53960257 |
| 39.4–42.7 | -2260.53 | 2306.22 | 0.53900599 | 0.51852895 |
| 42.8–46.9 | -2315.63 | 2306.22 | 0.51790031 | 0.49118461 |
| 47.0–49.8 | -2315.63 | 2357.24 | 0.4905217 | 0.47159804 |
| 49.9–53.5 | -2370.73 | 2357.24 | 0.4709001 | 0.44577322 |
| 53.6–55.9 | -2370.73 | 2408.27 | 0.44505783 | 0.42859577 |
| 56.0–59.2 | -2425.84 | 2408.27 | 0.42787751 | 0.40444262 |
| 59.3–61.6 | -2425.84 | 2459.29 | 0.40370809 | 0.38655187 |
| 61.7–64.6 | -2480.94 | 2459.29 | 0.38579691 | 0.36379128 |
| 64.7–67.0 | -2480.94 | 2510.31 | 0.36302256 | 0.34532469 |
| 67.1–69.8 | -2536.04 | 2510.31 | 0.34455188 | 0.32349964 |
| 69.9–72.6 | -2536.04 | 2561.33 | 0.32271208 | 0.30143049 |
| 72.7–75.2 | -2591.14 | 2561.33 | 0.30064012 | 0.28072885 |
| 75.3–78.9 | -2591.14 | 2612.35 | 0.2799313 | 0.25101373 |
| 79.0–81.5 | -2646.24 | 2612.35 | 0.25020526 | 0.22995674 |
| 81.6–86.4 | -2646.24 | 2663.37 | 0.22914553 | 0.19000637 |
| 86.5–89.5 | -2701.35 | 2663.37 | 0.18919055 | 0.16456676 |
| 89.6–96.5 | -2701.35 | 2714.39 | 0.16374364 | 0.1068108 |
| 96.6–100.0 | -2756.45 | 2714.39 | 0.10598147 | 0.077781048 |

See the [initial model report](../initial_model_test_report.md) for the component maps and the [notebook](../initial_model_test.ipynb) for the calculation.
