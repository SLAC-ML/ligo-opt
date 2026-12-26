# Direct-cost MLP run2 findings

<!-- DIRECT_COST_RUN2_SHAPE_FINDINGS_BEGIN -->
## Shape-focused assessment of run2

The goal of this assessment is to reproduce the cost landscape well enough to show its basin and trends. Finding the exact best point is supplementary. On that goal, run2 is meaningful progress: the main models recover the broad low-cost region and the rise toward high-cost boundaries. Their detailed central contours are less reliable. The extended capacity probe reproduces the central bowl more clearly, while retaining extra local pockets.

Across all five main seeds, global log-cost Pearson correlation is 0.935–0.949, and global rank correlation is 0.809–0.858. Each model's lowest 697 predictions recovers 66.4%–73.7% of the 697 true low-cost points, with median 72.6%. These results support a reasonably correct coarse landscape and basin location, without claiming that every contour is correct.

The centers of those rank-defined predicted basins lie 18.1–77.5 m from the true basin centroid; the probe's centroid shift is 14.9 m. This supports correct coarse placement, while centroid agreement alone can hide holes or wrong internal curvature.

The inner-basin distinction matters: within the true core, main-model rank correlations range from -0.309 to 0.331, with median 0.080. Some seeds put smooth humps or off-center dips inside the broad basin. This is a local shape error, even when the outer landscape looks right; it is not merely failure to pick one exact minimum.

| Model | Global log-cost r | Global rank ρ | True-basin overlap | Inner-basin rank ρ |
| --- | --- | --- | --- | --- |
| seed_9302 | 0.949 | 0.858 | 73.0% | 0.207 |
| seed_9303 | 0.942 | 0.809 | 66.4% | 0.080 |
| seed_9304 | 0.948 | 0.847 | 69.9% | 0.331 |
| seed_9305 | 0.937 | 0.857 | 73.7% | -0.025 |
| seed_9306 | 0.935 | 0.850 | 72.6% | -0.309 |
| capacity_probe | 0.960 | 0.943 | 87.1% | 0.617 |
| linear_log_cost | 0.900 | 0.981 | 96.1% | 0.989 |
| stencil_run4_base | 0.819 | 0.832 | 77.3% | 0.327 |

## What is already useful

For showing the broad landscape, distinguishing the main good region from high-cost edges, and identifying a promising part of ROC space, the current NN has learned useful structure. It is reasonable to report that milestone without waiting for zero training loss or a perfect optimum. The five main fits should still be shown together because their finer internal patterns vary with initialization.

The capacity probe gives the strongest NN evidence for the desired approximate shape: global rank correlation 0.943, basin overlap 87.1%, and inner-basin rank correlation 0.617. Its core mean relative cost error is 5.17%. This is a useful approximate basin, with visible remaining distortions. It is a separately trained 5,000-epoch, zero-weight-decay, training-selected diagnostic, rather than one of the five 1,000-epoch validation-selected repeats.

The pointwise median map is included in the saved evidence as a descriptive aggregate. It is not another independently trained model and should not be used to disguise seed variability. No seed or checkpoint is selected by these grid shape scores.

## How to read the shape metrics and plots

Global log-cost Pearson correlation measures broad agreement after allowing an offset and positive scale in log cost. Rank correlation and equal-area basin overlap are insensitive to any strictly increasing transformation, including exponentiation. They therefore separate geometry and ordering from numerical cost calibration. A high global score can coexist with a distorted shallow inner bowl, so both full-domain and core scores are reported.

Every comparison uses the same externally calculated all-five stability mask. Matching blank unstable regions is supplied by that geometry filter, not learned by the NN. Shape correlations and basin overlaps are evaluated only within the 1,946 eligible points, so they assess predicted costs inside the domain.

The core is the 697 eligible cached points whose true Finesse cost is below 0.003. For basin overlap, each prediction selects its own lowest 697 eligible grid points. The overlap percentage is intersection divided by 697; precision and recall are equal because both regions have the same size. This measures footprint/location, not agreement with the literal predicted threshold 0.003. The core mask is a retrospective diagnostic and does not alter training or restrict a real optimization.

The full-domain rank maps use one common percentile color scale to expose broad ordering without cost offsets. The core maps use ranks only inside the true core to expose bowl inversions or displaced valleys. Overlap maps distinguish recovered, missed, and extra low-cost regions. The log-shape parity plots center and scale each surface over the benchmark for display only; no corrected NN, new loss, or deployment calibration is introduced.

Linear interpolation of the same 80 training log-cost labels provides a shape reference: basin overlap 96.1%, global rank correlation 0.981, and core rank correlation 0.989. It shows that the initial labels already describe this two-dimensional basin well. The NN need not match this reference perfectly to be useful, and the comparison does not establish how interpolation would perform in a higher-dimensional system.

## Fine structure and the remaining limit

The broad basin is learned more successfully than its detailed curvature. The 64×64 network is built from linear layers and SiLU activations, so the extra structures are smooth learned bends and pockets. They are not mathematical jumps introduced by the NN. Exponentiation is strictly increasing and cannot create or move the minima already present in its raw output. The external stability mask can introduce blank boundaries, which should be distinguished from NN features.

Exact-minimum gaps remain in the original tables below as secondary evidence. A single false pocket can dominate a predicted minimum even when most of the landscape has the right shape. Consequently, that one number should not be the headline verdict on broad shape. Conversely, matching the broad low-cost region does not establish that every local gradient is physically correct.

## What to report from this experiment

Full-batch direct-cost training reproduced the broad Finesse cost landscape and localized the low-cost ROC basin. Across five fresh initializations, the predicted low-cost regions recovered roughly two thirds to three quarters of the true basin. An extended fit increased basin recovery to about 87% and improved the inner-basin ordering, showing that the current MLP can learn a useful approximate shape. Remaining errors are mainly local distortions and extra pockets, rather than a complete failure to learn the landscape.

For the present aim of a useful approximate landscape, this is a reportable result. Further experiments should be driven by whether those local distortions matter to the intended use, rather than by a requirement for zero loss or an exact optimum. More training is not a prerequisite for reporting the broad-shape milestone established here.

## Verification and reproducibility

All completed checkpoints, splits, target normalization, and selected losses were checked against saved records. 39 original source/result files remained unchanged during the shape audit. All five main fits and the separate probe are evaluated; the grid is an already examined development benchmark. No weights were updated, no PSO was run, and no new Finesse powers were calculated.

Regenerate with the repository's ligoopt Python: -m analysis.surrogate_diagnostics.direct_cost_shape_audit, then -m analysis.surrogate_diagnostics.build_direct_cost_run2_report. The standard analysis/direct_cost_mlp.py --config archive/MLP/direct_cost/configs/run2.json --analyze-only command regenerates the original metric report; rerun this report builder afterward to restore the shape-focused interpretation.

[Executed run2 overview](results_overview_direct_cost_run2.ipynb) · [Shape audit evidence](outputs/direct_cost_run2_shape/summary.json)

## Broad landscape ordering

![Broad landscape ordering](outputs/direct_cost_run2_shape/figures/shape_maps.png)

## Inner-basin ordering

![Inner-basin ordering](outputs/direct_cost_run2_shape/figures/core_rank_maps.png)

## Low-cost basin overlap

![Low-cost basin overlap](outputs/direct_cost_run2_shape/figures/low_cost_region_overlap.png)

## Shape agreement independent of log-cost offset and scale

![Shape agreement independent of log-cost offset and scale](outputs/direct_cost_run2_shape/figures/log_shape_parity.png)

## Original metric tables and training plots

<!-- DIRECT_COST_RUN2_SHAPE_FINDINGS_END -->
This experiment predicts full cost directly from nominal ITM and ETM ROCs. It reuses stencil run4's 80 initial training designs and 15 validation designs; no online samples or new Finesse simulations are used.

Each main checkpoint is selected by validation log-cost MSE. Every initialization seed is reported. The cached Finesse grid is an already examined development benchmark and does not select checkpoints or seeds. The pointwise median map below is a descriptive summary, not a separately trained or selected model.

Invalid predictions are nonfinite or nonpositive costs. They receive infinite error in aggregate error metrics and cannot earn a top-k match. Finite-subset correlations and errors are labeled in the machine-readable results; a good finite-subset value does not erase invalid predictions.

## Saved-label fit

| Model | Train log MSE | Validation log MSE | Validation mean relative error | Invalid train | Invalid validation |
| --- | --- | --- | --- | --- | --- |
| seed_9302 | 0.13536 | 0.41484 | 69% | 0 | 0 |
| seed_9303 | 0.07073 | 0.34941 | 63.4% | 0 | 0 |
| seed_9304 | 0.081022 | 0.40874 | 71.6% | 0 | 0 |
| seed_9305 | 0.069703 | 0.55422 | 87.2% | 0 | 0 |
| seed_9306 | 0.18329 | 0.52779 | 94% | 0 | 0 |
| nearest_log_cost | 0 | 4.0531 | 8.56e+03% | 0 | 0 |
| linear_log_cost | 5.9781e-32 | 1.0476 | 209% | 0 | 0 |
| stencil_run4_base | undefined | undefined | undefined | — | — |
| pointwise_seed_median | undefined | undefined | undefined | — | — |

## Cached stable grid

| Model | Cost MAE | Core cost MAE | Core Spearman (valid pairs) | Top-50 overlap | Selected minimum true-cost gap | Invalid |
| --- | --- | --- | --- | --- | --- | --- |
| seed_9302 | 0.14135 | 0.00030631 | 0.20746 | 46% | 56.8% | 0 |
| seed_9303 | 0.15347 | 0.00051497 | 0.07964 | 2% | 72% | 0 |
| seed_9304 | 0.14804 | 0.0003954 | 0.33111 | 68% | 0.12% | 0 |
| seed_9305 | 0.16292 | 0.00042319 | -0.02533 | 0% | 16.6% | 0 |
| seed_9306 | 0.14732 | 0.00043123 | -0.3095 | 0% | 25.2% | 0 |
| nearest_log_cost | 0.41304 | 7.9393e-05 | 0.88726 | 64% | 3.56% | 0 |
| linear_log_cost | 0.14957 | 7.126e-05 | 0.98853 | 92% | 0.167% | 0 |
| stencil_run4_base | 0.20257 | 0.019194 | 0.32677 | 0% | 8.02% | 0 |
| pointwise_seed_median | 0.14936 | 0.00030543 | 0.1598 | 24% | 0.834% | 0 |

## Grid with training-coordinate matches removed

| Model | Points | Cost MAE | Core cost MAE | Invalid |
| --- | --- | --- | --- | --- |
| seed_9302 | 1946 | 0.14135 | 0.00030631 | 0 |
| seed_9303 | 1946 | 0.15347 | 0.00051497 | 0 |
| seed_9304 | 1946 | 0.14804 | 0.0003954 | 0 |
| seed_9305 | 1946 | 0.16292 | 0.00042319 | 0 |
| seed_9306 | 1946 | 0.14732 | 0.00043123 | 0 |
| nearest_log_cost | 1946 | 0.41304 | 7.9393e-05 | 0 |
| linear_log_cost | 1946 | 0.14957 | 7.126e-05 | 0 |
| stencil_run4_base | 1946 | 0.20257 | 0.019194 | 0 |
| pointwise_seed_median | 1946 | 0.14936 | 0.00030543 | 0 |

## Grid with training and validation coordinate matches removed

| Model | Points | Cost MAE | Core cost MAE | Invalid |
| --- | --- | --- | --- | --- |
| seed_9302 | 1946 | 0.14135 | 0.00030631 | 0 |
| seed_9303 | 1946 | 0.15347 | 0.00051497 | 0 |
| seed_9304 | 1946 | 0.14804 | 0.0003954 | 0 |
| seed_9305 | 1946 | 0.16292 | 0.00042319 | 0 |
| seed_9306 | 1946 | 0.14732 | 0.00043123 | 0 |
| nearest_log_cost | 1946 | 0.41304 | 7.9393e-05 | 0 |
| linear_log_cost | 1946 | 0.14957 | 7.126e-05 | 0 |
| stencil_run4_base | 1946 | 0.20257 | 0.019194 | 0 |
| pointwise_seed_median | 1946 | 0.14936 | 0.00030543 | 0 |

## All main seeds: median and range

| Domain | Metric | Median | Minimum | Maximum |
| --- | --- | --- | --- | --- |
| training | log_cost_mse | 0.081022 | 0.069703 | 0.18329 |
| training | mean_absolute_cost_error | 0.17116 | 0.099509 | 0.25966 |
| training | mean_absolute_relative_cost_error | 21.2% | 19% | 31.7% |
| validation | log_cost_mse | 0.41484 | 0.34941 | 0.55422 |
| validation | mean_absolute_cost_error | 0.011829 | 0.0078004 | 0.015071 |
| validation | mean_absolute_relative_cost_error | 71.6% | 63.4% | 94% |
| grid_stable | log_cost_mse | 0.447 | 0.40141 | 0.5068 |
| grid_stable | mean_absolute_cost_error | 0.14804 | 0.14135 | 0.16292 |
| grid_stable | mean_absolute_relative_cost_error | 51% | 43.6% | 55.1% |
| grid_core | log_cost_mse | 0.047063 | 0.022086 | 0.050875 |
| grid_core | mean_absolute_cost_error | 0.00042319 | 0.00030631 | 0.00051497 |
| grid_core | mean_absolute_relative_cost_error | 15.5% | 11.3% | 19% |
| grid_stable_excluding_training | log_cost_mse | 0.447 | 0.40141 | 0.5068 |
| grid_stable_excluding_training | mean_absolute_cost_error | 0.14804 | 0.14135 | 0.16292 |
| grid_stable_excluding_training | mean_absolute_relative_cost_error | 51% | 43.6% | 55.1% |

## All main seeds: ranking median and range

| Domain | Metric | Median | Minimum | Maximum |
| --- | --- | --- | --- | --- |
| grid_ranking | top_k_overlap_fraction | 2% | 0% | 68% |
| grid_ranking | selected_minimum_true_cost_gap | 25.2% | 0.12% | 72% |
| grid_ranking | selected_minimum_cached_true_cost_rank | 764 | 7 | 1125 |
| grid_ranking | invalid_prediction_count | 0 | 0 | 0 |
| core_ranking | top_k_overlap_fraction | 4% | 0% | 70% |
| core_ranking | selected_minimum_true_cost_gap | 1.81% | 0.12% | 21.5% |
| core_ranking | selected_minimum_cached_true_cost_rank | 86 | 7 | 692 |
| core_ranking | invalid_prediction_count | 0 | 0 | 0 |

## Main fit settings and checkpoint selection

| Seed | Epochs | Updates per epoch | Total updates | Weight decay | Selected epoch | Selection |
| --- | --- | --- | --- | --- | --- | --- |
| 9302 | 1000 | 1 | 1000 | 0.0001 | 905 | validation |
| 9303 | 1000 | 1 | 1000 | 0.0001 | 1000 | validation |
| 9304 | 1000 | 1 | 1000 | 0.0001 | 1000 | validation |
| 9305 | 1000 | 1 | 1000 | 0.0001 | 916 | validation |
| 9306 | 1000 | 1 | 1000 | 0.0001 | 716 | validation |

## Interpretation and provenance

The comparison domain contains 1946 all-five-stable grid points, including 697 core points with true cost below 0.003. Coordinate matching uses an absolute ROC tolerance of 1e-8 m and zero relative tolerance.

Stable-grid coordinate matches: 0 training and 0 validation. Machine-readable results also exclude both training and validation matches; no claim of a fresh independent test is made.

Nearest and linear baselines are fit to training log costs only. Linear interpolation uses nearest-neighbor log cost outside the training convex hull; its coverage is reported below. Stencil run4 base uses the saved cached prediction array without retraining or new inference.

All cost maps use viridis_r with the fixed run4 logarithmic limits 0.0024621424 to 1.5973509. Display saturation does not clip saved predictions or metrics. Gray/blank regions are outside the geometric domain or have invalid predictions.

A successful training fit with weaker validation/grid performance points toward coverage or generalization. Poor held-out performance alone does not demonstrate inadequate MLP capacity. The extended zero-weight-decay capacity probe is a separate training-fit diagnostic, not a matched-budget contender.

## Linear interpolation coverage

| Domain | Queries | Inside training hull | Nearest fallbacks |
| --- | --- | --- | --- |
| train | 80 | 80 | 0 |
| validation | 15 | 15 | 0 |
| grid | 2500 | 1970 | 530 |
| stable_grid | 1946 | 1837 | 109 |

## Separate extended capacity probe

| Selection | Training log MSE | Training mean relative error | Validation log MSE | Invalid train |
| --- | --- | --- | --- | --- |
| Training loss only | 0.0066623 | 4.29% | 0.50335 | 0 |

Capacity probe: 5000 epochs, weight decay 0.0, selected epoch 5000. Validation does not select this checkpoint.

## Cost maps

![Cost maps](outputs/direct_cost_run2/figures/cost_maps.png)

## Relative error maps

![Relative error maps](outputs/direct_cost_run2/figures/relative_error_maps.png)

## Training curves

![Training curves](outputs/direct_cost_run2/figures/training_curves.png)

## Saved-label parity

![Saved-label parity](outputs/direct_cost_run2/figures/saved_label_parity.png)

## Separate capacity probe

![Separate capacity probe](outputs/direct_cost_run2/figures/capacity_probe_curves.png)

## Source records

```json
{
  "benchmark": {
    "source": "/home/xuesi.ma/ligo-opt/analysis/surrogate_diagnostics/outputs/stencil_run4_grid/cost_grids.npz",
    "source_sha256": "fb8e6108214ce212e7f7aa804ffd15dc18d1a9cd407f1d76ca57714928cb9c2d",
    "shape": [
      50,
      50
    ],
    "stable_count": 1946,
    "core_count": 697,
    "core_true_cost_threshold": 0.003,
    "training_overlap_count": 0,
    "validation_overlap_count": 0,
    "overlap_absolute_tolerance_m": 1e-08,
    "cost_color_limits": [
      0.0024621424379630977,
      1.597350944792168
    ]
  },
  "manifest": {
    "schema_version": 1,
    "experiment": "direct_cost_run2_from_stencil_run4_initial",
    "sources": {
      "base_data": {
        "path": "/home/xuesi.ma/ligo-opt/MLP/stencil/data/run4/base_500.h5",
        "sha256": "66af0fc0f0122d9119e69436ab6f732308eb45ea530150564eae603758dd721d"
      },
      "supplemental_training_data": {
        "path": "/home/xuesi.ma/ligo-opt/MLP/stencil/data/run4/initial_extra_train_85.h5",
        "sha256": "8e661bdf5f6bfa6abc3f855e07ca45abcd95b25833a14393db867ad0cfd41b18"
      },
      "role_manifest": {
        "path": "/home/xuesi.ma/ligo-opt/MLP/stencil/experiments/run4/manifest.json",
        "sha256": "9389014af5a3d0b008bac9f2f9362c93ede0ff5521ea41a4165a52bb45fa45b4"
      },
      "reference_checkpoint": {
        "path": "/home/xuesi.ma/ligo-opt/MLP/stencil/models/run4/base_500_stencil.pt",
        "sha256": "a5381dad26ff06404c808c8ce27284ef9ef62c6aef1bbfafdce4e32fda9a349a"
      },
      "initial_samples": {
        "path": "/home/xuesi.ma/ligo-opt/MLP/stencil/data/run4/initial_samples.csv",
        "sha256": "675972b6b00ecbc2a8e6b9aa27e72cc9ff5a2467465a76b6e8f4f29515e63a8f"
      }
    },
    "detector": "p_ITM_p2_i",
    "split_seed": 9302,
    "stability_policy": "all_five",
    "cavity_length_m": 3994.47,
    "perturbation_fraction": 0.0033,
    "training_design_count": 80,
    "validation_design_count": 15,
    "original_training_design_count": 63,
    "supplemental_training_design_count": 17,
    "source_power_label_count": 475,
    "excluded_original_training_design_count": 17,
    "excluded_original_validation_design_count": 5,
    "original_training_group_indices": [
      39,
      47,
      77,
      41,
      34,
      71,
      57,
      8,
      49,
      6,
      31,
      13,
      15,
      58,
      48,
      2,
      96,
      14,
      25,
      3,
      95,
      55,
      87,
      12,
      93,
      21,
      80,
      73,
      66,
      61,
      1,
      67,
      91,
      35,
      60,
      5,
      16,
      86,
      45,
      46,
      20,
      89,
      22,
      23,
      79,
      63,
      0,
      9,
      70,
      54,
      69,
      78,
      43,
      56,
      64,
      85,
      40,
      7,
      42,
      30,
      75,
      84,
      37,
      24,
      92,
      59,
      51,
      17,
      98,
      19,
      36,
      26,
      53,
      83,
      52,
      72,
      50,
      76,
      97,
      82
    ],
    "original_validation_group_indices": [
      68,
      28,
      44,
      65,
      90,
      94,
      99,
      29,
      74,
      32,
      62,
      18,
      10,
      81,
      38,
      88,
      33,
      27,
      11,
      4
    ],
    "eligible_original_training_group_indices": [
      39,
      47,
      77,
      34,
      71,
      8,
      49,
      6,
      13,
      15,
      58,
      48,
      2,
      96,
      25,
      3,
      95,
      55,
      87,
      12,
      21,
      80,
      73,
      66,
      61,
      1,
      67,
      35,
      16,
      86,
      45,
      46,
      89,
      22,
      23,
      0,
      9,
      70,
      54,
      78,
      43,
      64,
      85,
      40,
      7,
      42,
      30,
      75,
      84,
      37,
      24,
      59,
      51,
      17,
      26,
      53,
      83,
      52,
      72,
      50,
      76,
      97,
      82
    ],
    "eligible_original_validation_group_indices": [
      68,
      28,
      44,
      65,
      90,
      94,
      29,
      74,
      62,
      18,
      10,
      38,
      88,
      27,
      11
    ],
    "training_design_ids": [
      "/home/xuesi.ma/ligo-opt/MLP/stencil/data/run4/base_500.h5:design_39",
      "/home/xuesi.ma/ligo-opt/MLP/stencil/data/run4/base_500.h5:design_47",
      "/home/xuesi.ma/ligo-opt/MLP/stencil/data/run4/base_500.h5:design_77",
      "/home/xuesi.ma/ligo-opt/MLP/stencil/data/run4/base_500.h5:design_34",
      "/home/xuesi.ma/ligo-opt/MLP/stencil/data/run4/base_500.h5:design_71",
      "/home/xuesi.ma/ligo-opt/MLP/stencil/data/run4/base_500.h5:design_8",
      "/home/xuesi.ma/ligo-opt/MLP/stencil/data/run4/base_500.h5:design_49",
      "/home/xuesi.ma/ligo-opt/MLP/stencil/data/run4/base_500.h5:design_6",
      "/home/xuesi.ma/ligo-opt/MLP/stencil/data/run4/base_500.h5:design_13",
      "/home/xuesi.ma/ligo-opt/MLP/stencil/data/run4/base_500.h5:design_15",
      "/home/xuesi.ma/ligo-opt/MLP/stencil/data/run4/base_500.h5:design_58",
      "/home/xuesi.ma/ligo-opt/MLP/stencil/data/run4/base_500.h5:design_48",
      "/home/xuesi.ma/ligo-opt/MLP/stencil/data/run4/base_500.h5:design_2",
      "/home/xuesi.ma/ligo-opt/MLP/stencil/data/run4/base_500.h5:design_96",
      "/home/xuesi.ma/ligo-opt/MLP/stencil/data/run4/base_500.h5:design_25",
      "/home/xuesi.ma/ligo-opt/MLP/stencil/data/run4/base_500.h5:design_3",
      "/home/xuesi.ma/ligo-opt/MLP/stencil/data/run4/base_500.h5:design_95",
      "/home/xuesi.ma/ligo-opt/MLP/stencil/data/run4/base_500.h5:design_55",
      "/home/xuesi.ma/ligo-opt/MLP/stencil/data/run4/base_500.h5:design_87",
      "/home/xuesi.ma/ligo-opt/MLP/stencil/data/run4/base_500.h5:design_12",
      "/home/xuesi.ma/ligo-opt/MLP/stencil/data/run4/base_500.h5:design_21",
      "/home/xuesi.ma/ligo-opt/MLP/stencil/data/run4/base_500.h5:design_80",
      "/home/xuesi.ma/ligo-opt/MLP/stencil/data/run4/base_500.h5:design_73",
      "/home/xuesi.ma/ligo-opt/MLP/stencil/data/run4/base_500.h5:design_66",
      "/home/xuesi.ma/ligo-opt/MLP/stencil/data/run4/base_500.h5:design_61",
      "/home/xuesi.ma/ligo-opt/MLP/stencil/data/run4/base_500.h5:design_1",
      "/home/xuesi.ma/ligo-opt/MLP/stencil/data/run4/base_500.h5:design_67",
      "/home/xuesi.ma/ligo-opt/MLP/stencil/data/run4/base_500.h5:design_35",
      "/home/xuesi.ma/ligo-opt/MLP/stencil/data/run4/base_500.h5:design_16",
      "/home/xuesi.ma/ligo-opt/MLP/stencil/data/run4/base_500.h5:design_86",
      "/home/xuesi.ma/ligo-opt/MLP/stencil/data/run4/base_500.h5:design_45",
      "/home/xuesi.ma/ligo-opt/MLP/stencil/data/run4/base_500.h5:design_46",
      "/home/xuesi.ma/ligo-opt/MLP/stencil/data/run4/base_500.h5:design_89",
      "/home/xuesi.ma/ligo-opt/MLP/stencil/data/run4/base_500.h5:design_22",
      "/home/xuesi.ma/ligo-opt/MLP/stencil/data/run4/base_500.h5:design_23",
      "/home/xuesi.ma/ligo-opt/MLP/stencil/data/run4/base_500.h5:design_0",
      "/home/xuesi.ma/ligo-opt/MLP/stencil/data/run4/base_500.h5:design_9",
      "/home/xuesi.ma/ligo-opt/MLP/stencil/data/run4/base_500.h5:design_70",
      "/home/xuesi.ma/ligo-opt/MLP/stencil/data/run4/base_500.h5:design_54",
      "/home/xuesi.ma/ligo-opt/MLP/stencil/data/run4/base_500.h5:design_78",
      "/home/xuesi.ma/ligo-opt/MLP/stencil/data/run4/base_500.h5:design_43",
      "/home/xuesi.ma/ligo-opt/MLP/stencil/data/run4/base_500.h5:design_64",
      "/home/xuesi.ma/ligo-opt/MLP/stencil/data/run4/base_500.h5:design_85",
      "/home/xuesi.ma/ligo-opt/MLP/stencil/data/run4/base_500.h5:design_40",
      "/home/xuesi.ma/ligo-opt/MLP/stencil/data/run4/base_500.h5:design_7",
      "/home/xuesi.ma/ligo-opt/MLP/stencil/data/run4/base_500.h5:design_42",
      "/home/xuesi.ma/ligo-opt/MLP/stencil/data/run4/base_500.h5:design_30",
      "/home/xuesi.ma/ligo-opt/MLP/stencil/data/run4/base_500.h5:design_75",
      "/home/xuesi.ma/ligo-opt/MLP/stencil/data/run4/base_500.h5:design_84",
      "/home/xuesi.ma/ligo-opt/MLP/stencil/data/run4/base_500.h5:design_37",
      "/home/xuesi.ma/ligo-opt/MLP/stencil/data/run4/base_500.h5:design_24",
      "/home/xuesi.ma/ligo-opt/MLP/stencil/data/run4/base_500.h5:design_59",
      "/home/xuesi.ma/ligo-opt/MLP/stencil/data/run4/base_500.h5:design_51",
      "/home/xuesi.ma/ligo-opt/MLP/stencil/data/run4/base_500.h5:design_17",
      "/home/xuesi.ma/ligo-opt/MLP/stencil/data/run4/base_500.h5:design_26",
      "/home/xuesi.ma/ligo-opt/MLP/stencil/data/run4/base_500.h5:design_53",
      "/home/xuesi.ma/ligo-opt/MLP/stencil/data/run4/base_500.h5:design_83",
      "/home/xuesi.ma/ligo-opt/MLP/stencil/data/run4/base_500.h5:design_52",
      "/home/xuesi.ma/ligo-opt/MLP/stencil/data/run4/base_500.h5:design_72",
      "/home/xuesi.ma/ligo-opt/MLP/stencil/data/run4/base_500.h5:design_50",
      "/home/xuesi.ma/ligo-opt/MLP/stencil/data/run4/base_500.h5:design_76",
      "/home/xuesi.ma/ligo-opt/MLP/stencil/data/run4/base_500.h5:design_97",
      "/home/xuesi.ma/ligo-opt/MLP/stencil/data/run4/base_500.h5:design_82",
      "/home/xuesi.ma/ligo-opt/MLP/stencil/data/run4/initial_extra_train_85.h5:design_0",
      "/home/xuesi.ma/ligo-opt/MLP/stencil/data/run4/initial_extra_train_85.h5:design_1",
      "/home/xuesi.ma/ligo-opt/MLP/stencil/data/run4/initial_extra_train_85.h5:design_2",
      "/home/xuesi.ma/ligo-opt/MLP/stencil/data/run4/initial_extra_train_85.h5:design_3",
      "/home/xuesi.ma/ligo-opt/MLP/stencil/data/run4/initial_extra_train_85.h5:design_4",
      "/home/xuesi.ma/ligo-opt/MLP/stencil/data/run4/initial_extra_train_85.h5:design_5",
      "/home/xuesi.ma/ligo-opt/MLP/stencil/data/run4/initial_extra_train_85.h5:design_6",
      "/home/xuesi.ma/ligo-opt/MLP/stencil/data/run4/initial_extra_train_85.h5:design_7",
      "/home/xuesi.ma/ligo-opt/MLP/stencil/data/run4/initial_extra_train_85.h5:design_8",
      "/home/xuesi.ma/ligo-opt/MLP/stencil/data/run4/initial_extra_train_85.h5:design_9",
      "/home/xuesi.ma/ligo-opt/MLP/stencil/data/run4/initial_extra_train_85.h5:design_10",
      "/home/xuesi.ma/ligo-opt/MLP/stencil/data/run4/initial_extra_train_85.h5:design_11",
      "/home/xuesi.ma/ligo-opt/MLP/stencil/data/run4/initial_extra_train_85.h5:design_12",
      "/home/xuesi.ma/ligo-opt/MLP/stencil/data/run4/initial_extra_train_85.h5:design_13",
      "/home/xuesi.ma/ligo-opt/MLP/stencil/data/run4/initial_extra_train_85.h5:design_14",
      "/home/xuesi.ma/ligo-opt/MLP/stencil/data/run4/initial_extra_train_85.h5:design_15",
      "/home/xuesi.ma/ligo-opt/MLP/stencil/data/run4/initial_extra_train_85.h5:design_16"
    ],
    "validation_design_ids": [
      "/home/xuesi.ma/ligo-opt/MLP/stencil/data/run4/base_500.h5:design_68",
      "/home/xuesi.ma/ligo-opt/MLP/stencil/data/run4/base_500.h5:design_28",
      "/home/xuesi.ma/ligo-opt/MLP/stencil/data/run4/base_500.h5:design_44",
      "/home/xuesi.ma/ligo-opt/MLP/stencil/data/run4/base_500.h5:design_65",
      "/home/xuesi.ma/ligo-opt/MLP/stencil/data/run4/base_500.h5:design_90",
      "/home/xuesi.ma/ligo-opt/MLP/stencil/data/run4/base_500.h5:design_94",
      "/home/xuesi.ma/ligo-opt/MLP/stencil/data/run4/base_500.h5:design_29",
      "/home/xuesi.ma/ligo-opt/MLP/stencil/data/run4/base_500.h5:design_74",
      "/home/xuesi.ma/ligo-opt/MLP/stencil/data/run4/base_500.h5:design_62",
      "/home/xuesi.ma/ligo-opt/MLP/stencil/data/run4/base_500.h5:design_18",
      "/home/xuesi.ma/ligo-opt/MLP/stencil/data/run4/base_500.h5:design_10",
      "/home/xuesi.ma/ligo-opt/MLP/stencil/data/run4/base_500.h5:design_38",
      "/home/xuesi.ma/ligo-opt/MLP/stencil/data/run4/base_500.h5:design_88",
      "/home/xuesi.ma/ligo-opt/MLP/stencil/data/run4/base_500.h5:design_27",
      "/home/xuesi.ma/ligo-opt/MLP/stencil/data/run4/base_500.h5:design_11"
    ],
    "reserved_evaluation_design_ids": [
      "evaluation_000",
      "evaluation_001",
      "evaluation_002",
      "evaluation_003",
      "evaluation_004"
    ],
    "input_normalization_policy": "frozen_run4_original_unfiltered_training_split",
    "input_mean": [
      -2767.828127967119,
      2990.5579463042245
    ],
    "input_scale": [
      769.1964595942336,
      730.2912306152233
    ],
    "target_transform": "(log(cost)-training_log_mean)/training_log_population_std",
    "target_mean": -4.286065102023831,
    "target_scale": 2.448052309310732,
    "cost_definition": "0.5/P0 + 0.5*sum(abs(P_partner-P0)/actual_saved_ROC_step)",
    "cost_weights": {
      "inverse_nominal_power": 0.5,
      "perturbation_sensitivity": 0.5
    },
    "reference_cost_max_absolute_difference": 1.4566126083082054e-13,
    "reference_training_row_count": 400,
    "optimizer_updates_per_epoch": 1,
    "train_cost_range": [
      0.00247396258238461,
      17.477510694874418
    ],
    "validation_cost_range": [
      0.002515264223133017,
      0.04547712165252345
    ],
    "power_simulations_performed_during_preparation": 0,
    "beam_traces_performed_during_preparation": 0,
    "evaluation_labels_opened_during_preparation": false,
    "trained_weights_reused": false
  },
  "checkpoints": [
    {
      "seed": 9302,
      "checkpoint_path": "/home/xuesi.ma/ligo-opt/MLP/direct_cost/models/run2/seed9302/best.pt",
      "best_epoch": 905,
      "best_score": 0.06922139183907837,
      "selection": "validation",
      "run_kind": "main",
      "settings": {
        "epochs": 1000,
        "updates_per_epoch": 1,
        "learning_rate": 0.001,
        "weight_decay": 0.0001,
        "hidden_sizes": [
          64,
          64
        ],
        "print_interval": 50
      },
      "completed_epochs": 1000,
      "completed_optimizer_steps": 1000
    },
    {
      "seed": 9303,
      "checkpoint_path": "/home/xuesi.ma/ligo-opt/MLP/direct_cost/models/run2/seed9303/best.pt",
      "best_epoch": 1000,
      "best_score": 0.05830294876064703,
      "selection": "validation",
      "run_kind": "main",
      "settings": {
        "epochs": 1000,
        "updates_per_epoch": 1,
        "learning_rate": 0.001,
        "weight_decay": 0.0001,
        "hidden_sizes": [
          64,
          64
        ],
        "print_interval": 50
      },
      "completed_epochs": 1000,
      "completed_optimizer_steps": 1000
    },
    {
      "seed": 9304,
      "checkpoint_path": "/home/xuesi.ma/ligo-opt/MLP/direct_cost/models/run2/seed9304/best.pt",
      "best_epoch": 1000,
      "best_score": 0.06820360870561065,
      "selection": "validation",
      "run_kind": "main",
      "settings": {
        "epochs": 1000,
        "updates_per_epoch": 1,
        "learning_rate": 0.001,
        "weight_decay": 0.0001,
        "hidden_sizes": [
          64,
          64
        ],
        "print_interval": 50
      },
      "completed_epochs": 1000,
      "completed_optimizer_steps": 1000
    },
    {
      "seed": 9305,
      "checkpoint_path": "/home/xuesi.ma/ligo-opt/MLP/direct_cost/models/run2/seed9305/best.pt",
      "best_epoch": 916,
      "best_score": 0.09247807394868257,
      "selection": "validation",
      "run_kind": "main",
      "settings": {
        "epochs": 1000,
        "updates_per_epoch": 1,
        "learning_rate": 0.001,
        "weight_decay": 0.0001,
        "hidden_sizes": [
          64,
          64
        ],
        "print_interval": 50
      },
      "completed_epochs": 1000,
      "completed_optimizer_steps": 1000
    },
    {
      "seed": 9306,
      "checkpoint_path": "/home/xuesi.ma/ligo-opt/MLP/direct_cost/models/run2/seed9306/best.pt",
      "best_epoch": 716,
      "best_score": 0.08806870781517345,
      "selection": "validation",
      "run_kind": "main",
      "settings": {
        "epochs": 1000,
        "updates_per_epoch": 1,
        "learning_rate": 0.001,
        "weight_decay": 0.0001,
        "hidden_sizes": [
          64,
          64
        ],
        "print_interval": 50
      },
      "completed_epochs": 1000,
      "completed_optimizer_steps": 1000
    }
  ],
  "capacity_probe": {
    "selection": "Training loss only; extended budget and zero weight decay",
    "seed": 9302,
    "checkpoint_path": "/home/xuesi.ma/ligo-opt/MLP/direct_cost/models/run2/capacity_probe/best.pt",
    "best_epoch": 5000,
    "best_score": 0.0011116902153359845,
    "settings": {
      "epochs": 5000,
      "updates_per_epoch": 1,
      "learning_rate": 0.001,
      "weight_decay": 0.0,
      "hidden_sizes": [
        64,
        64
      ],
      "print_interval": 50
    },
    "completed_epochs": 5000,
    "completed_optimizer_steps": 5000,
    "training": {
      "selected_count": 80,
      "finite_positive_prediction_count": 80,
      "invalid_prediction_count": 0,
      "all_predictions_valid": true,
      "mean_absolute_cost_error": 0.010743779113716975,
      "median_absolute_cost_error": 0.00014873139834822857,
      "mean_absolute_relative_cost_error": 0.04287578310146285,
      "median_absolute_relative_cost_error": 0.021319134240152242,
      "log_cost_mae": 0.041901126267131536,
      "log_cost_mse": 0.0066623151142093644,
      "finite_subset_mean_absolute_cost_error": 0.010743779113716975,
      "finite_subset_mean_absolute_relative_cost_error": 0.04287578310146285,
      "finite_subset_spearman": 0.9844819503047352,
      "spearman_pair_count": 80
    },
    "validation": {
      "selected_count": 15,
      "finite_positive_prediction_count": 15,
      "invalid_prediction_count": 0,
      "all_predictions_valid": true,
      "mean_absolute_cost_error": 0.016704180578794678,
      "median_absolute_cost_error": 0.00038613192575459587,
      "mean_absolute_relative_cost_error": 0.8043569896371638,
      "median_absolute_relative_cost_error": 0.12109073173990002,
      "log_cost_mae": 0.3801974596223053,
      "log_cost_mse": 0.503345597934565,
      "finite_subset_mean_absolute_cost_error": 0.016704180578794678,
      "finite_subset_mean_absolute_relative_cost_error": 0.8043569896371638,
      "finite_subset_spearman": 0.9357142857142854,
      "spearman_pair_count": 15
    }
  }
}
```
