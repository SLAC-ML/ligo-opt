# Direct-cost MLP run1 findings

<!-- DIRECT_COST_RUN1_RAW_OUTPUT_BEGIN -->
## Raw NN output before conversion

These plots evaluate model(inputs) directly: z = (ln C − μ)/σ. Neither target de-standardization nor exponentiation is applied to the plotted NN values. The 200×200 heatmaps use common linear colors and the 3D surfaces share a z range. Line cuts contain 1,001 direct evaluations each, including local cuts through the capacity probe's false minimum. The strongest sampled grid edges receive another 1,001-point raw-output and autograd-slope check. The Linear/SiLU backbone is smooth: steep walls and folds can occur, but the NN has no mathematical jump at finite inputs. Gray/blank regions and broken curve segments mark the external all-five stability mask. The finite sampled plots do not prove a bound on every possible slope. The earlier cost heatmaps already used logarithmic colors, so their visible structure need not disappear here.

### Raw NN output maps

![Raw NN output maps](outputs/direct_cost_run1_raw_output/raw_output_maps.png)

### Raw NN output surfaces

![Raw NN output surfaces](outputs/direct_cost_run1_raw_output/raw_output_surfaces.png)

### Raw output cuts and continuity checks

![Raw output cuts and continuity checks](outputs/direct_cost_run1_raw_output/raw_output_slices.png)

### Raw-output gradient maps

![Raw-output gradient maps](outputs/direct_cost_run1_raw_output/raw_output_gradients.png)

<!-- DIRECT_COST_RUN1_RAW_OUTPUT_END -->
<!-- DIRECT_COST_RUN1_ANALYSIS_BEGIN -->
## Completed-run conclusions

Direct-cost supervision improves numerical cost accuracy, but the matched-budget MLP is not yet reliable for choosing a design. Median core cost MAE is 0.000529719, a 97.2% reduction from stencil run4 base. Nevertheless, four of five seeds have negative core rank correlation and zero overlap with the best 50 cached designs. The median true-cost gap at the predicted minimum is 26.55%.

The fixed 64×64 backbone can fit these training labels closely: the separate extended probe reaches 2.70% mean training relative error and 3.25% core-grid relative error. Its global prediction still contains a false low-cost pocket. This run does not establish inadequate MLP capacity, and longer fitting alone does not establish a reliable optimizer surrogate.

| Model | Core mean relative error | Core rank correlation | Top-50 overlap | True-cost gap at predicted minimum |
| --- | --- | --- | --- | --- |
| seed_9302 | 26.24% | -0.153 | 0% | 26.554% |
| seed_9303 | 12.52% | -0.333 | 0% | 30.593% |
| seed_9304 | 15.69% | -0.362 | 0% | 36.140% |
| seed_9305 | 59.78% | 0.859 | 66% | 0.146% |
| seed_9306 | 19.73% | -0.526 | 0% | 19.325% |
| linear_log_cost | 2.52% | 0.989 | 92% | 0.167% |
| stencil_run4_base | 709.22% | 0.327 | 0% | 8.022% |
| capacity_probe (separate extended diagnostic) | 3.25% | 0.849 | 22% | 50.557% |

Core means the 697 stable cached points whose true Finesse cost is below 0.003. These truth-defined subsets diagnose error and local ordering; they cannot be used to restrict a real search without knowing the true costs. Gaps above compare candidates with the same eligible cached grid best, not with a newly simulated optimum or an online PSO result.

## What this says about the model and the data

The main seeds are not accurate fits of the 80 training costs at their validation-selected epochs: mean training relative errors range from 37.1% to 165.2%. Four selected epochs lie between 942 and 969; seed 9305 retains epoch 53. It has the weakest absolute validation log-MSE but the best grid minimum (rank 9, gap 0.146%). Absolute calibration and correct local ordering are different properties; this seed is an exception, not evidence that the procedure works reliably.

Linear interpolation of the same 80 training log-cost labels already reconstructs the low-cost region well: 2.52% core mean relative error, rank correlation 0.989, 92% top-50 overlap, and a 0.167% selected-minimum gap. The central samples contain useful information. This baseline is particularly favorable for this two-dimensional problem and does not imply equivalent performance in a larger design space.

The true cost varies by only about 0.000536 across the core. The main models' median absolute core error, about 0.000530, is nearly as large as that entire variation. Thus a cost error that looks small on the full map can overwhelm the differences that determine the best design. Most main seeds reproduce cost magnitude much better than the stencil baseline while reversing part of this shallow basin.

Data coverage is uneven: training costs span 0.002474 to 17.478, whereas validation costs span 0.002515 to 0.045477. There are 27 core training designs and only four core validation designs. A single aggregate validation log-MSE over 15 designs does not certify local ranking or eliminate underestimated pockets between labels. There are no exact training or validation coordinate matches on the cached grid.

## The capacity probe: better local fit, a false global minimum

This probe changes two factors together: 5,000 epochs instead of 1,000, and zero weight decay instead of 0.0001. It selects epoch 4,964 by training loss. Its results show the effect of the combined diagnostic; they do not isolate the benefit of more epochs from the benefit of removing weight decay.

Saved-checkpoint inference on all 1,946 stable grid points gives 3.25% core mean relative error and 0.849 core rank correlation. However, its global predicted minimum is at ITM ROC -1764.612 m and ETM ROC 2714.388 m: predicted cost 0.00199664, cached Finesse cost 0.00370693, gap 50.56%, and true rank 999. The point is inside the training convex hull. This is a false pocket between samples, not a violation of the geometric stability filter.

Validation errors are also uneven. The probe's mean relative error is 68.70%, but its median is only 6.74%. Two designs have errors of approximately 553% and 309%; the three largest errors account for 89.3% of the summed relative error. Describe this as good typical accuracy with remaining large failures, rather than uniformly poor validation predictions.

Restricting the probe's search to the true core would give a 1.13% gap, but that is an oracle diagnostic requiring true costs. Its unrestricted 50.56% gap is the relevant result for selecting a design from model predictions alone.

## Recommended next experiment

Keep the current backbone, data split, and direct log-cost target for the next offline control. Extend the five main seeds to a fixed 5,000-epoch budget while keeping weight decay at 0.0001 and retaining validation checkpoint selection. This isolates training budget from the zero-decay capacity probe. Save periodic checkpoints and monitor core-validation calibration and ranking alongside aggregate loss; with only four core validation designs, treat those regional measures as diagnostics rather than a well-established selection rule.

Use the interpolation baseline and the existing grid as fixed development comparisons, and report every seed. If false pockets persist after convergence improves, test a separate local-ordering or region-weighted objective using training labels. Do not combine a new architecture, more data, and a new loss in the same comparison. A further PSO run is unlikely to diagnose this issue as clearly as the current offline tests.

## Verification and reproducibility

All six completed fits passed independent source, split, checkpoint-hash, history, selection-score, and reloaded-inference checks. Each main fit has 1,000 epochs and 13,000 updates; the probe has 5,000 epochs and 65,000 updates. Original models, histories, prepared data, and cached-grid inputs were unchanged by this analysis. Additional capacity-grid predictions use existing weights only; no training, PSO, beam trace, or new Finesse simulation was performed.

Regenerate the audit with the repository's ligoopt Python and -m analysis.surrogate_diagnostics.direct_cost_run_audit; then run -m analysis.surrogate_diagnostics.build_direct_cost_run1_report. The standard analysis/direct_cost_mlp.py --analyze-only command recreates the original metric report; rerun this builder afterward to restore these completed-run conclusions.

[Executed overview notebook](results_overview_direct_cost_run1.ipynb) · [Audit evidence](outputs/direct_cost_run1_audit/summary.json)

## Initial design coverage

![Initial design coverage](outputs/direct_cost_run1_audit/figures/initial_design_coverage.png)

## Local ordering in the true low-cost region

![Local ordering in the true low-cost region](outputs/direct_cost_run1_audit/figures/core_rank_maps.png)

## Capacity probe and interpolation at a narrower cost scale

![Capacity probe and interpolation at a narrower cost scale](outputs/direct_cost_run1_audit/figures/capacity_probe_local_cost_map.png)

## Original run tables and figures

<!-- DIRECT_COST_RUN1_ANALYSIS_END -->
This experiment predicts full cost directly from nominal ITM and ETM ROCs. It reuses stencil run4's 80 initial training designs and 15 validation designs; no online samples or new Finesse simulations are used.

Each main checkpoint is selected by validation log-cost MSE. Every initialization seed is reported. The cached Finesse grid is an already examined development benchmark and does not select checkpoints or seeds. The pointwise median map below is a descriptive summary, not a separately trained or selected model.

Invalid predictions are nonfinite or nonpositive costs. They receive infinite error in aggregate error metrics and cannot earn a top-k match. Finite-subset correlations and errors are labeled in the machine-readable results; a good finite-subset value does not erase invalid predictions.

## Saved-label fit

| Model | Train log MSE | Validation log MSE | Validation mean relative error | Invalid train | Invalid validation |
| --- | --- | --- | --- | --- | --- |
| seed_9302 | 0.42633 | 0.43596 | 64.2% | 0 | 0 |
| seed_9303 | 0.40452 | 0.29889 | 38.4% | 0 | 0 |
| seed_9304 | 0.3293 | 0.29624 | 45.2% | 0 | 0 |
| seed_9305 | 2.7391 | 0.61666 | 101% | 0 | 0 |
| seed_9306 | 0.28965 | 0.46629 | 73.7% | 0 | 0 |
| nearest_log_cost | 0 | 4.0531 | 8.56e+03% | 0 | 0 |
| linear_log_cost | 5.9781e-32 | 1.0476 | 209% | 0 | 0 |
| stencil_run4_base | undefined | undefined | undefined | — | — |
| pointwise_seed_median | undefined | undefined | undefined | — | — |

## Cached stable grid

| Model | Cost MAE | Core cost MAE | Core Spearman (valid pairs) | Top-50 overlap | Selected minimum true-cost gap | Invalid |
| --- | --- | --- | --- | --- | --- | --- |
| seed_9302 | 0.1788 | 0.00070304 | -0.15268 | 0% | 26.6% | 0 |
| seed_9303 | 0.15792 | 0.00033842 | -0.33314 | 0% | 30.6% | 0 |
| seed_9304 | 0.16307 | 0.00042332 | -0.36201 | 0% | 36.1% | 0 |
| seed_9305 | 0.21322 | 0.0016378 | 0.85853 | 66% | 0.146% | 0 |
| seed_9306 | 0.1652 | 0.00052972 | -0.52628 | 0% | 19.3% | 0 |
| nearest_log_cost | 0.41304 | 7.9393e-05 | 0.88726 | 64% | 3.56% | 0 |
| linear_log_cost | 0.14957 | 7.126e-05 | 0.98853 | 92% | 0.167% | 0 |
| stencil_run4_base | 0.20257 | 0.019194 | 0.32677 | 0% | 8.02% | 0 |
| pointwise_seed_median | 0.16252 | 0.00034509 | -0.23728 | 0% | 29.8% | 0 |

## Grid with training-coordinate matches removed

| Model | Points | Cost MAE | Core cost MAE | Invalid |
| --- | --- | --- | --- | --- |
| seed_9302 | 1946 | 0.1788 | 0.00070304 | 0 |
| seed_9303 | 1946 | 0.15792 | 0.00033842 | 0 |
| seed_9304 | 1946 | 0.16307 | 0.00042332 | 0 |
| seed_9305 | 1946 | 0.21322 | 0.0016378 | 0 |
| seed_9306 | 1946 | 0.1652 | 0.00052972 | 0 |
| nearest_log_cost | 1946 | 0.41304 | 7.9393e-05 | 0 |
| linear_log_cost | 1946 | 0.14957 | 7.126e-05 | 0 |
| stencil_run4_base | 1946 | 0.20257 | 0.019194 | 0 |
| pointwise_seed_median | 1946 | 0.16252 | 0.00034509 | 0 |

## Grid with training and validation coordinate matches removed

| Model | Points | Cost MAE | Core cost MAE | Invalid |
| --- | --- | --- | --- | --- |
| seed_9302 | 1946 | 0.1788 | 0.00070304 | 0 |
| seed_9303 | 1946 | 0.15792 | 0.00033842 | 0 |
| seed_9304 | 1946 | 0.16307 | 0.00042332 | 0 |
| seed_9305 | 1946 | 0.21322 | 0.0016378 | 0 |
| seed_9306 | 1946 | 0.1652 | 0.00052972 | 0 |
| nearest_log_cost | 1946 | 0.41304 | 7.9393e-05 | 0 |
| linear_log_cost | 1946 | 0.14957 | 7.126e-05 | 0 |
| stencil_run4_base | 1946 | 0.20257 | 0.019194 | 0 |
| pointwise_seed_median | 1946 | 0.16252 | 0.00034509 | 0 |

## All main seeds: median and range

| Domain | Metric | Median | Minimum | Maximum |
| --- | --- | --- | --- | --- |
| training | log_cost_mse | 0.40452 | 0.28965 | 2.7391 |
| training | mean_absolute_cost_error | 0.48329 | 0.40318 | 0.68363 |
| training | mean_absolute_relative_cost_error | 41.3% | 37.1% | 165% |
| validation | log_cost_mse | 0.43596 | 0.29624 | 0.61666 |
| validation | mean_absolute_cost_error | 0.0075654 | 0.0054083 | 0.012864 |
| validation | mean_absolute_relative_cost_error | 64.2% | 38.4% | 101% |
| grid_stable | log_cost_mse | 0.5053 | 0.44894 | 1.6802 |
| grid_stable | mean_absolute_cost_error | 0.1652 | 0.15792 | 0.21322 |
| grid_stable | mean_absolute_relative_cost_error | 48.3% | 40.6% | 113% |
| grid_core | log_cost_mse | 0.06251 | 0.024373 | 0.4881 |
| grid_core | mean_absolute_cost_error | 0.00052972 | 0.00033842 | 0.0016378 |
| grid_core | mean_absolute_relative_cost_error | 19.7% | 12.5% | 59.8% |
| grid_stable_excluding_training | log_cost_mse | 0.5053 | 0.44894 | 1.6802 |
| grid_stable_excluding_training | mean_absolute_cost_error | 0.1652 | 0.15792 | 0.21322 |
| grid_stable_excluding_training | mean_absolute_relative_cost_error | 48.3% | 40.6% | 113% |

## All main seeds: ranking median and range

| Domain | Metric | Median | Minimum | Maximum |
| --- | --- | --- | --- | --- |
| grid_ranking | top_k_overlap_fraction | 0% | 0% | 66% |
| grid_ranking | selected_minimum_true_cost_gap | 26.6% | 0.146% | 36.1% |
| grid_ranking | selected_minimum_cached_true_cost_rank | 779 | 9 | 888 |
| grid_ranking | invalid_prediction_count | 0 | 0 | 0 |
| core_ranking | top_k_overlap_fraction | 0% | 0% | 66% |
| core_ranking | selected_minimum_true_cost_gap | 21% | 0.146% | 21.5% |
| core_ranking | selected_minimum_cached_true_cost_rank | 678 | 9 | 693 |
| core_ranking | invalid_prediction_count | 0 | 0 | 0 |

## Main fit settings and checkpoint selection

| Seed | Epochs | Updates | Weight decay | Selected epoch | Selection |
| --- | --- | --- | --- | --- | --- |
| 9302 | 1000 | 13000 | 0.0001 | 963 | validation |
| 9303 | 1000 | 13000 | 0.0001 | 969 | validation |
| 9304 | 1000 | 13000 | 0.0001 | 956 | validation |
| 9305 | 1000 | 13000 | 0.0001 | 53 | validation |
| 9306 | 1000 | 13000 | 0.0001 | 942 | validation |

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
| Training loss only | 0.001395 | 2.7% | 0.43005 | 0 |

Capacity probe: 5000 epochs, weight decay 0.0, selected epoch 4964. Validation does not select this checkpoint.

## Cost maps

![Cost maps](outputs/direct_cost_run1/figures/cost_maps.png)

## Relative error maps

![Relative error maps](outputs/direct_cost_run1/figures/relative_error_maps.png)

## Training curves

![Training curves](outputs/direct_cost_run1/figures/training_curves.png)

## Saved-label parity

![Saved-label parity](outputs/direct_cost_run1/figures/saved_label_parity.png)

## Separate capacity probe

![Separate capacity probe](outputs/direct_cost_run1/figures/capacity_probe_curves.png)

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
    "experiment": "direct_cost_run1_from_stencil_run4_initial",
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
    "optimizer_updates_per_epoch": 13,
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
      "checkpoint_path": "/home/xuesi.ma/ligo-opt/MLP/direct_cost/models/run1/seed9302/best.pt",
      "best_epoch": 963,
      "best_score": 0.07274539250570296,
      "selection": "validation",
      "run_kind": "main",
      "settings": {
        "epochs": 1000,
        "updates_per_epoch": 13,
        "learning_rate": 0.001,
        "weight_decay": 0.0001,
        "hidden_sizes": [
          64,
          64
        ],
        "print_interval": 50
      },
      "completed_epochs": 1000,
      "completed_optimizer_steps": 13000
    },
    {
      "seed": 9303,
      "checkpoint_path": "/home/xuesi.ma/ligo-opt/MLP/direct_cost/models/run1/seed9303/best.pt",
      "best_epoch": 969,
      "best_score": 0.04987414073907822,
      "selection": "validation",
      "run_kind": "main",
      "settings": {
        "epochs": 1000,
        "updates_per_epoch": 13,
        "learning_rate": 0.001,
        "weight_decay": 0.0001,
        "hidden_sizes": [
          64,
          64
        ],
        "print_interval": 50
      },
      "completed_epochs": 1000,
      "completed_optimizer_steps": 13000
    },
    {
      "seed": 9304,
      "checkpoint_path": "/home/xuesi.ma/ligo-opt/MLP/direct_cost/models/run1/seed9304/best.pt",
      "best_epoch": 956,
      "best_score": 0.04943116328417759,
      "selection": "validation",
      "run_kind": "main",
      "settings": {
        "epochs": 1000,
        "updates_per_epoch": 13,
        "learning_rate": 0.001,
        "weight_decay": 0.0001,
        "hidden_sizes": [
          64,
          64
        ],
        "print_interval": 50
      },
      "completed_epochs": 1000,
      "completed_optimizer_steps": 13000
    },
    {
      "seed": 9305,
      "checkpoint_path": "/home/xuesi.ma/ligo-opt/MLP/direct_cost/models/run1/seed9305/best.pt",
      "best_epoch": 53,
      "best_score": 0.10289701832270337,
      "selection": "validation",
      "run_kind": "main",
      "settings": {
        "epochs": 1000,
        "updates_per_epoch": 13,
        "learning_rate": 0.001,
        "weight_decay": 0.0001,
        "hidden_sizes": [
          64,
          64
        ],
        "print_interval": 50
      },
      "completed_epochs": 1000,
      "completed_optimizer_steps": 13000
    },
    {
      "seed": 9306,
      "checkpoint_path": "/home/xuesi.ma/ligo-opt/MLP/direct_cost/models/run1/seed9306/best.pt",
      "best_epoch": 942,
      "best_score": 0.077806764378551,
      "selection": "validation",
      "run_kind": "main",
      "settings": {
        "epochs": 1000,
        "updates_per_epoch": 13,
        "learning_rate": 0.001,
        "weight_decay": 0.0001,
        "hidden_sizes": [
          64,
          64
        ],
        "print_interval": 50
      },
      "completed_epochs": 1000,
      "completed_optimizer_steps": 13000
    }
  ],
  "capacity_probe": {
    "selection": "Training loss only; extended budget and zero weight decay",
    "seed": 9302,
    "checkpoint_path": "/home/xuesi.ma/ligo-opt/MLP/direct_cost/models/run1/capacity_probe/best.pt",
    "best_epoch": 4964,
    "best_score": 0.00023277662390292064,
    "settings": {
      "epochs": 5000,
      "updates_per_epoch": 13,
      "learning_rate": 0.001,
      "weight_decay": 0.0,
      "hidden_sizes": [
        64,
        64
      ],
      "print_interval": 50
    },
    "completed_epochs": 5000,
    "completed_optimizer_steps": 65000,
    "training": {
      "selected_count": 80,
      "finite_positive_prediction_count": 80,
      "invalid_prediction_count": 0,
      "all_predictions_valid": true,
      "mean_absolute_cost_error": 0.013315336640076211,
      "median_absolute_cost_error": 0.00012116267874789856,
      "mean_absolute_relative_cost_error": 0.026973621976710473,
      "median_absolute_relative_cost_error": 0.02094025539530835,
      "log_cost_mae": 0.026937999733486612,
      "log_cost_mse": 0.0013950210213862046,
      "finite_subset_mean_absolute_cost_error": 0.013315336640076211,
      "finite_subset_mean_absolute_relative_cost_error": 0.026973621976710473,
      "finite_subset_spearman": 0.993131739334271,
      "spearman_pair_count": 80
    },
    "validation": {
      "selected_count": 15,
      "finite_positive_prediction_count": 15,
      "invalid_prediction_count": 0,
      "all_predictions_valid": true,
      "mean_absolute_cost_error": 0.011857668116251392,
      "median_absolute_cost_error": 0.00020452788065360335,
      "mean_absolute_relative_cost_error": 0.6869598835149148,
      "median_absolute_relative_cost_error": 0.06736004154788018,
      "log_cost_mae": 0.3503187878660207,
      "log_cost_mse": 0.43004793859354573,
      "finite_subset_mean_absolute_cost_error": 0.011857668116251392,
      "finite_subset_mean_absolute_relative_cost_error": 0.6869598835149148,
      "finite_subset_spearman": 0.932142857142857,
      "spearman_pair_count": 15
    }
  }
}
```
