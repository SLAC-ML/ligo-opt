# Stencil run6: two ROC inputs and two 32-neuron layers

Run6 completed all forty rounds and its post-training evaluation. The saved network is `2 -> 32 -> 32 -> 5`, float64, with 1,317 trainable parameters. The two-input run4 baseline has 4,677 parameters: a 71.84% reduction.

## Original online optimization

| Metric (lower cost is better) | Run4: 64 / 64 | Run6: 32 / 32 |
| --- | ---: | ---: |
| Best verified cost | 0.00256883584 | 0.00256481506 |
| Best round | 17 | 33 |
| Mean verified cost | 0.00258574336 | 0.00259713696 |
| Median verified cost | 0.0025838783 | 0.00258185444 |
| Final verified cost | 0.00258750117 | 0.00257126931 |
| Online response MAE [W] | 0.00389050163 | 0.00474057577 |

Run6's best cost is **0.157% lower** than run4's; its mean is **0.441% higher**. The existing run1 incumbent remains better at **0.002491833946**. Run6's best is **2.929% above** it.

Online errors are measured at each run’s own adaptively selected geometries. They are not same-location accuracy comparisons.

## Same-cohort accuracy

| Cohort / checkpoint | Nominal MAE [W] | Signed-response MAE [W] | Zero-response MAE [W] | Full-cost MAE |
| --- | ---: | ---: | ---: | ---: |
| initial_train_stable, run4 base | 14.4176186 | 1.52378741 | 1.70266434 | 0.375397221 |
| initial_train_stable, run4 final | 13.1098522 | 1.46757917 | 1.70266434 | 0.367024844 |
| initial_train_stable, run6 base | 17.2163094 | 1.536119 | 1.70266434 | 0.378562814 |
| initial_train_stable, run6 final | 16.5360382 | 1.50521142 | 1.70266434 | 0.373338892 |
| supplemental_training, run4 base | 34.9082957 | 8.07945237 | 9.20951225 | 1.60077029 |
| supplemental_training, run4 final | 34.5534653 | 7.96307219 | 9.20951225 | 1.58238074 |
| supplemental_training, run6 base | 34.1162701 | 8.09094756 | 9.20951225 | 1.60221699 |
| supplemental_training, run6 final | 30.8283798 | 7.89840519 | 9.20951225 | 1.57282888 |
| initial_validation_stable, run4 base | 7.16974802 | 0.185501369 | 0.0396969646 | 0.0382956474 |
| initial_validation_stable, run4 final | 5.52712766 | 0.192183878 | 0.0396969646 | 0.0388104538 |
| initial_validation_stable, run6 base | 10.5557465 | 0.163290964 | 0.0396969646 | 0.0337335169 |
| initial_validation_stable, run6 final | 9.51732005 | 0.161528148 | 0.0396969646 | 0.032345944 |
| examined_evaluation, run4 base | 5.86630977 | 0.272672272 | 0.0181525108 | 0.0589642553 |
| examined_evaluation, run4 final | 4.63561128 | 0.26641943 | 0.0181525108 | 0.0578449981 |
| examined_evaluation, run6 base | 8.8484766 | 0.233655405 | 0.0181525108 | 0.0502250053 |
| examined_evaluation, run6 final | 9.42478017 | 0.236475115 | 0.0181525108 | 0.0514699034 |

Final validation response MAE improves by **15.95%**, while nominal MAE worsens by **72.19%**. On the five examined evaluation designs, response MAE improves by **11.24%** and nominal MAE worsens by **103.31%**.

Validation repeatedly selected checkpoints. The five evaluation designs were examined in prior experiments; these are development comparisons, not an untouched final test. Four partner responses from a design are correlated.

## Cost ranking on the existing 50 x 50 grid

The common comparison uses 1946 all-five-stable points and 697 points with true cost below 0.003. Cached best: 0.002462142438.

| Checkpoint | Core cost MAE | Selected true rank / 1946 | Gap above cached best | Top-50 overlap | Core Spearman rho | Invalid predictions |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| stencil_run4_base | 0.0191935003 | 328 | 8.022% | 0% | 0.326767739 | 0 |
| stencil_run4_final | 0.0149502129 | 210 | 4.832% | 0% | 0.402374029 | 0 |
| stencil_run6_base | 0.0169206569 | 383 | 9.769% | 0% | 0.262289248 | 0 |
| stencil_run6_final | 0.0169014855 | 237 | 5.538% | 0% | 0.130377419 | 0 |

Final low-cost-region ranking worsens: Spearman correlation falls from **0.402 to 0.130**, and core cost MAE increases by **13.05%**. The narrower model is therefore not a clear improvement in objective ranking.

Grid predictions for run4 are reused only after checking their recorded source hashes. Run6 uses native production guards at every eligible point; selected-point adapter costs are independently checked. Ranking uses flat-index tie breaks; Spearman uses average ranks. The cache contains total costs, not five true powers per point, and lacks a complete historical optical-source fingerprint. Its discrete best is not a continuous global optimum.

## Integrity and fitting behavior

Saved controls match outside the declared width change: **True**. The same 80 initial training designs, 15 validation designs, frozen ROC normalization and response scale, loss, update budgets, feedback weight 100, and PSO schedule were verified.

- Run4: all 41 checkpoints pass integrity/selection checks: True; maximum score reconstruction residual 4.55e-15; planned optimizer updates 25940; final fitting designs 120.
- Run6: all 41 checkpoints pass integrity/selection checks: True; maximum score reconstruction residual 3.77e-15; planned optimizer updates 25940; final fitting designs 120.

Both base learning curves show lower training loss but worsening validation after the selected epoch. Run4 validation score rises from **0.439 at epoch 235** to **8.801 at epoch 1000**; run6 rises from **0.379 at epoch 405** to **0.820 at epoch 1000**. This supports stronger late-stage overfitting in the 64-neuron model. Validation checkpoint selection restores the earlier weights; those late-epoch weights were not used for search.

All saved ten-model evaluation metrics reconstruct; largest numeric residual 0. Base and final epochs and all saved histories are retained in the accompanying tables. Different label magnitudes and newest-design weighting make raw training-versus-validation loss gaps insufficient to diagnose overfitting by themselves.

The smaller width largely preserves online optimization cost under this seed and improves average response errors, while sacrificing nominal-power accuracy and local cost ranking. It does not establish that 64 neurons are inherently excessive. Both widths still struggle with the small responses that distinguish good designs. Later feedback data differ because the two adaptive searches choose different locations. Use repeated matched initializations and fresh evaluation designs before making a broad generalization claim.

![Optimization, fitting and accuracy](outputs/stencil_run6_width/width_comparison.png)

![Cached and predicted cost maps](outputs/stencil_run6_width/cost_maps.png)

[Detailed metrics and integrity checks](outputs/stencil_run6_width/summary.json)
[Per-cohort metrics](outputs/stencil_run6_width/cohort_metrics.csv)
[Per-update feedback metrics](outputs/stencil_run6_width/feedback_pre_post.csv)

This audit did not train a model, launch PSO, calculate new Finesse powers, or append production cost logs.
