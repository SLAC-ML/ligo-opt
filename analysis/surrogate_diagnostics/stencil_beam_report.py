"""Interpret completed stencil run5 audits and render reproducible findings."""
import copy
import json
from pathlib import Path
from statistics import mean

import numpy as np
import torch

from .build_stencil_run1_report import read_csv, read_json, number, table
from .dataset import write_json
from .render_findings import render
from MLP.stencil.features import sha256

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
AUDIT = HERE/'outputs/stencil_run5_checkpoints'
GRID = HERE/'outputs/stencil_run5_grid'
REPORT = HERE/'outputs/stencil_run5_report'
LABELS = [f'stencil_run{n}_{stage}' for n in range(1,6) for stage in ('base','final')]


def short(label):
    return label.replace('stencil_run','Run').replace('_',' ')


def change(new, old):
    return 100*(float(new)/float(old)-1)


def comparison_controls(summary):
    settings = [copy.deepcopy(read_json(ROOT/f'MLP/stencil/data/run{n}/metadata.json')['settings']) for n in (4,5)]
    for s in settings:
        s['experiment'].pop('run_number');s['experiment'].pop('notes')
        s.pop('stencil');s.pop('mlp')
        for stage in ('base','finetune'):
            s['training'][stage].pop('supplemental_training_data')
    checks={'recorded_non_feature_controls_match_run4':settings[0]==settings[1]}
    for name in ('base_500.h5','initial_samples.csv','initial_extra_train_85.h5',
                 'initial_extra_train_85_samples.csv','evaluation_25.h5','evaluation_25_samples.csv'):
        checks[f'byte_identical_{name}'] = sha256(ROOT/'MLP/stencil/data/run4'/name)==sha256(ROOT/'MLP/stencil/data/run5'/name)
    a,b=[torch.load(ROOT/f'MLP/stencil/models/run{n}/base_500_stencil.pt',map_location='cpu',weights_only=True) for n in (4,5)]
    old,new=copy.deepcopy(a['model_config']),copy.deepcopy(b['model_config'])
    new.pop('feature_mode');new['input_size']=2
    checks['architecture_matches_except_declared_input_width_and_mode']=old==new
    checks['roc_normalization_matches_run4_exactly']=all(torch.equal(a['state_dict'][k],b['state_dict'][k][:2]) for k in ('input_mean','input_scale'))
    saved=read_json(ROOT/'MLP/stencil/data/run5/evaluation/summary.json')
    reconstructed={r['model_label']:r for r in summary['cohort_metrics'] if r['cohort']=='examined_evaluation'}
    residual=max(abs(float(r[k])-float(reconstructed[r['model_label']][k])) for r in saved['metrics']
                 for k in ('nominal_power_mae_w','power_mae_w','delta_mae_w','full_cost_mae'))
    checks['saved_ten_model_evaluation_reconstructs']=residual<1e-12 and len(saved['metrics'])==10
    checks['evaluation_overlap_checks_pass']=all(r['no_exact_nominal_overlap_with_fitting_or_selection_data'] for r in saved['exposure_checks'].values())
    checks['all_41_checkpoint_controls_pass']=summary['controls']['all_checks_pass']
    if not all(checks.values()):
        raise ValueError(f'Comparison control failure: {checks}')
    return {'all_checks_pass':True,'checks':checks,'evaluation_max_metric_absolute_residual':residual,
            'input_mean':b['state_dict']['input_mean'].tolist(),'input_scale':b['state_dict']['input_scale'].tolist()}


def plots(summary, metrics, groups, rounds, evolution):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    REPORT.mkdir(parents=True,exist_ok=True)
    for cohort,title,filename in [('initial_validation_stable','Same fifteen selection-validation designs','shared_validation'),
                                   ('examined_evaluation','Same five examined evaluation designs','examined_evaluation')]:
        fig,axes=plt.subplots(1,3,figsize=(16,4.8),constrained_layout=True)
        rows=[next(r for r in metrics if r['model_label']==label and r['cohort']==cohort) for label in LABELS]
        for ax,key,ylabel in zip(axes,('nominal_power_mae_w','delta_mae_w','full_cost_mae'),
                                  ('Nominal MAE [W]','Signed-response MAE [W]','Full-cost MAE')):
            ax.bar(range(10),[r[key] for r in rows],color=[f'C{n}' for n in range(5) for _ in range(2)])
            if key=='delta_mae_w':
                ax.axhline(rows[0]['zero_response_delta_mae_w'],color='black',ls='--',label='Zero response')
                ax.legend(fontsize=8)
            ax.set_xticks(range(10),[short(l) for l in LABELS],rotation=55,ha='right')
            ax.set(ylabel=ylabel,title=title);ax.grid(axis='y',alpha=.2)
        fig.savefig(REPORT/f'{filename}.png',dpi=160);plt.close(fig)
    fig,axes=plt.subplots(2,2,figsize=(13,9),constrained_layout=True)
    for n in range(1,6):
        rows=[r for r in rounds if r['run_label']==f'stencil_run{n}'];x=[int(r['round']) for r in rows]
        for ax,key in zip(axes.flat,('true_total_cost','cumulative_best_true_full_cost','nominal_power_error','delta_mae')):
            ax.plot(x,[float(r[key]) for r in rows],label=f'Run{n}',color=f'C{n-1}')
        axes[1,1].plot(x,[float(r['zero_response_delta_mae']) for r in rows],ls='--',color=f'C{n-1}',alpha=.5)
    for ax,title in zip(axes.flat,('Verified full cost','Retained best within each run','Original nominal power error [W]','Original response MAE [W]; dashed = zero baseline')):
        ax.set(xlabel='Feedback round',title=title);ax.grid(alpha=.2);ax.legend(fontsize=8)
    axes[1,1].set_yscale('log');fig.savefig(REPORT/'online_cost_power.png',dpi=160);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(13,5),constrained_layout=True)
    for n in range(1,6):
        rows=[r for r in rounds if r['run_label']==f'stencil_run{n}']
        axes[0].plot([float(r['itm_roc']) for r in rows],[float(r['etm_roc']) for r in rows],'.-',label=f'Run{n}',alpha=.8)
    axes[0].set(xlabel='ITM ROC [m]',ylabel='ETM ROC [m]',title='Original adaptive search paths')
    for n in range(1,6):
        rows=[r for r in groups if r['cohort']=='examined_evaluation' and r['model_label']==f'stencil_run{n}_final']
        rows=sorted(rows,key=lambda r:int(r['group_index']))
        axes[1].plot(range(5),[float(r['delta_mae']) for r in rows],'o-',label=f'Run{n} final')
    axes[1].plot(range(5),[float(r['zero_delta_mae']) for r in rows],'k--',label='Zero response')
    axes[1].set(xlabel='Evaluation design index',ylabel='Signed-response MAE [W]',title='Five examined designs, final models',xticks=range(5))
    for ax in axes:ax.grid(alpha=.2);ax.legend(fontsize=8)
    fig.savefig(REPORT/'geometry_and_per_design.png',dpi=160);plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(15,4.5),constrained_layout=True)
    for stage in ('pre','post','final'):
        rows=[r for r in evolution if r['stage']==stage]
        for ax,key,title in zip(axes,('nominal_power_mae_w','delta_mae_w','full_cost_mae'),('Nominal MAE [W]','Response MAE [W]','Full-cost absolute error')):
            ax.plot([int(r['round']) for r in rows],[float(r[key]) for r in rows],label=stage)
            ax.set(xlabel='Run5 feedback design round',ylabel=title);ax.grid(alpha=.2);ax.legend()
    fig.savefig(REPORT/'feedback_pre_post.png',dpi=160);plt.close(fig)


def main():
    summary,grid=read_json(AUDIT/'summary.json'),read_json(GRID/'summary.json')
    metrics=summary['cohort_metrics'];groups=read_csv(AUDIT/'cohort_groups.csv')
    rounds=read_csv(AUDIT/'online_rounds.csv');evolution=read_csv(AUDIT/'feedback_pre_post.csv')
    controls=comparison_controls(summary)
    plots(summary,metrics,groups,rounds,evolution)
    def cohort(name):
        return {r['model_label']:r for r in metrics if r['cohort']==name}
    val,test=cohort('initial_validation_stable'),cohort('examined_evaluation')
    online=summary['online'];current,previous=online['stencil_run5'],online['stencil_run4']
    v5,v4=val['stencil_run5_final'],val['stencil_run4_final']
    t5,t4=test['stencil_run5_final'],test['stencil_run4_final']
    g5,g4=[grid['models'][f'stencil_run{n}_final'] for n in (5,4)]
    best=current['best_round_record']
    def cohort_table(rows):
        return table(['Checkpoint','Nominal MAE [W]','All-power MAE [W]','Signed-response MAE [W]','Response / zero baseline','Full-cost MAE'],
          [[short(label),*[number(rows[label][k]) for k in ('nominal_power_mae_w','power_mae_w','delta_mae_w','delta_to_zero_response_ratio','full_cost_mae')]] for label in LABELS])
    online_table=table(['Metric',*[f'Run{n}' for n in range(1,6)]],
        [[title,*[number(online[f'stencil_run{n}'][key]) for n in range(1,6)]] for title,key in (
        ('Best verified cost','best_true_full_cost'),('Best round','best_true_full_cost_round'),
        ('Mean verified cost','true_full_cost_mean'),('Median verified cost','median_true_full_cost'),
        ('Final verified cost','last_true_full_cost'),('Online nominal MAE [W]','nominal_power_mae'),
        ('Online response MAE [W]','delta_mae'),('Zero-response MAE on own designs [W]','zero_response_delta_mae_w'),
        ('Response / zero baseline','delta_mae_divided_by_zero_response_mae'),('Online full-cost MAE','full_cost_mae'))])
    training_table=table(['Cohort','Checkpoint','Nominal MAE [W]','Response MAE [W]','Response / zero baseline','Full-cost MAE'],
        [[name,short(label),*[number(cohort(name)[label][k]) for k in ('nominal_power_mae_w','delta_mae_w','delta_to_zero_response_ratio','full_cost_mae')]]
         for name in ('initial_train_stable','supplemental_training') for label in ('stencil_run4_base','stencil_run4_final','stencil_run5_base','stencil_run5_final')])
    ranking_table=table(['Checkpoint','All-stable cost MAE','Core cost MAE','NN minimum true rank','Gap above cached best','Top-50 overlap','Core Spearman rho','Invalid / 1946'],
        [[short(label),number(m['common_all_five_stable_finite_cost']['mean_absolute_cost_error']),
          number(m['common_core_true_cost_below_0_003']['mean_absolute_cost_error']),r['selected_true_cost_rank'],
          f"{100*r['gap_above_cached_best']:.3f}%",f"{100*r['top_n_overlap']:.0f}%",number(r['core_spearman_rho']),r['invalid_prediction_count']]
         for label,m in grid['models'].items() for r in [m['local_ranking']]])
    matched_table=table(['Prediction stage on the same forty run5 designs','Nominal MAE [W]','Response MAE [W]','Full-cost MAE'],
        [[stage,*[number(mean(float(r[k]) for r in evolution if r['stage']==stage)) for k in ('nominal_power_mae_w','delta_mae_w','full_cost_mae')]] for stage in ('pre','post','final')])
    audit_rows=read_csv(AUDIT/'checkpoint_audit.csv')
    eval_groups={n:{int(r['group_index']):r for r in groups if r['cohort']=='examined_evaluation' and r['model_label']==f'stencil_run{n}_final'} for n in (4,5)}
    improved=sum(float(r['delta_mae'])<float(eval_groups[4][i]['delta_mae']) for i,r in eval_groups[5].items())
    evidence={'comparison_controls':controls,'run5_checkpoint_count':len(audit_rows),
        'run5_vs_run4_percent_changes':{'online_best_cost':change(current['best_true_full_cost'],previous['best_true_full_cost']),
          'online_mean_cost':change(current['true_full_cost_mean'],previous['true_full_cost_mean']),
          'validation':{k:change(v5[k],v4[k]) for k in ('nominal_power_mae_w','delta_mae_w','full_cost_mae')},
          'evaluation':{k:change(t5[k],t4[k]) for k in ('nominal_power_mae_w','delta_mae_w','full_cost_mae')}},
        'evaluation_designs_with_lower_response_error_than_run4':improved,
        'retained_best':summary['retained_best']}
    write_json(REPORT/'summary.json',evidence)
    text=f'''# Stencil run5: beam inputs improve response fitting, but worsen optimization

## Main result

**Nominal beam-size inputs helped fit the response map, but did not produce a better optimizer.**
Against run4, run5 final reduces signed-response MAE by **{-change(v5['delta_mae_w'],v4['delta_mae_w']):.1f}%** on the same fifteen
validation designs and **{-change(t5['delta_mae_w'],t4['delta_mae_w']):.1f}%** on the same five examined evaluation designs.
However, its best Finesse-verified cost is **{current['best_true_full_cost']:.12f}** in round **{current['best_true_full_cost_round']}**:
**{change(current['best_true_full_cost'],previous['best_true_full_cost']):.1f}% higher than run4**, and
**{change(current['best_true_full_cost'],online['stencil_run1']['best_true_full_cost']):.1f}% higher than run1**.
Mean verified cost is **{change(current['true_full_cost_mean'],previous['true_full_cost_mean']):.1f}% higher than run4**.
Run1 round1 remains the best verified design among the saved online runs.

The cached-grid result shows the same distinction. Run5 final has lower average cost error, yet its
selected grid point has true rank **717/1946**, **22.714% above the cached best**. Run4 final selects
rank **210/1946**, **4.832% above the cached best**. Better average error did not yield better local ranking.

All forty feedback rounds and ten-model post-training evaluation completed. This analysis reads saved
powers/checkpoints and performs NN inference and beam tracing only; no training, PSO or new Finesse
power solves were run. Open [the executed overview](results_overview_stencil_run5.ipynb).

## What changed, and what stayed controlled

The float64 NN input is now `[ITM_Rc, ETM_Rc, ln(w_ITM/1m), ln(w_ETM/1m)]`, with a
`4 → 64 → 64 → 5` network and the same nominal/odd/even output heads. The two beam radii and nominal
input q come from one unforced nominal beam trace. The four perturbations still keep that nominal q fixed.
The NN directly predicts nominal power and signed responses; no analytic power model or residual target is used.
Beam radii are determined by geometry here: they change the representation, not the available physical information.

The original 500 labels, 85 supplemental training labels, 25 evaluation labels and their sample CSVs are
**byte-identical to run4**. Training begins with **80 designs**, selection uses the same **15 validation
designs**, and post-training comparison uses the same **five already examined evaluation designs**.
Initial labels are reused, while all forty feedback stencils are run5's own newly chosen designs.
Final fitting includes 120 designs. Evaluation labels never enter fitting, replay, normalization or selection.

Run4/run5 recorded settings match outside the declared input representation and run/path identifiers:
all-five g gate, lambda **10**, reference scale **8.92519708813148 W**, multiplier **0.1**, effective scale
**0.892519708813148 W**, feedback weight **100**, split seed **9302**, 1000/20 epochs,
**25,940 planned optimizer updates**, PSO seed **1729** and round seeds **1730–1769**.
The first two normalization entries exactly match run2/run4; log-radius statistics use only the eighty
training designs. Every normalization entry and response scale stays frozen through feedback.
Weights start fresh; changing input width also changes initialization tensor shapes, so one schedule
does not isolate a universal causal effect of beam features.

All **41 run5 checkpoints** pass source, population, replay, scale, cache, normalization and update-budget
checks. Selection scores reconstructed from saved weights agree within
**{summary['controls']['max_selection_score_absolute_residual']:.3g}**. The saved ten-model evaluation reconstructs
with maximum metric residual **{controls['evaluation_max_metric_absolute_residual']:.3g}**.
All 200 feedback graphs match their recorded powers/steps and have valid fixed q and all-five stability.
Saved controls and preflight support the intended experiment; they are not a complete execution replay.

## Original online search results

{online_table}

Online MAEs use different adaptively chosen geometries in each run; these are not same-location accuracy
comparisons. Run5's forty nominal powers remain near 282.09 W, so failure to improve the objective is
primarily about the perturbation-sensitive region being selected, rather than finding low nominal gain.
Run5's own true response baseline is **0.008496 W**, versus run4's **0.003350 W**: it searches a less
robust neighborhood. Its online response MAE is **1.034×** the zero-response baseline.

![Original online results](outputs/stencil_run5_report/online_cost_power.png)

| Quantity | Run5 best verified design |
| --- | --- |
| Round / producing checkpoint | {best['round']} / {best['checkpoint_round']} |
| ITM ROC [m] | {best['itm_roc']:.9f} |
| ETM ROC [m] | {best['etm_roc']:.9f} |
| Finesse nominal power [W] | {best['nominal_power']:.12f} |
| Original NN nominal power [W] | {best['predicted_nominal_power']:.12f} |
| Verified full cost | {best['true_total_cost']:.12f} |
| Original NN full cost | {best['predicted_total_cost']:.12f} |
| All-five G range | {best['g_min_five']:.9f}–{best['g_max_five']:.9f} |

Retain **run1 round1**, ITM **−2572.854884122 m**, ETM **2647.875023767 m**, verified full cost
**0.002491833946**. A newer model's predicted ranking does not replace this Finesse verification.
Run5 final predicts this same design at **0.008586099**, over three times its true cost; its signed-response
MAE there is **0.030929 W**, versus a zero-response baseline of **0.003100 W**. It therefore makes an
already verified good design look worse than the region it searches. This is direct same-location
evidence of a local response error that average metrics conceal.

## Same fifteen validation designs

{cohort_table(val)}

Run5 final response error falls from run4's **0.192184 W** to **0.104911 W**, and full-cost error
falls by **{-change(v5['full_cost_mae'],v4['full_cost_mae']):.1f}%**. Its response error is close to run2 final's
**0.105760 W**; this is a small difference, not evidence of a general advantage over run2.
The zero-response baseline remains better at **0.039697 W**; run5 final is **2.643×** that baseline.
Nominal error is slightly worse than run4 final. Run5 base's nominal MAE is **2.506 W**, rising to
**5.628 W** after feedback even though response MAE changes only from **0.108592 to 0.104911 W**.
These labels repeatedly selected checkpoints and are not an untouched final test.

![Shared validation](outputs/stencil_run5_report/shared_validation.png)

## Same five examined evaluation designs

{cohort_table(test)}

Run5 final response error improves on run4 for **{improved}/5** individual designs, and mean full-cost error
falls by **{-change(t5['full_cost_mae'],t4['full_cost_mae']):.1f}%**. Nominal-power MAE instead rises by
**{change(t5['nominal_power_mae_w'],t4['nominal_power_mae_w']):.1f}%**, to **8.872 W**.
The response baseline is **0.018153 W**: run5 final is still **8.254×** worse than predicting zero response.
Run2 final remains better here on nominal power, signed response and full cost.

Within run5, feedback worsens evaluation response MAE from **0.119005 to 0.149827 W** and cost MAE
from **0.026037 to 0.032389**. Thus the new representation helps relative to run4 but fine-tuning does
not improve these reused labels. All requested validation/evaluation predictions are finite with valid
native traces; these differences are not caused by silently dropping difficult designs.

These five designs were examined after run4 and reused to develop run5. They are a small development
comparison, not a fresh independent final test. Twenty partner responses are not twenty independent designs.

![Examined evaluation](outputs/stencil_run5_report/examined_evaluation.png)
![Paths and individual evaluation errors](outputs/stencil_run5_report/geometry_and_per_design.png)

## Did beam features help where the model was fitted?

{training_table}

Yes. On the original 63 stable training designs, final response MAE falls from **1.46758 to 0.34040 W**;
on the same seventeen supplemental designs it falls from **7.96307 to 2.40485 W**. Both beat their own
zero-response baselines. Beam features substantially help fitting the larger response regimes in these
exposed cohorts. These are training errors, so they do not establish held-out accuracy or useful search ranking.

## What happens during the forty fine-tuning updates?

{matched_table}

`pre` reconstructs each original prediction using the checkpoint that selected the design; `post` uses
the immediately updated checkpoint; `final` replays all forty locations with round40. Post/final have
fitting exposure. Immediate response error improves modestly, but final replay is worse than the original
pre-update mean. Newest-design weight 100 therefore does not guarantee durable response fitting across
all past designs or better generalization. The original online errors above are never replaced by replay.

![Matched per-update errors](outputs/stencil_run5_report/feedback_pre_post.png)

The base model selected epoch **{audit_rows[0]['best_epoch']}**; round40 selected epoch **{audit_rows[-1]['best_epoch']}**.
At those checkpoints the weighted response term contributes about **78.4%** and **77.0%** of validation
selection score. A scalar score can improve while nominal MAE or local ranking worsens, because these
quantities weight errors differently. This observation alone does not prove a particular gradient conflict.

## Cached 50×50 grid: lower error, worse local ranking

The fixed comparison contains **1,946** all-five-stable points, excluding **554** other points. The useful
core is the same **697 points with true cost below 0.003**. All model predictions use native beam-trace
guards. There are **1,939 jointly finite points** across all ten models; the core is finite for all ten.

{ranking_table}

Run5 final lowers all-stable cost MAE by **{-change(g5['common_all_five_stable_finite_cost']['mean_absolute_cost_error'],g4['common_all_five_stable_finite_cost']['mean_absolute_cost_error']):.1f}%**
and core MAE by **{-change(g5['common_core_true_cost_below_0_003']['mean_absolute_cost_error'],g4['common_core_true_cost_below_0_003']['mean_absolute_cost_error']):.1f}%** against run4.
The same conclusion holds on the common finite intersection. However, core Spearman correlation drops
from **0.4024 to 0.1315**, and both run4/run5 have **zero overlap with the true top fifty points**.
Run1 base still has the best selected-point gap (**0.901%**) and top-fifty overlap (**58%**) despite much
larger absolute cost error. A biased surface can preserve its minimum; a surface with lower average
error can distort the small differences that determine the best geometry. This is not a paradox or a
rule that better models search worse: these metrics measure different properties.

Run5 base selects (−2095.224490, 3479.693878) m: cached true cost **0.003294287**, rank **874**,
gap **33.798%**. Run5 final selects (−2811.551020, 3428.673469) m: cached true cost **0.003021405**,
rank **717**, gap **22.714%**. The cached best is (−2756.448980, 2714.387755) m with cost
**0.002462142438**. Gap means `true_cost(selected) / true_cached_best - 1`.
That cached grid cost is lower than run1's online best; the grid-best and online-best labels refer to
different candidate sets. The grid entry is an existing Finesse cost, not an NN prediction or a new
verification performed by this analysis.
Argmin/top-fifty ties use flat grid index; Spearman uses average tie ranks in the fixed core.

Each run5 checkpoint has one invalid predicted objective on stable geometry, caused by two negative
reconstructed partner powers at one point, with **zero native trace rejections**. That point is outside
the core. Run1 final has six invalid objectives. Invalid costs rank last and are explicitly counted;
they are not fabricated zero powers or silently accepted finite costs.

![Run5 maps](outputs/stencil_run5_grid/overview.png)
![All ten cost maps](outputs/stencil_run5_grid/common_domain_costs.png)
![All ten relative-error maps](outputs/stencil_run5_grid/common_domain_relative_errors.png)

The reused grid contains true objective costs, not five true powers per point. Grid power/response MAEs
cannot be recovered from it. This is a discrete diagnostic, not a continuous global optimum; the cache
has objective/grid metadata but no complete historical optical-source fingerprint.

## Recommended next step

Keep run1's verified incumbent and retain run4/run5 as separate experimental branches. Beam inputs are
promising for fitting larger responses, but this single run does not justify replacing the optimizer model.
I would next inspect **individual small responses and true cost ordering near the retained design**,
starting with the forty already saved run1 feedback stencils. Run5 final has response MAE **0.025880 W**
on those exact locations, versus their **0.003120 W** zero-response baseline; those labels already
demonstrate a local accuracy problem. Use the existing grid costs to map where ordering fails. If these
saved stencils lack adequate local coverage, a small separately assigned Finesse stencil set can extend
that diagnostic before another full run. No extra labels were generated in this analysis.

Use that evidence to test targeted coverage or relative weighting of small-response designs before
another full adaptive run. Avoid changing feature set, global scale, training coverage and weighting
together. A further global scale reduction is not automatically the right fix: current selection is
already response-dominated, and run5 lost nominal accuracy. Select changes on development data, then
check fresh evaluation designs and additional matched seeds before making a broad accuracy claim.
No new run settings were changed as part of this analysis.

## Reproducible evidence

- [Checkpoint controls and all same-cohort results](outputs/stencil_run5_checkpoints/summary.json)
- [Run5 versus run4 intervention and data checks](outputs/stencil_run5_report/summary.json)
- [All 41 checkpoint checks](outputs/stencil_run5_checkpoints/checkpoint_audit.csv)
- [Cohort metrics](outputs/stencil_run5_checkpoints/cohort_metrics.csv)
- [Per-design errors](outputs/stencil_run5_checkpoints/cohort_groups.csv)
- [Matched pre/post/final errors](outputs/stencil_run5_checkpoints/feedback_pre_post.csv)
- [Grid metrics and ranking definitions](outputs/stencil_run5_grid/summary.json)
- [Selected grid points](outputs/stencil_run5_grid/minima.csv)
- [Executed overview notebook](results_overview_stencil_run5.ipynb)
'''
    target=HERE/'STENCIL_RUN5_FINDINGS.md';target.write_text(text)
    render(target,target.with_suffix('.html'))
    print(target)


if __name__=='__main__':main()
