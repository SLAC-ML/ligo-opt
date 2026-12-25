"""Build the run5 beam-input overview; execute only after saved audits exist."""
import argparse
import json
from pathlib import Path

from build_run4_notebook import make_cell
from build_run7_notebook import execute_notebook

HERE=Path(__file__).resolve().parent
TARGET=HERE/'results_overview_stencil_run5.ipynb'


def build_notebook():
    sections=[('markdown', '''# Stencil run5: nominal beam-size inputs

Compare run5 with runs1–4 on the same labels and cached grid. Run5 adds log
nominal ITM/ETM beam radii to the two ROCs. The NN predicts the same five powers;
loss, scale, stability gate, data and budgets remain controlled as specified in
`MLP/stencil/BEAM_SIZE_RUN5_PLAN.md`. Validation selected checkpoints; the five
reused evaluation designs are an examined development cohort. Online runs use
different adaptive designs. Lower average error and better search ranking are
separate outcomes. No new power solves, fitting or PSO run in this notebook.
'''),('code', '''from pathlib import Path
import json
import csv, html
from IPython.display import display, Image, HTML
def read_csv(path):
    with path.open(newline='') as stream: return list(csv.DictReader(stream))
def table(rows, columns=None):
    if not rows: return
    columns=columns or list(dict.fromkeys(k for row in rows for k in row))
    header=''.join('<th>'+html.escape(str(k))+'</th>' for k in columns)
    body=''.join('<tr>'+''.join('<td>'+html.escape(str(row.get(k,'')))+'</td>' for k in columns)+'</tr>' for row in rows)
    display(HTML('<table><tr>'+header+'</tr>'+body+'</table>'))
ROOT=next(p for p in [Path.cwd(),*Path.cwd().parents] if (p/'run.py').is_file())
AUDIT=ROOT/'analysis/surrogate_diagnostics/outputs/stencil_run5_checkpoints'
GRID=ROOT/'analysis/surrogate_diagnostics/outputs/stencil_run5_grid'
summary=json.loads((AUDIT/'summary.json').read_text())
grid=json.loads((GRID/'summary.json').read_text())
REPORT=ROOT/'analysis/surrogate_diagnostics/outputs/stencil_run5_report'
findings=json.loads((REPORT/'summary.json').read_text())
display(summary['controls'])
display(findings['comparison_controls'])
'''),('markdown','## Same-label accuracy and response baseline'),('code', '''metrics=read_csv(AUDIT/'cohort_metrics.csv')
columns=['model_label','cohort','nominal_power_mae_w','power_mae_w','delta_mae_w',
         'zero_response_delta_mae_w','delta_to_zero_response_ratio','full_cost_mae',
         'power_metric_design_count','native_trace_rejected_design_count']
table([r for r in metrics if r['cohort'] in ('initial_validation_stable','examined_evaluation')],columns)
table(read_csv(AUDIT/'common_finite_cohort_metrics.csv'))
table([r for r in metrics if r['cohort'] in ('initial_train_stable','supplemental_training')],columns)
for filename in ('shared_validation.png','examined_evaluation.png'):
    display(Image(filename=str(REPORT/filename)))
'''),('markdown','## Original online trajectory and verified incumbent'),('code', '''online_keys=['best_true_full_cost','best_true_full_cost_round','true_full_cost_mean',
    'median_true_full_cost','last_true_full_cost','nominal_power_mae','delta_mae',
    'zero_response_delta_mae_w','delta_mae_divided_by_zero_response_mae','full_cost_mae']
table([{'run_label':k,**{name:v[name] for name in online_keys}} for k,v in summary['online'].items()])
display(summary['retained_best'])
display(Image(filename=str(REPORT/'online_cost_power.png')))
display(Image(filename=str(REPORT/'geometry_and_per_design.png')))
ROUND_TO_INSPECT=39
round_rows=read_csv(AUDIT/'online_rounds.csv')
table([r for r in round_rows if r['run_label']=='stencil_run5' and int(r['round'])==ROUND_TO_INSPECT],
    ['round','itm_roc','etm_roc','checkpoint_round','nominal_power','predicted_nominal_power',
     'true_total_cost','predicted_total_cost','delta_mae','zero_response_delta_mae',
     'all_five_geometrically_stable','g_min_five','g_max_five'])
updates=read_csv(AUDIT/'feedback_pre_post.csv')
table([r for r in updates if int(r['round'])==ROUND_TO_INSPECT],
    ['round','stage','checkpoint_round','nominal_power_mae_w','delta_mae_w','full_cost_mae'])
display(Image(filename=str(REPORT/'feedback_pre_post.png')))
'''),('markdown','## Fixed cached grid: accuracy and local ranking\nThe cached grid has costs, not true five-power labels. It is a discrete diagnostic, not a continuous optimum.'),('code', '''display(grid['comparison_domain'])
ranking=[]
for label,model in grid['models'].items():
    ranking.append({'model_label':label,**model['local_ranking']})
table(ranking)
table(read_csv(GRID/'metrics.csv'))
table(read_csv(GRID/'minima.csv'))
for filename in ('overview.png','common_domain_costs.png','common_domain_relative_errors.png'):
    display(Image(filename=str(GRID/filename)))
'''),('markdown', '''## Interpretation and next step

Beam inputs substantially improve fitting on the original and supplemental training
cohorts. Final response MAE improves versus run4 on the shared validation and five
examined evaluation designs, while evaluation nominal MAE worsens. Run5's best
verified search cost is 13.1% higher than run4. Core cost-rank correlation falls
from 0.402 to 0.131; lower global error did not preserve the useful minimum.

Keep the Finesse-verified run1 incumbent. Run5 final predicts its cost at 0.008586
versus its verified 0.002492. Next inspect individual small responses and cost
ordering in the existing forty run1 feedback stencils before changing coverage
or loss weighting. No additional stencil labels are generated here.
The five reused evaluation designs are development data; one adaptive seed
schedule is not repeatability evidence. See [the full findings](STENCIL_RUN5_FINDINGS.html).
''')]
    return {'nbformat':4,'nbformat_minor':5,
        'metadata':{'kernelspec':{'display_name':'Python (ligoopt)','language':'python','name':'python3'},
                    'language_info':{'name':'python'},
                    'stencil_run5_refresh':{'target_variant':'stencil','target_run':5,
                        'reference_runs':[1,2,3,4],'reads_saved_artifacts_only':True,
                        'command':'/home/xuesi.ma/.conda/envs/ligoopt/bin/python analysis/surrogate_diagnostics/build_stencil_run5_notebook.py --execute'}},
        'cells':[make_cell(kind,text,f'stencil-run5-{n}') for n,(kind,text) in enumerate(sections)]}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute',action='store_true')
    args=parser.parse_args()
    notebook=build_notebook()
    if args.execute:execute_notebook(notebook,TARGET)
    TARGET.write_text(json.dumps(notebook,indent=1)+'\n')
    print(TARGET)


if __name__=='__main__':main()
