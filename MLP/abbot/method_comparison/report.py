"""Build the offline 25% benchmark report from completed measurement logs."""

import base64
import io
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.patheffects as effects
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
import numpy as np

ROOT = Path(__file__).resolve().parent
RUNS = ROOT.parent / "runs"
MAP = ROOT.parents[2] / "finesse_model_test/results/perturbation_brownian_rtl_tem0_r170mm_50x50_ab6ac3ae52d3.npz"
NAMES = {"direct": "Nelder–Mead", "greedy": "MeanBAX · greedy",
         "ensemble": "MeanBAX · ensemble", "info": "InfoBAX"}
COLORS = ["#2856a5", "#b04914", "#00796c", "#8c4388"]
THRESHOLDS = [1, .5, .1]


def read(folder):
    return np.genfromtxt(folder / "measurements.csv", delimiter=",", names=True,
                         dtype=None, encoding="utf8")


def reference_map():
    with np.load(MAP) as grid:
        meta = json.loads(str(grid["metadata_json"]))
        cost = (.25 * grid["perturbation_cost_grid"] / meta["perturbation_reference_cost"]
                + .75 * grid["beam_cost_grid"] / meta["beam_reference_cost"])
        return (grid["ITM_ROC_List"], grid["ETM_ROC_List"],
                np.where(grid["valid_grid"], cost, np.nan))


def validate(data, greedy):
    assert np.array_equal(data["round"], np.arange(1, 71))
    for key in greedy.dtype.names[:15]:
        np.testing.assert_array_equal(data[key][:5], greedy[key][:5])
    power = data["p_nominal_w"]
    sensitivity = np.zeros(70)
    for mirror in ("itm", "etm"):
        step = .0033 * abs(data[mirror + "_roc_m"])
        for sign in ("plus", "minus"):
            suffix = f"{mirror}_{sign}_w"
            delta = power - data["p_" + suffix]
            np.testing.assert_allclose(delta, data["delta_p_" + suffix])
            sensitivity += abs(delta) / step
    np.testing.assert_allclose(sensitivity, data["perturbation_cost"])
    wi, we = data["w_itm_m"], data["w_etm_m"]
    brownian = np.hypot(1 / wi, 1 / we) / 26
    clipping = np.exp(-2 * (.17 / wi)**2)
    clipping += (1 - clipping) * np.exp(-2 * (.17 / we)**2)
    rtl = clipping * (2 - clipping) * 1e6
    beam = brownian + rtl
    computed = .25 * sensitivity / sensitivity[0] + .75 * beam / beam[0]
    np.testing.assert_allclose(data["cost"], computed, rtol=1e-10)
    np.testing.assert_allclose(data["best_so_far"], np.minimum.accumulate(computed))
    assert np.isfinite(computed).all() and (data["trace_seconds"][5:] > 0).all()
    assert len(set(zip(data["itm_roc_m"], data["etm_roc_m"]))) == 70


def table(headers, rows):
    head = "".join(f"<th>{name}</th>" for name in headers)
    body = "".join("<tr>" + "".join(f"<td>{v}</td>" for v in row) + "</tr>" for row in rows)
    return f'<div class="scroll"><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>'


def embed(fig, alt):
    stream = io.BytesIO()
    fig.savefig(stream, dpi=165, bbox_inches="tight", pad_inches=.12)
    plt.close(fig)
    encoded = base64.b64encode(stream.getvalue()).decode()
    return f'<img alt="{alt}" src="data:image/png;base64,{encoded}">'


def convergence(runs, ref):
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4))
    for (name, data), color in zip(runs.items(), COLORS):
        elapsed = np.cumsum(data["trace_seconds"] + data["fit_seconds"] + data["acquisition_seconds"])
        gap = 100 * (data["best_so_far"] / ref - 1)
        for ax, x in zip(axes, (data["round"], elapsed)):
            ax.step(x, gap, where="post", lw=1.9, color=color, label=NAMES[name])
            ax.scatter(x[-1], gap[-1], color=color, s=25, zorder=4)
    for ax in axes:
        ax.set_yscale("symlog", linthresh=.2)
        ax.grid(color="#e3e9ed")
        ax.axhline(0, color="#23364b", ls="--", lw=1)
        ax.set_yticks([-.1, 0, .1, .5, 1, 5, 10, 50], ["−0.1","0","0.1","0.5","1","5","10","50"])
        ax.set_ylim(-.16, 90)
        ax.set_ylabel("Best cost above grid minimum (%)")
    axes[0].axvspan(1, 5, color="#eef1f8", zorder=-2)
    axes[0].set(title="Design budget", xlabel="Total designs", xlim=(1,70))
    axes[1].set_xscale("log")
    axes[1].set_xlim(left=1)
    axes[1].set(title="Logged time", xlabel="Seconds after initialization · log scale")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=4, frameon=False)
    fig.tight_layout(rect=(0,.1,1,1))
    return embed(fig, "Best measured cost gap versus design count and logged time for all four methods.")


def paths(runs, x, y, z, zoom):
    i, j = np.unravel_index(np.nanargmin(z), z.shape)
    ref = z[i, j]
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.1), layout="constrained")
    for (name, data), ax in zip(runs.items(), axes.flat):
        ax.set_facecolor("#edf1f5")
        if zoom:
            image = ax.pcolormesh(x, y, 100*(z.T/ref-1), cmap="viridis_r",
                                  shading="nearest", vmin=0, vmax=5)
            ax.set(xlim=(x[i]-390, x[i]+390), ylim=(y[j]-390, y[j]+390))
        else:
            image = ax.pcolormesh(x, y, z.T, norm=LogNorm(ref, 100), cmap="viridis_r", shading="nearest")
            ax.set(xlim=(x.min(),x.max()), ylim=(y.min(),y.max()))
        it, et = data["itm_roc_m"], data["etm_roc_m"]
        ax.plot(it[5:], et[5:], color="white", lw=1 if zoom else .65,
                path_effects=[effects.Stroke(linewidth=2 if zoom else 1.3, foreground="#221a32"),
                              effects.Normal()])
        for mask, marker, color in [(data["round"] <= 5, "o", "white"),
                                    ((data["round"] > 5) & (data["source"] != "random"), "^", "#ff9955"),
                                    (data["source"] == "random", "s", "#75effe")]:
            ax.scatter(it[mask], et[mask], marker=marker, c=color, s=23,
                       edgecolor="#1d2938", linewidth=.6, zorder=3)
        best = data["cost"].argmin()
        ax.scatter(x[i], y[j], marker="*", color="#172637", s=210, edgecolor="white", zorder=4)
        ax.scatter(it[best], et[best], marker="D", s=140, facecolors="none",
                   edgecolor="#ec174f", linewidth=2, zorder=5)
        ax.set(title=NAMES[name], xlabel="ITM ROC (m)", ylabel="ETM ROC (m)")
    fig.colorbar(image, ax=axes, shrink=.72, extend="max",
                 label="Gap above grid minimum (%)" if zoom else "Cost · log scale")
    return embed(fig, "Measured trajectories over the notebook grid" + (" near the minimum." if zoom else "."))


def first_hit(gap, threshold):
    hits = np.flatnonzero(gap <= threshold)
    return int(hits[0]+1) if len(hits) else "—"


def main():
    greedy = read(RUNS / "initial_sweep/n05_w025")
    runs = {name: greedy if name == "greedy" else read(ROOT / name) for name in NAMES}
    x, y, z = reference_map()
    i, j = np.unravel_index(np.nanargmin(z), z.shape)
    ref = z[i,j]
    results, geometry, terms, timing, errors, recommendations = [], [], [], [], [], []
    for name, data in runs.items():
        validate(data, greedy)
        summary = json.loads((ROOT / name / "summary.json").read_text())
        label = NAMES[name]
        best = data[np.argmin(data["cost"])]
        assert best["cost"] == float(summary["best_verified"]["cost"])
        gap = 100 * (data["best_so_far"] / ref - 1)
        results.append([label, f"{best['cost']:.7f}", f"{gap[-1]:+.4f}%", best["round"],
                        *[first_hit(gap, t) for t in THRESHOLDS]])
        geometry.append([label, *[f"{best[h]:.2f}" for h in ("itm_roc_m","etm_roc_m")],
                         *[f"{best[h]*1000:.3f}" for h in ("w_itm_m","w_etm_m")]])
        terms.append([label, *[f"{best[h+'_contribution']:.6g}" for h in ("perturbation","brownian","rtl")]])
        seconds = [data[h+"_seconds"][5:].sum() for h in ("fit","acquisition","trace")]
        timing.append([label, *[f"{t:.1f}" for t in [*seconds, sum(seconds)]]])
        if name == "direct":
            continue
        chosen = data[5:]
        prediction = chosen["predicted_cost"]
        assert np.isfinite(prediction).all()
        error = abs(prediction/chosen["cost"]-1)*100
        selected = chosen["source"] != "random"
        errors.append([label, (~selected).sum(), f"{np.median(error):.3f}%",
                       f"{np.median(error[selected]):.3f}%", (prediction<chosen["cost"]).sum()])
        rec = summary["extra_recommendation"]
        spread = rec.get("cost_std")
        recommendations.append([label, f"{rec['itm_roc_m']:.2f}", f"{rec['etm_roc_m']:.2f}",
                                f"{rec['predicted_cost']:.7f}", f"{rec['cost']:.7f}",
                                f"{rec['cost']-best['cost']:+.6f}", "—" if spread is None else f"{spread:.6f}"])
    print(results, geometry, timing, errors, recommendations, sep="\n")
    diagnostics = json.loads((ROOT / "near_minimum.json").read_text())
    near_rows = []
    for method, values in diagnostics.items():
        spread = values["median_spread"]
        near_rows.append([NAMES[method], f"{values['reference_prediction']:.7f}",
                          f"{values['median_error']:.3f}%", "—" if spread is None else f"{spread:.6f}"])
    winner = min(runs, key=lambda name: runs[name]["cost"].min())
    quickest = min(runs, key=lambda name: sum(runs[name][h+"_seconds"].sum()
                                              for h in ("fit", "acquisition", "trace")))
    hit_times = {name: first_hit(100*(data["best_so_far"]/ref-1), .1) for name,data in runs.items()}
    fastest = min(hit_times, key=lambda name: hit_times[name] if hit_times[name] != "—" else 71)
    plt.rcParams.update({"font.size":10, "axes.spines.top":False, "axes.spines.right":False,
                         "axes.edgecolor":"#bdcad2", "text.color":"#193447",
                         "axes.labelcolor":"#193447", "xtick.color":"#193447",
                         "ytick.color":"#193447", "axes.titlelocation":"left",
                         "axes.titleweight":"bold", "axes.titlepad":10, "axes.axisbelow":True})
    report = """<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Four optimizers at 25% perturbation · Finesse cavity comparison</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#eef3f5;color:#183548;font:16px/1.55 system-ui,sans-serif}
main{max-width:1130px;margin:24px auto;background:white;padding:clamp(16px,4vw,54px);border-top:6px solid #00745d}
h1,h2{line-height:1.13;letter-spacing:-.034em;margin:12px 0}h1{font-size:clamp(32px,4vw,48px)}h2{font-size:26px}
header p{font-size:18px}p{max-width:91ch}strong{color:#006451}
section,footer{border-top:1px solid #d7e1e6;margin-top:32px;padding-top:18px}
img{width:100%;height:auto;display:block;margin:20px 0 6px}
small,footer{display:block;color:#496174;font-size:14px;margin:12px 0}code{overflow-wrap:anywhere}
.scroll{overflow:auto}table{width:100%;border-collapse:collapse;white-space:nowrap;font:14px/1.5 system-ui;font-variant-numeric:tabular-nums}
th,td{padding:10px 9px;text-align:right;border-bottom:1px solid #dfe8ec}th{background:#edf4f5}
td:first-child,th:first-child{text-align:left;font-weight:700;color:#006451}tr:hover{background:#f2f8f6}
nav{display:flex;gap:18px;flex-wrap:wrap}a{color:#006451}
@media print{main{padding:0;margin:0}nav{display:none}img,table{break-inside:avoid}h2{break-after:avoid}td,th{padding:5px;font-size:11px}}
</style></head><body><main><header><strong>FINESSE ARM CAVITY &nbsp; / &nbsp; 25% PERTURBATION &nbsp; / &nbsp; SEED 0</strong>
""" + f"""
<h1>Four optimizers, five shared starting designs</h1>
<p><strong>{NAMES[winner]}</strong> found the lowest verified cost ({runs[winner]['cost'].min():.7f}).
{NAMES[fastest]} reached the 0.1% threshold first, at design {hit_times[fastest]}.
{NAMES[quickest]} used the least logged time to complete the 65 additional measurements.</p>
<p>The notebook’s 50 × 50 grid reached {ref:.7f} at ITM {x[i]:.2f} m and ETM {y[j]:.2f} m.
A negative gap means a measured design beat that sampled reference. One run per method leaves seed-to-seed variation unknown.</p>
<nav><a href="#budget">Budget</a><a href="#maps">Trajectories</a><a href="#physics">Geometry</a>
<a href="#prediction">Predictions</a><a href="#final">Final recommendations</a></nav></header>
<section id="budget"><h2>How quickly did each method approach the minimum?</h2>
{table(["Method","Best cost ↓","Gap","Best design","≤1%","≤0.5%","≤0.1%"],results)}
<small>The last three columns give the first design number at or below each threshold. A dash means the target was never reached. All design counts include the first five measurements.</small>
{convergence(runs,ref)}
<small>Gap = 100 × (best cost / grid minimum − 1). The vertical axis is linear within ±0.2% and logarithmic beyond. The time axis on the right uses a log scale. Each curve stops with its last measurement.</small>
<h2>Logged time for 65 new designs</h2>
{table(["Method","Training (s)","Search (s)","Finesse (s)","Total (s)"],timing)}
<p>Stage times exclude the shared starting sample, startup outside these stages and the separate recommendation checks.
The greedy campaign ran earlier. The other methods ran concurrently, so server load and first-fit setup affect this comparison.</p></section>
<section id="maps"><h2>Where each method sampled</h2>
<p>White lines connect successive measurements after initialization. The dark star marks the grid minimum and the outlined red diamond marks each method’s best measurement.</p>
<small>○ Initial designs &nbsp; ▲ Optimizer proposals &nbsp; □ Random fallbacks &nbsp; Gray cells have no finite notebook value.</small>
{paths(runs,x,y,z,False)}
<h2>Near the notebook minimum</h2>
{paths(runs,x,y,z,True)}
<small>The full maps saturate at cost 100. Close-ups saturate at 5% above the grid minimum. Lines entering from an edge connect to measurements outside the displayed region.</small></section>
<section id="physics"><h2>Best measured geometries</h2>
{table(["Method","ITM ROC (m)","ETM ROC (m)","ITM spot (mm)","ETM spot (mm)"],geometry)}
<h2>Weighted cost contributions</h2>
{table(["Method","Perturbation","Coating Brownian","Internal TEM₀₀ loss"],terms)}
<p>The objective adds 25% normalized perturbation sensitivity to 75% normalized beam cost.
Beam cost equally weights the Brownian proxy and internal round-trip loss. The nominal design sets both reference costs.
Each measurement includes nominal power, four ±0.33% curvature perturbations with fixed nominal input beam, and nominal beam radii.</p></section>
<section id="prediction"><h2>Prediction accuracy at the proposed geometries</h2>
{table(["Surrogate","Random / 65","All MdAPE","Selected MdAPE","Underestimates / 65"],errors)}
<p>MdAPE is the median absolute percentage error in cost before Finesse verification. Both columns exclude initialization.
The selected column also excludes random fallbacks. The methods visit different regions, so these errors describe their own choices.
Nelder–Mead evaluates Finesse directly.</p>
<h2>How well did the models learn the same low-cost region?</h2>
<p>After refitting on each campaign’s 70 designs, the three models predicted costs for the same {diagnostics['info']['cells']} notebook cells within 1% of the grid minimum.
This diagnostic uses the notebook only for evaluation. It has no effect on search or ranking.</p>
{table(["Surrogate","Prediction at grid winner","Regional MdAPE","Median member SD"],near_rows)}
<small>Regional MdAPE compares each predicted cost to that cell’s Finesse value. Median member SD summarizes the spread of the five individual cost predictions at each cell, in cost units.</small></section>
<section id="final"><h2>Separate check after design 70</h2>
<p>Each surrogate was refit on all 70 measurements. The lowest predicted cost on the stable grid seeded a bounded Nelder–Mead refinement.
One extra Finesse evaluation per surrogate verified the resulting recommendation. These three checks are outside all rankings and budgets above.</p>
{table(["Model","ITM (m)","ETM (m)","Prediction","Verified","Δ vs. best","Member SD"],recommendations)}
<small>Δ = verified recommendation cost minus the best in-budget measurement. Member SD is the population standard deviation of the five networks’ individual costs at the recommended geometry. It measures disagreement, with no calibration guarantee.</small></section>
<section><h2>Search rules</h2>
<p><strong>Nelder–Mead</strong> started with the three best non-collinear initial points. It cached exact repeats, rejected unstable geometries and restarted in another region after convergence. It used {sum(runs['direct']['source']=='simplex_0')} new designs in the first simplex search.</p>
<p><strong>Greedy and ensemble MeanBAX</strong> searched the stable part of a 500 × 500 grid and refined the minimum continuously.
A normalized distance below 0.001 to an existing measurement triggered a random unmeasured stable grid point.
Greedy used a single MLP. The ensemble averaged each of the six decoded physical predictions before applying the cost.</p>
<p><strong>InfoBAX</strong> used Abbot to score information gain about the set within 1% of the minimum on each of five sampled surfaces.
It chose among 179,806 stable grid points. Each hypothetical update used 100 epochs on a copy of the ensemble, with a matched control fit.</p>
<p>Each surrogate used fresh 2 → 64 → 64 → 6 SiLU networks and 1,000 full-batch Adam updates at 0.001 per round.
The four signed power differences use signed logs and the two beam radii use logs. Both ensembles shared the same seed schedule and double-precision Abbot trainer. The archived greedy run used single precision and the original PyTorch trainer. Training-point agreement can be high with only five examples. Ensemble disagreement was checked at the proposed designs.</p></section>
<footer>Measurements · <code>MLP/abbot/method_comparison/</code> and <code>MLP/abbot/runs/initial_sweep/n05_w025</code>.
Reference · <code>finesse_model_test/initial_model_test.ipynb</code>, 1,997 finite cells from <code>{MAP.name}</code>.</footer>
</main></body></html>"""
    output = ROOT / "report.html"
    output.write_text(report, encoding="utf8")


if __name__ == "__main__":
    main()

