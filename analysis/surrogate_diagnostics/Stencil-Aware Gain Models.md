# Stencil-aware gain models for BAX

Our BAX loop learns the cavity gain and then computes the cost from finite differences of the learned gain. A plain neural-network gain model gets the gain right to about 0.5% and the cost wrong by a factor of 17 to 170. This note explains why, describes the gain model that brings the cost error down to about 0.1% with the same data, and says what to do, and what accuracy to expect, when no physics model is available.

17–173× → 0.04–0.14% — Median error of the cost's sensitivity terms, plain MLP vs. the grey-box gain model, same 40-round data budget

0 / 3 → 7 / 7 — Closed-loop BAX runs that found the true optimum in 25 rounds

11%–24% → 1.6% — Cost-term error with no physics model at all: after 40 BAX rounds, and after several thousand

## Notation

Every symbol used below is defined here and again where it first matters.

| Symbol | Meaning |
|----|----|
| $x = (R_{\rm ITM}, R_{\rm ETM})$ | A design: the radii of curvature of the input test mass (ITM) and end test mass (ETM), in metres. Search box: $R_{\rm ITM}\in[-4134,-1434]$, $R_{\rm ETM}\in[1745,4245]$. |
| $q$ | Complex Gaussian beam parameter of the input laser beam at the ITM (Finesse node `ITM.p1.i`), in metres. |
| $q_{\rm cav}(x)$ | The cavity eigenmode at the same node for design $x$. Obtained from a Finesse beam trace, which takes about 12 ms and needs no power simulation. |
| $q_0$ | The matched input beam of the design being evaluated: $q_0 = q_{\rm cav}(x)$. |
| $P(x, q)$ | The **gain**: circulating power at detector `p_ITM_p2_i` for a 1 W laser, in watts. Zero if the cavity is unstable or does not lock. |
| $\delta_X$ | Perturbation of mirror $X\in\{{\rm ITM},{\rm ETM}\}$: $0.33\%$ of $\lvert R_X\rvert$, about 6–14 m. |
| stencil | The five geometries $x$, $x\pm\delta_{\rm ITM}$, $x\pm\delta_{\rm ETM}$ (one mirror changed at a time), all simulated with the input beam fixed at $q_0$. One BAX round simulates one stencil: 5 Finesse runs, called a **group**. |
| $P_D,\ P_{X\pm}$ | Gain at the nominal design and at $x\pm\delta_X$ (with $q=q_0$). |
| $\Delta P_{X\pm}$ | Stencil differences $P_{X\pm}-P_D$. |
| $C_X,\ C$ | Sensitivity term of mirror $X$, and the total cost (defined below). |
| $M(q_1,q_2)$ | Mode mismatch between two beams: the fraction of power that does not couple into the other mode. |
| $w_X$ | Radius of the cavity eigenmode's beam spot on mirror $X$ (from the beam trace). |
| $a,\ L,\ T_1,\ T_2$ | Mirror aperture radius 17 cm; cavity length 3994.47 m; ITM and ETM power transmissivities 0.014 and 5 ppm. |
| plateau | Designs with $P_D > 282$ W: 75% of lockable designs, including the optimum near $x\approx(-2740, 2740)$. |

## Why a good gain model gives a bad cost

The cost rewards high gain and low sensitivity to mirror errors:

$$
C(x) = \frac{1}{2}\,\frac{1}{P_D} + \frac{1}{2}\big(C_{\rm ITM}+C_{\rm ETM}\big),\qquad C_X = \frac{|\Delta P_{X+}|+|\Delta P_{X-}|}{\delta_X}.
$$

Unlockable designs have $P_D=0$, hence $C=\infty$. Three facts make $C_X$ hard to get from a learned gain:

- **The signal is tiny.** On the plateau $|\Delta P|\approx 2\times10^{-5}\,P_D$: about 5 mW on 282 W.
- **It is second order.** $\Delta P_{X+}$ and $\Delta P_{X-}$ are both negative: the cost measures the *curvature* of $P$ with respect to $R_X$ at fixed $q$. This curvature is almost exactly mode mismatch: $\Delta P_{X\pm}\approx -P_D\,M\big(q_0,\,q_{\rm cav}(x\pm\delta_X)\big)$, with a median ratio of 1.0000 over thousands of Finesse runs.
- **Value errors are amplified.** If the surrogate is $\hat P = P + e$, then $\Delta\hat P - \Delta P = e(x\pm\delta_X) - e(x)$. With independent relative errors of size $\varepsilon$, the cost terms err by about $3\text{–}4\times10^{4}\,\varepsilon$ on the plateau, so a 10% cost needs $\varepsilon\lesssim3\times10^{-6}$. Ordinary regression gives $\varepsilon\sim10^{-3}$.

A plain MLP adds one more problem. Its inputs $(R_{\rm ITM}, R_{\rm ETM}, {\rm Re}\,q, {\rm Im}\,q)$ are nearly redundant in the training data, because $q = q_{\rm cav}(x)$ at every nominal point. The network can fit the values while giving the $R$ and $q$ directions large, opposite slopes. A stencil changes $R$ at fixed $q$ and exposes one of them. Measured on the project's MLP, the stencil-difference errors are 23–243 times the true 5 mW signal.

## The approach

```mermaid
flowchart LR
  A["Candidate design x"] --> B["Beam trace, ~12 ms per geometry:<br/>q0, q_cav, w_ITM, w_ETM, M<br/>for the 5 stencil geometries"]
  B --> C["Grey-box gain model<br/>P = P_clip · e^r · (1 − M)"]
  C --> D["Cost from the 5 predicted gains"]
  D --> E["BAX / PSO proposes x*"]
  E --> F["Finesse: 5 runs at the stencil of x*"]
  F --> G["Training: value loss on P_D<br/>+ relative loss on each ΔP"]
  G --> C
```

Three ideas carry the method. Each answers one of the facts above.

1.  **Put the second-order physics in the model's structure.** The mismatch factor makes the curvature an analytic product instead of the difference of two network outputs.
2.  **Supervise differences, not only values.** Every BAX round already returns the exact $\Delta P$ of a stencil. Those labels contain no cancellation.
3.  **Give the network physical coordinates.** Spot radii and mismatch replace the redundant $(R, q)$ inputs, so the response at fixed $q$ is determined rather than left free.

Question 1

## Which model to use inside BAX

**A grey-box gain model.** It is still a model of the gain $P(x', q)$ at any geometry $x'$ and input beam $q$, but written as two analytic factors times a learned correction.

$$
\hat P(x', q) \;=\; \underbrace{P_{\rm clip}\big(w_{\rm ITM}, w_{\rm ETM}\big)}_{\text{analytic}}\;\; \underbrace{e^{\,r_\theta(w_{\rm ITM},\,w_{\rm ETM})}}_{\text{learned}}\;\; \underbrace{\Big[1 - M\big(q,\,q_{\rm cav}(x')\big)\Big]}_{\text{analytic}}
$$

- **Mismatch factor.** $M(q_1,q_2)=|q_1-q_2|^2/|q_1-q_2^{*}|^2$, where $^{*}$ is complex conjugation. It is zero at the nominal design ($q=q_0=q_{\rm cav}$) and carries the whole plateau curvature.
- **Clipping factor.** The matched circulating power of a two-mirror cavity whose round trip loses the part of the Gaussian beam outside the 17 cm apertures: $P_{\rm clip}=\frac{J_0(0.1)^2\,T_1}{\big[1-r_1r_2\,(1-e_{\rm ITM})(1-e_{\rm ETM})\big]^2},\qquad e_X = e^{-2a^2/w_X^2},\quad r_i=\sqrt{1-T_i}.$ Here $e_X$ is the fraction of beam power outside aperture $X$, and $J_0(0.1)^2$ is the carrier fraction left by the 0.1 rad phase modulator.
- **Learned correction.** $r_\theta$ is a small float64 MLP (2 → 64 → 64 → 1) whose last layer starts at zero. Training therefore starts from the pure physics model and only learns what it misses, such as higher-order modes and diffraction beyond Gaussian clipping.

At prediction time only beam traces are needed: one per stencil geometry. The cost is formed from the five predicted gains exactly as in the project code. For BAX's posterior, use an ensemble of several $r_\theta$ networks and evaluate all five stencil points with the same member, so the five predictions stay consistent. We did not need the ensemble to reach the accuracy reported here.

### Code for features, model and cost

```python
# features from a cheap Finesse beam trace (no power simulation)
def beam_features(R_itm, R_etm, q_in):
    kat = kat_manipulation(R_itm, R_etm, base_kat, include_aperture_maps=False)   # no fixed-q 'gauss'
    if not kat.cavArm.is_stable:          # analytic gate: P = 0, cost = inf
        return None
    q_cav = complex(kat.beam_trace()[kat.ITM.p1.i].qx.q)
    M = abs(q_in - q_cav)**2 / abs(q_in - q_cav.conjugate())**2
    w = lambda q: (-lam / (pi * (1 / q).imag)) ** 0.5     # spot radius; lam = 1064 nm
    return w(q_cav), w(q_cav + L), M                      # ITM spot, ETM spot (q propagated by L), mismatch

# grey-box gain model (PyTorch, float64)
def P_clip(w_itm, w_etm, a=0.17, T1=0.014, T2=5e-6, J0sq=0.99501):
    e_i, e_e = exp(-2 * a**2 / w_itm**2), exp(-2 * a**2 / w_etm**2)
    return J0sq * T1 / (1 - sqrt(1 - T1) * sqrt(1 - T2) * (1 - e_i) * (1 - e_e)) ** 2

class GreyBoxGain(nn.Module):
    def __init__(self):
        super().__init__()
        self.r = mlp(2, [64, 64], 1)                       # residual log-factor
        nn.init.zeros_(self.r[-1].weight); nn.init.zeros_(self.r[-1].bias)
    def forward(self, w_itm, w_etm, M):
        w = torch.stack([w_itm, w_etm], -1)
        return P_clip(w_itm, w_etm) * torch.exp(self.r(standardize(w))).squeeze(-1) * (1 - M)

# cost of a candidate design, from the five predicted gains
def surrogate_cost(model, R_itm, R_etm):
    q0 = matched_q(R_itm, R_etm)                          # beam trace at the nominal design
    P = {s: model(*beam_features(*geometry(R_itm, R_etm, s), q_in=q0)) for s in ("D", "I+", "I-", "E+", "E-")}
    C_I = (abs(P["I+"] - P["D"]) + abs(P["I-"] - P["D"])) / d_itm
    C_E = (abs(P["E+"] - P["D"]) + abs(P["E-"] - P["D"])) / d_etm
    return 0.5 / P["D"] + 0.5 * (C_I + C_E)
```

Question 2

## Is there special data preprocessing?

**Yes, but it is mostly about what each sample is allowed to teach.** No new simulations are needed: we use the project's initial LHS data and the five runs of each BAX round, as before.

- **Computed inputs.** The network sees spot radii $(w_{\rm ITM}, w_{\rm ETM})$, and the model uses the mismatch $M$. Both come from the beam trace. Raw $(R, q)$ are not network inputs.
- **No regression across the stability cliff.** Unstable or unlockable designs are dropped from training. At prediction time the beam trace's stability test returns $P=0$ and $C=\infty$ directly. The project's current practice of storing them as rows with $q=(0,0)$ and $P=0$ goes away.
- **Keep each stencil together.** Its nominal point supplies a *value* label, $P_D$. Each partner supplies a *difference* label, $\Delta P = P_{\rm partner} - P_D$, against its own nominal point. The initial data (an LHS design plus one diagonal partner) are used the same way.
- **Relative difference loss**, so that a 5 mW plateau difference and a 10 W difference near the stability edge count equally: $\mathcal L = \sum_{\text{nominal points}} \ell\Big(\log(1+\hat P_D)-\log(1+P_D)\Big) \;+\; \sum_{\text{partners}} \ell\!\left(\frac{\Delta\hat P-\Delta P}{|\Delta P| + 1\ {\rm mW}}\right),$ where $\ell$ is the Smooth-L1 loss (for the value term, the project's existing center-focused version).
- **float64 throughout.** Rounding $\log(1+P)$ to float32 alone costs about 0.5% in the cost terms.

### Why partners get no value label

A value label at a perturbed point asks the model to match $P$ to about $10^{-4}$, while the information that matters there, the 5 mW difference, is $2\times10^{-5}$ of $P$. Value errors then leak into the response. In an early version the model learned a coefficient $\kappa$ in $1-\kappa M$; fitted by value regression it drifted to 2.8–5.9 (the physical value is 1) and inflated every cost term by the same factor. Fixing $\kappa=1$, or learning it only from differences, removed the problem. The rule that follows: anything that controls the stencil response is learned from differences.

### Training settings

Adam with a cosine learning-rate decay from $10^{-3}$ to $10^{-5}$ over 3000 epochs, batches of 64 rows with whole stencils kept together, then an L-BFGS polish of 500 iterations. Training takes about one minute on 4 CPU cores for a 40-round data set.

Question 3

## How the ill-conditioning disappears while we still model the gain

**The cost's difficult part is no longer the difference of two network outputs.** Write the predicted stencil difference with the model above:

$$
\Delta\hat P_{X\pm} \;\approx\; \underbrace{-\,\hat P_D\,M\big(q_0,\,q_{\rm cav}(x\pm\delta_X)\big)}_{\text{analytic: the }10^{-5}\text{ curvature}} \;+\; \underbrace{\Big[P_{\rm clip}\,e^{r_\theta}\Big]_{x}^{\,x\pm\delta_X}}_{\text{learned: clipping slope}}
$$

1.  **The curvature is a product, not a subtraction.** Its error is the relative error of $\hat P_D$ (about $10^{-5}$) times the 5 mW signal, instead of the error of $\hat P$ times 282 W.
2.  **The learned part is fitted to exact differences.** The relative difference loss measures its error against the signal, so it stays a small correction.
3.  **The $R$–$q$ redundancy is broken.** $M$ depends explicitly on $q-q_{\rm cav}(x')$, so the response at fixed $q$ comes from physics instead of being an arbitrary split of slopes.

| Same data: 100 LHS pairs + 40 BAX groups | Project MLP | Grey-box model |
|----|----|----|
| Gain error (median, relative) | 0.24–0.57% | 0.0003–0.002% |
| Stencil-difference error ÷ true $\lvert\Delta P\rvert$ (plateau, median) | 23–243 | 0.005–0.04 |
| Cost-term error $C_{\rm ITM}$ / $C_{\rm ETM}$ (median, relative) | 101–172× / 16–38× | 0.04–0.14% / 0.04–0.13% |
| Rank correlation of predicted vs. true cost | 0.15–0.41 | 0.999 |
| Closed loop (25 rounds): true optimum found | 0 of 3 runs | 7 of 7 runs, in round 1–2 |
| Predicted ÷ true cost at the chosen points | 0.02–0.11 | 1.00 |

Ranges span random seeds. Errors are medians over 826 lockable test designs, never used in training. The closed loop picks from 6626 pre-simulated candidates, reveals the chosen stencil's Finesse result, retrains, and repeats; its seven grey-box runs are three with the model above and four with an earlier variant that learns the clipping factor instead of using the formula.

Two limits remain. Away from the plateau, where clipping dominates, the cost terms are still 15–50% off, because BAX-style data rarely sample there. The cheapest off-plateau design costs 1.6 times the optimum, so this error is not harmless in principle. In our tests it did not mislead the search: the model still picked the true optimum on the 50 × 50 grid and in every closed loop. A search that has to work near the stability edge needs stencils there. Second, for this simplified cavity the analytic factors are already almost complete: without any training they reproduce the plateau cost terms to about 0.004%.

Question 4

## When no reliable physics factor exists

**Keep the two ideas that do not depend on physics: make the stencil differences outputs of the model, and train them on the exact differences that BAX simulates anyway.** What the analytic factors added on top was accuracy, not the escape from ill-conditioning.

### Stencil-structured gain model

Model the five stencil gains of a design jointly, as smooth functions of $x$ alone, with the differences as outputs:

$$
\hat P(x\pm\delta_X) \;=\; \hat P_D(x) \;\pm\; \hat a_X(x) \;+\; \hat b_X(x),\qquad \hat C_X = \frac{2\max\big(|\hat a_X|,\,|\hat b_X|\big)}{\delta_X}.
$$

Here $\hat a_X$ is the odd (first-order) part of the stencil response and $\hat b_X$ the even (second-order) part. Their labels come straight from each simulated stencil: $a_X = (\Delta P_{X+}-\Delta P_{X-})/2$ and $b_X=(\Delta P_{X+}+\Delta P_{X-})/2$. Each output is regressed on its own scale: $\log P_D$, and $\operatorname{asinh}(a/10^{-4}\,{\rm W})$ for the differences. This is still a gain model, but only for the five geometries the cost uses. A Gaussian-process version also gives BAX a calibrated posterior.

### Other ways to recover what the physics factors provided

- **A cheaper simulation as the "physics".** Use a low-fidelity Finesse run (no aperture maps, fewer higher-order modes) or beam-trace outputs such as `Model.detect_mismatches` as the baseline, and learn only the difference to the full simulation (multi-fidelity or Δ-learning).
- **Design the data for derivatives.** Use axial ±δ stencils (not a single diagonal partner), and add stencils where BAX is searching.
- **Guard the optimizer.** Give BAX an ensemble or GP posterior and a trust region. Each round's true cost then checks the surrogate where it matters. The project's run 1 got stuck where the model predicted a far too low cost.

### What accuracy to expect

We ran the physics-free variants on the same ground-truth data, with no spot radii, no mismatch and no clipping formula:

| BAX groups in training | Pointwise black box + difference loss | Stencil-structured MLP | Stencil-structured GP | Grey-box (reference) |
|----|----|----|----|----|
| 40 (a 40-round run) | 41%–76% | 11%–24% | 22%–80% | 0.04%–0.14% |
| 160 | 37% | 10% | 14% | 0.03%–0.06% |
| 640 | 37% | 8.9% | 15% | 0.04% |
| 2560 | 3.7% | 8.8% | 2.6% | — |
| all ≈ 6600–8200 | 1.6% | 8.0% | — | — |

Median relative error of the worse of $C_{\rm ITM}$ and $C_{\rm ETM}$ on the 826 test designs; ranges at 40 groups span three seeds (five for the grey-box model); green marks the best physics-free model in each row. Each row also includes 100 LHS designs with value labels. "Pointwise black box" is a float64 MLP of $(R, q)$ trained with the same value and relative-difference losses as the grey-box model.

**Without physics factors, the cost-term error is about 11%–24% after the 40 rounds of a typical run, about 10% after a few hundred, and 1.6%–2.6% after several thousand** (2560–8192 BAX groups, i.e. 13,000–41,000 Finesse runs). That is roughly 50 to 500 times worse than the grey-box model at comparable data, but far better than the plain MLP, which never got below the no-skill level. With little data the stencil-structured model is clearly the best choice; with thousands of groups a pointwise model trained with the same difference loss catches up. Median accuracy is not the whole story: in two runs a few badly predicted designs formed a false minimum whose true cost was 18–29 times the optimum. Without physics, BAX therefore needs a posterior (ensemble or GP) and must check each proposal against Finesse.

### Why the three physics-free models scale differently

Once differences are supervised, cancellation no longer limits accuracy; the cost error becomes the ordinary regression error of the stencil response, and it falls with data. The stencil-structured MLP learns fastest from few groups, because each group gives it its targets directly, but it levels off near 8%: the odd part of the response changes sign across the design space and the even part changes by orders of magnitude within tens of metres at the plateau edge, and its smooth outputs blur those features. The pointwise model and the GP keep improving. With thousands of stencils the data fill the neighbourhood of the design surface, so the response at fixed $q$ is no longer underdetermined, and the pointwise model reaches 1.6%. Two things were needed in every case: the relative difference loss and float64. Without them a plain MLP stayed at the no-skill level (about 85% error) even with 8192 groups.

## Summary

- The cost is a 10⁻⁵ relative, second-order property of the gain. A gain model that subtracts its own predictions cannot deliver it, however much data or capacity it has.
- Keep modelling the gain, but carry the stencil response in the model's structure (analytic factors where physics allows, explicit difference outputs where it does not), and train it on the exact stencil differences that BAX produces for free.
- With physics factors: about 0.1% cost-term error and the true optimum found in every closed-loop run, from 40 BAX rounds. Without them: about 11%–24% from 40 rounds and 1.6%–2.6% from several thousand, provided the differences are supervised and BAX guards against false minima.

### How these numbers were obtained

Ground truth: about 73,000 Finesse 3.0.0 simulations run with the project's own code path (1001 × 1001 aperture maps, maxtem 6, detector `p_ITM_p2_i`). They include a 50 × 50 design grid, 8192 random training stencils, 1024 random test stencils (826 lockable), multi-step probes of $\Delta P$ against step size, and 2048 designs built like the project's initial data. "40 groups" means 100 LHS designs with a diagonal partner plus 40 random stencils, about the data of a 40-round BAX run. Errors are medians over lockable test designs. Four independent reviewers re-derived the main claims from the raw data.

### Key references

Neiswanger, Wang & Ermon (2021), Bayesian Algorithm Execution, ICML. Czarnecki et al. (2017), Sobolev Training for Neural Networks, NeurIPS. Ramakrishnan et al. (2015), Δ-machine learning, J. Chem. Theory Comput. Kennedy & O'Hagan (2000), multi-fidelity computer models, Biometrika. Solak et al. (2003), derivative observations in Gaussian processes, NIPS. Moré & Wild (2011), estimating computational noise, SIAM J. Sci. Comput. Bond, Brown, Freise & Strain (2016), Interferometer techniques for gravitational-wave detection, Living Rev. Relativ.

Data and scripts: `/sdf/group/mli/zhezhang/projects/ligo-opt-env` on S3DF (`gt/` ground truth, `ml/` models and closed loops). Full diagnosis: the companion report "Gain→Cost 误差诊断".
