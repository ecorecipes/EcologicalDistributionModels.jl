# Integrated Species Distribution Modelling, GAM/BART Uncertainty, and Detection Correction
Simon Frost

- [About this case study](#about-this-case-study)
- [Setup](#setup)
- [1. Simulating roadside sampling bias alongside unbiased PA
  surveys](#1-simulating-roadside-sampling-bias-alongside-unbiased-pa-surveys)
- [2. Naive PO vs PA-only vs Integrated SDM
  (`fit_isdm`)](#2-naive-po-vs-pa-only-vs-integrated-sdm-fit_isdm)
- [3. Flexible nonlinear SDMs: `GAM.jl` and
  `BayesianAdditiveRegressionTrees.jl`](#3-flexible-nonlinear-sdms-gamjl-and-bayesianadditiveregressiontreesjl)
- [4. Imperfect detection in presence–absence surveys
  (`fit_occupancy_sdm`)](#4-imperfect-detection-in-presenceabsence-surveys-fit_occupancy_sdm)
- [5. Provenance ledger and spatial coarsening fidelity
  (`ResilienceCore`)](#5-provenance-ledger-and-spatial-coarsening-fidelity-resiliencecore)
- [References](#references)

## About this case study

Real-world biodiversity data rarely consist of a single clean sample.
Opportunistic presence-only (PO) records are numerous but heavily biased
towards roads, trails, and populated areas; structured presence–absence
(PA) plots are unbiased but scarce and expensive; and field surveys
frequently miss occupied sites when detection probability is less than
one.

Following **Fithian et al. (2015, *Methods in Ecology and Evolution*
6:424–438)**, **Isaac et al. (2020, *Trends in Ecology & Evolution*
35:56–67)**, and **Kéry et al. (2010, *Journal of Applied Ecology*
47:1394–1402)**, this case study demonstrates:

1.  How severe roadside sampling bias corrupts a naive PO point-process
    SDM — and how jointly fitting an **Integrated SDM (`fit_isdm`)**
    recovers the unbiased ecological niche with narrower confidence
    intervals than PA data alone.
2.  How optional weak-dependency extensions add **penalised-spline GAM
    (`fit_gam_sdm`)** and **Bayesian Additive Regression Trees
    (`fit_bart_sdm`)** suitability and posterior uncertainty maps.
3.  How **detection-corrected occupancy SDMs (`fit_occupancy_sdm`)**
    separate habitat suitability ($\psi$) from imperfect visit-level
    detection ($p$).
4.  How `ResilienceCore` records an auditable provenance ledger
    (`derivation_ledger`) and quantifies spatial-upscaling error
    (`coarsening_bound`).

All datasets below are illustrative simulations generated
deterministically with seeded `Random.Xoshiro` streams.

## Setup

``` julia
using BayesianAdditiveRegressionTrees
using EcologicalDistributionModels
using GAM
using Plots: Plots, heatmap, plot, plot!, scatter!, bar
using Random: Xoshiro
using ResilienceCore: ResilienceCore, coarsening_bound, derivation_ledger, ledger_markdown
using Statistics: cor, mean, std

# Shared Markdown table and plot-default helpers from vignettes/_common.jl
include(joinpath(@__DIR__, "..", "_common.jl"))
```

## 1. Simulating roadside sampling bias alongside unbiased PA surveys

Consider a $30 \times 30$ km study region with two ecological predictors
— `elevation` and `moisture` — plus a strongly confounding
observer-accessibility layer `road_access` that correlates positively
with low elevation (highways follow valley bottoms).

``` julia
xs = collect(0.5:1.0:29.5)
ys = collect(0.5:1.0:29.5)
ny, nx = length(ys), length(xs)

elevation = [(ys[i] - 15.0) / 8.0 + 0.35 * sin(xs[j] / 5.0) for i in 1:ny, j in 1:nx]
moisture = [(xs[j] - 15.0) / 8.0 - 0.25 * cos(ys[i] / 6.0) for i in 1:ny, j in 1:nx]
# Roads concentrate strongly in the lowlands (negatively correlated with elevation!)
road_access = [-0.85 * elevation[i, j] + 0.55 * cos(xs[j] / 4.5) for i in 1:ny, j in 1:nx]

grid = EnvironmentalGrid(xs, ys, (; elevation, moisture, road_access); crs="EPSG:3857")

# True species prefers high elevation (+1.0) and dry-to-moderate moisture (-0.75),
# while observers strongly oversample accessible roads (+1.6)!
beta_true = [1.0, -0.75]
gamma_true = [1.6]

sim = simulate_isdm(grid, beta_true, gamma_true;
                    env_layers=[:elevation, :moisture],
                    bias_layers=[:road_access],
                    alpha_pa=-0.9, alpha_po=-0.1,
                    n_pa=150, pa_area=1.0, rng=Xoshiro(202602))

println("Simulated ", size(sim.po_env, 1), " biased PO records and ",
        length(sim.pa_y), " unbiased PA survey plots (PA prevalence = ",
        round(mean(sim.pa_y); digits=3), ").")
```

    Simulated 1574 biased PO records and 150 unbiased PA survey plots (PA prevalence = 0.42).

## 2. Naive PO vs PA-only vs Integrated SDM (`fit_isdm`)

We fit three models to the same landscape:

- **Naive PO (`fit_ippp`)**: ignores `road_access` completely.
- **PA-only (`fit_pa_sdm`, `:cloglog`)**: unbiased, but limited to 150
  survey plots.
- **Integrated SDM (`fit_isdm`)**: couples both likelihoods over the
  shared ecological niche $\beta$ while isolating `road_access` in the
  PO thinning term $z(s)^\top \gamma$.

``` julia
naive_po = fit_ippp(sim.po_env, sim.bg_env, sim.bg_weights;
                    classes=[:linear], standardize=false,
                    covariate_names=[:elevation, :moisture])
pa_only = fit_pa_sdm(sim.pa_env, sim.pa_y; link=:cloglog,
                     offset=log.(sim.pa_area), standardize=false,
                     covariate_names=[:elevation, :moisture])
isdm = fit_isdm(sim.po_env, sim.po_bias, sim.bg_env, sim.bg_bias, sim.bg_weights,
                sim.pa_env, sim.pa_y; pa_area=sim.pa_area,
                env_names=[:elevation, :moisture], bias_names=[:road_access])

sp_po = spatial_predict(naive_po, grid; type=:cloglog)
sp_pa = spatial_predict(pa_only, grid; type=:response)
sp_isdm = spatial_predict(isdm, grid; type=:cloglog)

true_vec = vec(sim.true_suitability.values)
comp_rows = [
    ["True DGP", beta_true[1], "-", beta_true[2], "-", gamma_true[1], 1.0, 0.0],
    ["Naive PO (IPPP)", naive_po.beta[1], naive_po.se[2], naive_po.beta[2], naive_po.se[3],
     "-", cor(vec(sp_po.values), true_vec),
     sqrt(mean((vec(sp_po.values) .- true_vec) .^ 2))],
    ["PA-only (cloglog GLM)", pa_only.beta[1], pa_only.se[2], pa_only.beta[2],
     pa_only.se[3], "-", cor(vec(sp_pa.values), true_vec),
     sqrt(mean((vec(sp_pa.values) .- true_vec) .^ 2))],
    ["Integrated SDM (PO + PA)", isdm.beta[1], isdm.se[3], isdm.beta[2], isdm.se[4],
     isdm.gamma[1], cor(vec(sp_isdm.values), true_vec),
     sqrt(mean((vec(sp_isdm.values) .- true_vec) .^ 2))],
]
md_table(["Model", "beta(elev)", "SE", "beta(moist)", "SE", "gamma(road)",
          "Map r", "Map RMSE"], comp_rows; digits=3)
```

| Model | beta(elev) | SE | beta(moist) | SE | gamma(road) | Map r | Map RMSE |
|:---|---:|---:|---:|---:|---:|---:|---:|
| True DGP | 1.0 | \- | -0.75 | \- | 1.6 | 1.0 | 0.0 |
| Naive PO (IPPP) | -0.337 | 0.024 | -1.046 | 0.03 | \- | 0.387 | 0.387 |
| PA-only (cloglog GLM) | 0.859 | 0.166 | -0.899 | 0.166 | \- | 0.985 | 0.056 |
| Integrated SDM (PO + PA) | 0.967 | 0.07 | -0.768 | 0.025 | 1.535 | 1.0 | 0.011 |

Notice two decisive results of Fithian et al. (2015):

1.  **Bias elimination:** Naive PO severely underestimates (and flips
    the sign of) the positive elevation effect because lowland roads
    attract observers, whereas `fit_isdm` accurately recovers both
    $\beta$ and $\gamma_{\text{road}} \approx 1.6$.
2.  **Precision gain (Fisher-information additivity):** `fit_isdm`
    achieves smaller standard errors on $\beta$ and lower spatial map
    RMSE than `pa_only` by borrowing information from the large PO
    dataset once accessibility bias is modelled explicitly.

![](02_ecology_integrated_sdm_files/figure-commonmark/cell-5-output-1.png)

## 3. Flexible nonlinear SDMs: `GAM.jl` and `BayesianAdditiveRegressionTrees.jl`

When species responses are nonlinear or involve interactions, loading
`GAM` and `BayesianAdditiveRegressionTrees` unlocks `fit_gam_sdm`
(penalised thin-plate splines via REML) and `fit_bart_sdm` (Bayesian
sum-of-trees with full posterior mean and standard deviation maps).

``` julia
gam_sdm = fit_gam_sdm(sim.pa_env, sim.pa_y; covariate_names=[:elevation, :moisture],
                      link=:cloglog, k=7, method=:REML)
bart_sdm = fit_bart_sdm(sim.pa_env, sim.pa_y; covariate_names=[:elevation, :moisture],
                        link=:probit, ntrees=40, nburn=150, nsave=150, seed=19)

sp_gam = spatial_predict(gam_sdm, grid; se=true)
sp_bart = spatial_predict(bart_sdm, grid; se=true)

flex_rows = [
    ["GAM SDM (cloglog, REML)", cor(vec(sp_gam.values), true_vec),
     sqrt(mean((vec(sp_gam.values) .- true_vec) .^ 2)), mean(sp_gam.se)],
    ["BART SDM (probit, 150 draws)", cor(vec(sp_bart.values), true_vec),
     sqrt(mean((vec(sp_bart.values) .- true_vec) .^ 2)), mean(sp_bart.se)],
    ["ISDM (PO + PA)", cor(vec(sp_isdm.values), true_vec),
     sqrt(mean((vec(sp_isdm.values) .- true_vec) .^ 2)),
     mean(spatial_predict(isdm, grid; se=true).se)],
]
md_table(["Model", "Map correlation r", "Map RMSE", "Mean cell SE / posterior SD"],
         flex_rows; digits=3)
```

| Model | Map correlation r | Map RMSE | Mean cell SE / posterior SD |
|:---|---:|---:|---:|
| GAM SDM (cloglog, REML) | 0.96 | 0.091 | 0.067 |
| BART SDM (probit, 150 draws) | 0.94 | 0.108 | 0.115 |
| ISDM (PO + PA) | 1.0 | 0.011 | 0.033 |

![](02_ecology_integrated_sdm_files/figure-commonmark/cell-7-output-1.png)

## 4. Imperfect detection in presence–absence surveys (`fit_occupancy_sdm`)

Even structured surveys suffer from false absences when detection
probability $p < 1$ (Kéry et al. 2010). Fitting a standard PA GLM to
pooled single-visit or naive presence histories confounds habitat
suitability with detectability. Here we simulate 200 spatial sites each
visited $K = 4$ times with visit-level wind-speed effects on detection,
and compare a naive PA GLM against `fit_occupancy_sdm`.

``` julia
rng_occ = Xoshiro(202603)
S_occ = 200
X_occ = randn(rng_occ, S_occ, 2)
X_det = randn(rng_occ, S_occ, 4, 1)  # visit-level survey effort / weather

occ_sim = simulate_occupancy_sdm(X_occ, 0.2, [1.3, -0.9], -0.5, [0.9];
                                 X_det=X_det, n_visits=4, rng=rng_occ)
y_naive = Float64[any(==(1), view(occ_sim.Y, i, :)) ? 1.0 : 0.0 for i in 1:S_occ]

naive_glm = fit_pa_sdm(X_occ, y_naive; link=:logit, covariate_names=[:elevation, :moisture])
occ_sdm = fit_occupancy_sdm(occ_sim.Y, X_occ; X_det=X_det,
                            occ_names=[:elevation, :moisture], det_names=[:effort])

occ_rows = [
    ["True generating process", mean(occ_sim.psi), 0.2, 1.3, -0.9, mean(occ_sim.p)],
    ["Naive PA GLM (ignores p < 1)", mean(predict_suitability(naive_glm, X_occ)),
     naive_glm.alpha, naive_glm.beta[1], naive_glm.beta[2], "-"],
    ["Occupancy-SDM (detection-corrected)", occ_sdm.mean_psi, occ_sdm.alpha_occ,
     occ_sdm.beta_occ[1], occ_sdm.beta_occ[2], occ_sdm.mean_p],
]
md_table(["Model", "Mean psi", "alpha_occ", "beta(elev)", "beta(moist)", "Mean p"],
         occ_rows; digits=3)
```

| Model | Mean psi | alpha_occ | beta(elev) | beta(moist) | Mean p |
|:---|---:|---:|---:|---:|---:|
| True generating process | 0.543 | 0.2 | 1.3 | -0.9 | 0.389 |
| Naive PA GLM (ignores p \< 1) | 0.46 | -0.254 | 1.081 | -0.706 | \- |
| Occupancy-SDM (detection-corrected) | 0.527 | 0.104 | 1.351 | -0.954 | 0.406 |

Ignoring imperfect detection systematically depresses estimated mean
occupancy and attenuates the ecological intercept, whereas
`fit_occupancy_sdm` accurately recovers both true occupancy and
visit-level detection probability.

## 5. Provenance ledger and spatial coarsening fidelity (`ResilienceCore`)

With `ResilienceCore` loaded, `derivation_ledger(isdm)` records the
provenance of the combined PO and PA data streams, and
`coarsening_bound(isdm, grid, factor)` quantifies the Jensen-inequality
occupancy defect caused by spatial upscaling.

``` julia
led = derivation_ledger(isdm)
cb2 = coarsening_bound(isdm, grid, 2; fine_model=:grid_1km, coarse_model=:grid_2km)
cb3 = coarsening_bound(isdm, grid, 3; fine_model=:grid_1km, coarse_model=:grid_3km)

cb_rows = [
    ["1 km -> 2 km (factor 2)", cb2.error_bound, cb2.witness[:max_block_diff],
     cb2.witness[:fine_expected_area], cb2.witness[:coarse_expected_area]],
    ["1 km -> 3 km (factor 3)", cb3.error_bound, cb3.witness[:max_block_diff],
     cb3.witness[:fine_expected_area], cb3.witness[:coarse_expected_area]],
]
md_table(["Upscaling", "Area-weighted L1 bound", "Max block diff",
          "Fine expected area", "Coarse expected area"], cb_rows; digits=4)
```

| Upscaling | Area-weighted L1 bound | Max block diff | Fine expected area | Coarse expected area |
|:---|---:|---:|---:|---:|
| 1 km -\> 2 km (factor 2) | 0.0004 | 0.0019 | 372.9423 | 372.8659 |
| 1 km -\> 3 km (factor 3) | 0.0011 | 0.0048 | 372.9423 | 372.7384 |

``` julia
println(ledger_markdown(led))
```

    # Derivation Ledger: `IntegratedSDM`

    - **Schema:** `ecorecipes.derivation-ledger/1`
    - **Events:** 3
    - **Total stated error bound:** 0.0
    - **Verification:** 0 Lean-proved, 3 runtime-checked, 0 heuristic, 0 unverified
    - **Metadata:** `model_type` = :IntegratedSDM

    | # | Kind | Target | Inputs | Verification | Error Bound | Certificate | Note |
    |---|---|---|---|---|---|---|---|
    | 1 | `:parameterize` | `po_stream` | `elevation`, `moisture`, `road_access` | `:checked_runtime` | — | — | Observer-biased presence-only thinned IPPP stream |
    | 2 | `:parameterize` | `pa_stream` | `elevation`, `moisture` | `:checked_runtime` | — | — | Unbiased structured presence-absence cloglog stream |
    | 3 | `:compose` | `IntegratedSDM` | `po_stream`, `pa_stream` | `:checked_runtime` | — | — | Joint ISDM combining PO and PA streams over shared niche beta |

## References

- Fithian, W., Elith, J., Hastie, T. & Keith, D. A. (2015). Bias
  correction in species distribution models: pooling survey and
  collection data for multiple species. *Methods in Ecology and
  Evolution* 6(4):424–438.
- Isaac, N. J. B. et al. (2020). Data integration for large-scale models
  of species distributions. *Trends in Ecology & Evolution* 35(1):56–67.
- Kéry, M., Gardner, B. & Monnerat, C. (2010). Predicting species
  distributions from checklist data using site-occupancy models.
  *Journal of Biogeography* 37(10):1851–1862.
