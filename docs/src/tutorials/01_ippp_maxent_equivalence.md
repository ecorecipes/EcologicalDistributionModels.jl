# MaxEnt as an Inhomogeneous Poisson Point Process, Climate Novelty, and Range Shifts
Simon Frost

- [Overview](#overview)
- [Setup](#setup)
- [1. Constructing an environmental landscape and simulating an
  IPPP](#1-constructing-an-environmental-landscape-and-simulating-an-ippp)
- [2. Exact MaxEnt–IPPP equivalence (Renner & Warton
  2013)](#2-exact-maxentippp-equivalence-renner--warton-2013)
  - [Quadrature-resolution
    convergence](#quadrature-resolution-convergence)
- [3. Presence-only calibration: Continuous Boyce Index and response
  curves](#3-presence-only-calibration-continuous-boyce-index-and-response-curves)
- [4. Climate-warming projection, MESS novelty, and range
  shift](#4-climate-warming-projection-mess-novelty-and-range-shift)
- [References](#references)

## Overview

Presence-only species records — museum specimens, herbarium sheets, and
citizen-science sightings — are the most abundant form of biodiversity
occurrence data, yet their statistical foundations were historically
split between machine-learning maximum entropy (MaxEnt; Phillips et
al. 2006) and spatial point-process statistics (Berman & Turner 1992).
Renner & Warton (2013, *Biometrics* 69:274–281) proved that MaxEnt is
mathematically equivalent to an Inhomogeneous Poisson Point Process
(IPPP) fitted by quadrature.

This tutorial demonstrates three foundational workflows in
`EcologicalDistributionModels.jl`:

1.  **Exact MaxEnt–IPPP equivalence** (`fit_ippp` and `fit_maxent`)
    under both unpenalised and matched L2 regularisation, plus
    quadrature-resolution convergence.
2.  **Presence-only calibration and discrimination** via the Continuous
    Boyce Index (`continuous_boyce_index`; Hirzel et al. 2006) and
    marginal response curves (`response_curve`).
3.  **Climate-warming projection, extrapolation diagnostics, and range
    dynamics** via frozen training feature standardisation
    (`FeatureSpec`), Elith et al. (2010) Multivariate Environmental
    Similarity Surfaces (`mess_surface`), Mahalanobis novelty
    (`mahalanobis_novelty`), Schoener’s $D$ and Warren’s $I$
    (`niche_overlap`), and spatial centroid / AOO / EOO shifts
    (`range_metrics`).

Every number in this illustrative landscape simulation is generated
deterministically with a seeded `Random.Xoshiro` generator.

## Setup

``` julia
using EcologicalDistributionModels
using Distributions: Poisson
using LinearAlgebra: norm
using Plots: Plots, heatmap, plot, plot!, scatter!, hline!, vline!
using Random: Xoshiro
using Statistics: mean, std
using StatsAPI: aic, loglikelihood

# Shared Markdown table and plot-default helpers from vignettes/_common.jl
include(joinpath(@__DIR__, "..", "_common.jl"))
```

## 1. Constructing an environmental landscape and simulating an IPPP

We build a $40 \times 40$ km montane environmental grid
(`EnvironmentalGrid`) with three ecologically meaningful gradients: mean
annual temperature (`temp`, cooling northwards and at high elevation),
annual precipitation (`precip`, increasing west-to-east), and elevation
(`elev`, a central ridge). A coastal mask excludes non-habitat water
cells in the south-west corner.

``` julia
xs = collect(0.5:1.0:39.5)
ys = collect(0.5:1.0:39.5)
ny, nx = length(ys), length(xs)

elev = [400.0 + 1200.0 * exp(-((xs[j] - 22.0)^2 / 140.0 + (ys[i] - 20.0)^2 / 180.0))
        for i in 1:ny, j in 1:nx]
temp = [18.5 - 0.14 * ys[i] - 0.0055 * elev[i, j] for i in 1:ny, j in 1:nx]
precip = [650.0 + 16.0 * xs[j] + 0.12 * elev[i, j] for i in 1:ny, j in 1:nx]

# Exclude south-west water cells from the habitat mask
mask = BitMatrix([xs[j] + ys[i] >= 10.0 for i in 1:ny, j in 1:nx])
grid_now = EnvironmentalGrid(xs, ys, (; temp, precip, elev); mask, crs="EPSG:3857")
grid_now
```

    EnvironmentalGrid (40 x 40 cells, 1555 valid; crs=EPSG:3857)
      extent: x in [0.0, 40.0], y in [0.0, 40.0] (dx=1.0, dy=1.0)
      layers (3): temp, precip, elev

We simulate presence-only records from an exact Inhomogeneous Poisson
Point Process whose true log-intensity peaks near a cool, moderately
moist montane optimum ($\text{temp} \approx
9\,^\circ\text{C}$, $\text{precip} \approx 1050\,\text{mm}$):

$$\log \lambda(s) = \alpha_0 - 0.14\,(\text{temp}(s) - 9.0)^2 - 0.000012\,(\text{precip}(s) - 1050.0)^2.$$

``` julia
quad = background_quadrature(grid_now; layers=[:temp, :precip])
rng = Xoshiro(202601)

log_lambda_true = [-1.4 - 0.14 * (quad.covariates[q, 1] - 9.0)^2 -
                   1.2e-5 * (quad.covariates[q, 2] - 1050.0)^2
                   for q in 1:length(quad.weights)]
lambda_true = exp.(log_lambda_true)

pres_idx = Int[]
for q in eachindex(quad.weights)
    k = rand(rng, Poisson(quad.weights[q] * lambda_true[q]))
    for _ in 1:k
        push!(pres_idx, q)
    end
end
X_pres = quad.covariates[pres_idx, :]
coords_pres = quad.coords[pres_idx, :]
m_pres = size(X_pres, 1)

println("Simulated ", m_pres, " presence-only occurrences across ",
        length(quad.weights), " valid habitat cells (total expected count = ",
        round(sum(quad.weights .* lambda_true); digits=1), ").")
```

    Simulated 131 presence-only occurrences across 1555 valid habitat cells (total expected count = 138.2).

## 2. Exact MaxEnt–IPPP equivalence (Renner & Warton 2013)

Using linear and quadratic features (`classes=[:linear, :quadratic]`,
standardised on the background quadrature via `FeatureSpec`), we fit
both `fit_ippp` and `fit_maxent` on the exact same quadrature grid,
first unpenalised (`lambda = 0`) and then under matched L2
regularisation $\lambda_{\mathrm{IPPP}} = m \lambda_{\mathrm{MaxEnt}}$
with $\lambda_{\mathrm{IPPP}} = 2.0$.

``` julia
ippp_unpen = fit_ippp(X_pres, quad.covariates, quad.weights;
                      classes=[:linear, :quadratic], standardize=true,
                      covariate_names=[:temp, :precip], lambda=0.0)
me_unpen = fit_maxent(X_pres, quad.covariates, quad.weights;
                      classes=[:linear, :quadratic], standardize=true,
                      covariate_names=[:temp, :precip], lambda=0.0)

lam_ippp = 2.0
ippp_pen = fit_ippp(X_pres, quad.covariates, quad.weights;
                    classes=[:linear, :quadratic], standardize=true,
                    covariate_names=[:temp, :precip], lambda=lam_ippp)
me_pen = fit_maxent(X_pres, quad.covariates, quad.weights;
                    classes=[:linear, :quadratic], standardize=true,
                    covariate_names=[:temp, :precip], lambda=lam_ippp / m_pres)

rel_ippp = predict_suitability(ippp_unpen, quad.covariates; type=:relative)
rel_me = predict_suitability(me_unpen, quad.covariates; type=:relative)

eq_rows = [
    ["Unpenalised max abs(beta_IPPP - beta_MaxEnt)",
     maximum(abs.(ippp_unpen.beta .- me_unpen.beta))],
    ["Unpenalised abs(alpha_IPPP - (log m - log Z))",
     abs(ippp_unpen.alpha - (log(m_pres) - me_unpen.log_Z))],
    ["Unpenalised max abs(SE_IPPP(beta) - SE_MaxEnt(beta))",
     maximum(abs.(ippp_unpen.se[2:end] .- me_unpen.se))],
    ["Unpenalised max abs(relative intensity diff)",
     maximum(abs.(rel_ippp .- rel_me))],
    ["Matched L2 (lambda_IPPP = 2) max abs(beta diff)",
     maximum(abs.(ippp_pen.beta .- me_pen.beta))],
    ["Matched L2 max abs(SE diff)",
     maximum(abs.(ippp_pen.se[2:end] .- me_pen.se))],
]
md_table(["Equivalence identity (Renner & Warton 2013)", "Max absolute discrepancy"],
         eq_rows; digits=4)
```

| Equivalence identity (Renner & Warton 2013) | Max absolute discrepancy |
|:---|---:|
| Unpenalised max abs(beta*IPPP - beta*MaxEnt) | 1.7e-12 |
| Unpenalised abs(alpha_IPPP - (log m - log Z)) | 2.2e-13 |
| Unpenalised max abs(SE*IPPP(beta) - SE*MaxEnt(beta)) | 9.5e-13 |
| Unpenalised max abs(relative intensity diff) | 2.9e-13 |
| Matched L2 (lambda_IPPP = 2) max abs(beta diff) | 7.1e-14 |
| Matched L2 max abs(SE diff) | 3.4e-15 |

Every feature coefficient, profile-likelihood Fisher standard error,
intercept identity, and relative intensity agrees to numerical
optimisation precision ($\approx 10^{-10}$–$10^{-11}$).

``` julia
coef_rows = [[String(ippp_unpen.param_names[j]), ippp_unpen.coef[j], ippp_unpen.se[j],
              j == 1 ? log(m_pres) - me_unpen.log_Z : me_unpen.beta[j - 1],
              j == 1 ? "-" : me_unpen.se[j - 1]]
             for j in eachindex(ippp_unpen.coef)]
md_table(["Parameter", "IPPP est.", "IPPP SE", "MaxEnt est.", "MaxEnt SE"], coef_rows;
         digits=4)
```

| Parameter | IPPP est. | IPPP SE | MaxEnt est. | MaxEnt SE |
|:----------|----------:|--------:|------------:|----------:|
| intercept |   -3.7291 |  0.3069 |     -3.7291 |        \- |
| temp      |    6.2895 |   1.701 |      6.2895 |     1.701 |
| precip    |     3.957 |  1.9896 |       3.957 |    1.9896 |
| temp_sq   |   -8.3916 |  2.0741 |     -8.3916 |    2.0741 |
| precip_sq |   -3.9191 |  1.9213 |     -3.9191 |    1.9213 |

### Quadrature-resolution convergence

Renner & Warton (2013) emphasise choosing quadrature spacing fine enough
that the log-likelihood and parameter estimates stabilise. Coarsening
`grid_now` by factors 4, 2, and 1 (using `coarsen_grid`) demonstrates
rapid convergence of the Berman–Turner quadrature approximation.

``` julia
conv_rows = Any[]
for f in (4, 2, 1)
    g_f = coarsen_grid(grid_now, f)
    q_f = background_quadrature(g_f; layers=[:temp, :precip])
    m_f = fit_ippp(X_pres, q_f.covariates, q_f.weights;
                   classes=[:linear, :quadratic], standardize=false,
                   covariate_names=[:temp, :precip], lambda=0.0)
    push!(conv_rows,
          ["$(f) x $(f) km (Q = $(length(q_f.weights)))", m_f.loglik, m_f.beta[1],
           m_f.beta[3], m_f.aic])
end
md_table(["Quadrature grid", "Log-likelihood", "beta(temp)", "beta(temp^2)", "AIC"],
         conv_rows; digits=4)
```

| Quadrature grid     | Log-likelihood | beta(temp) | beta(temp^2) |      AIC |
|:--------------------|---------------:|-----------:|-------------:|---------:|
| 4 x 4 km (Q = 99)   |      -388.7369 |     2.5874 |      -0.1496 | 787.4738 |
| 2 x 2 km (Q = 390)  |      -388.1242 |     2.7203 |      -0.1561 | 786.2484 |
| 1 x 1 km (Q = 1555) |      -387.9585 |      2.752 |      -0.1576 |  785.917 |

## 3. Presence-only calibration: Continuous Boyce Index and response curves

Because presence-only data lack true absences, we evaluate calibration
with the Continuous Boyce Index (`continuous_boyce_index`; Hirzel et
al. 2006), measuring the Spearman rank correlation between predicted
habitat suitability and the predicted-to-expected (P/E) ratio across
moving windows.

``` julia
sp_now = spatial_predict(me_unpen, grid_now; type=:cloglog)
bg_suit = filter(isfinite, vec(sp_now.values))
obs_suit = predict_suitability(me_unpen, X_pres; type=:cloglog)
cbi = continuous_boyce_index(bg_suit, obs_suit; n_steps=100, rm_duplicate=true)

rc_temp = response_curve(me_unpen, quad.covariates, :temp; n_grid=80)
rc_prec = response_curve(me_unpen, quad.covariates, :precip; n_grid=80)

println("Continuous Boyce Index (CBI) = ", round(cbi.cbi; digits=3),
        " across ", cbi.n_windows, " moving windows.")
```

    Continuous Boyce Index (CBI) = 0.893 across 97 moving windows.

![](01_ippp_maxent_equivalence_files/figure-commonmark/cell-9-output-1.png)

The P/E curve rises monotonically above 1 in high-suitability habitat
(high positive CBI), and the marginal thermal response curve recovers
the $9\,^\circ\text{C}$ montane optimum cleanly.

## 4. Climate-warming projection, MESS novelty, and range shift

Now we project the fitted model onto a $+3.5\,^\circ\text{C}$ warming
and $-10\%$ drying scenario. Because `FeatureSpec` freezes the baseline
training means and standard deviations,
`spatial_predict(me_unpen, grid_warm)` projects directly onto the future
grid using the baseline standardisation without re-centring the future
covariates.

We pair every future projection with two extrapolation diagnostics:

- **MESS (`mess_surface`; Elith et al. 2010)**: negative values mark
  cells outside the baseline environmental envelope, and
  `most_dissimilar` identifies the driving variable.
- **Mahalanobis novelty (`mahalanobis_novelty`)**: captures multivariate
  correlation breaks even when univariate ranges still overlap.

``` julia
grid_warm = EnvironmentalGrid(xs, ys,
                              (; temp=temp .+ 3.5, precip=precip .* 0.90, elev=elev);
                              mask, crs="EPSG:3857")
sp_warm = spatial_predict(me_unpen, grid_warm; type=:cloglog)

mess_res = mess_surface(grid_now, grid_warm; layers=[:temp, :precip])
mahal_res = mahalanobis_novelty(grid_now, grid_warm; layers=[:temp, :precip])
rm = range_metrics(sp_now, sp_warm; threshold=0.5)

shift_rows = [
    ["Baseline centroid (x, y) km",
     "($(round(rm.current.centroid[1]; digits=2)), $(round(rm.current.centroid[2]; digits=2)))"],
    ["Warming centroid (x, y) km",
     "($(round(rm.future.centroid[1]; digits=2)), $(round(rm.future.centroid[2]; digits=2)))"],
    ["Centroid shift distance (km)", round(rm.centroid_shift_distance; digits=2)],
    ["Centroid shift bearing (deg clockwise from N)", round(rm.centroid_shift_bearing; digits=1)],
    ["Baseline AOO / Warming AOO (km^2, thr=0.5)",
     "$(round(rm.current.aoo; digits=1)) / $(round(rm.future.aoo; digits=1))"],
    ["Baseline EOO / Warming EOO (km^2)",
     "$(round(rm.current.eoo; digits=1)) / $(round(rm.future.eoo; digits=1))"],
    ["Gained / Lost / Stable area (km^2)",
     "$(round(rm.gained_area; digits=1)) / $(round(rm.lost_area; digits=1)) / $(round(rm.stable_area; digits=1))"],
    ["Schoener's D / Warren's I",
     "$(round(rm.overlap.D; digits=3)) / $(round(rm.overlap.I; digits=3))"],
    ["Novel climate fraction (MESS < 0)", round(mess_res.fraction_novel; digits=3)],
    ["Minimum MESS / Max Mahalanobis d",
     "$(round(minimum(filter(isfinite, vec(mess_res.mess))); digits=1)) / $(round(maximum(filter(isfinite, vec(mahal_res.distance))); digits=2))"],
]
md_table(["Climate-shift and extrapolation metric", "Value"], shift_rows; digits=3)
```

| Climate-shift and extrapolation metric        |              Value |
|:----------------------------------------------|-------------------:|
| Baseline centroid (x, y) km                   |      (21.1, 26.18) |
| Warming centroid (x, y) km                    |     (22.18, 23.84) |
| Centroid shift distance (km)                  |               2.57 |
| Centroid shift bearing (deg clockwise from N) |              155.4 |
| Baseline AOO / Warming AOO (km^2, thr=0.5)    |       623.0 / 74.0 |
| Baseline EOO / Warming EOO (km^2)             |       605.0 / 61.0 |
| Gained / Lost / Stable area (km^2)            | 0.0 / 549.0 / 74.0 |
| Schoener’s D / Warren’s I                     |      0.488 / 0.802 |
| Novel climate fraction (MESS \< 0)            |              0.358 |
| Minimum MESS / Max Mahalanobis d              |       -37.4 / 3.86 |

![](01_ippp_maxent_equivalence_files/figure-commonmark/cell-11-output-1.png)

Under $+3.5\,^\circ\text{C}$ warming, the species’ suitable range
contracts sharply upslope onto the cool central montane peak near
$(22, 20)$ km (reducing AOO from $623\,\text{km}^2$ to
$74\,\text{km}^2$), while $35.8\%$ of the landscape — primarily the
southern lowlands — enters negative-MESS novel thermal space
(`most_dissimilar == :temp`) where statistical extrapolation must be
interpreted with caution.

## References

- Berman, M. & Turner, T. R. (1992). Approximating point process
  likelihoods with GLIM. *Journal of the Royal Statistical Society:
  Series C* 41(1):31–38.
- Elith, J., Kearney, M. & Phillips, S. (2010). The art of modelling
  range-shifting species. *Methods in Ecology and Evolution*
  1(4):330–342.
- Hirzel, A. H., Le Lay, G., Helfer, V., Randin, C. & Guisan, A. (2006).
  Evaluating the ability of habitat suitability models to predict
  species presences. *Ecological Modelling* 199(2):142–152.
- Phillips, S. J., Anderson, R. P. & Schapire, R. E. (2006). Maximum
  entropy modeling of species geographic distributions. *Ecological
  Modelling* 190(3–4):231–259.
- Phillips, S. J., Anderson, R. P., Dudík, M., Schapire, R. E. &
  Blair, M. E. (2017). Opening the black box: an open-source release of
  Maxent. *Ecography* 40(7):887–893.
- Renner, I. W. & Warton, D. I. (2013). Equivalence of MAXENT and
  Poisson point process models for species distribution modeling in
  ecology. *Biometrics* 69(1):274–281.
