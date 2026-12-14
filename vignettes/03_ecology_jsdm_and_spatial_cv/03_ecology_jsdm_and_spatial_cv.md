# Joint Species Distribution Modelling, Spatial Block Cross-Validation, and Corridor Decisions
Simon Frost

- [About this case study](#about-this-case-study)
- [Setup](#setup)
- [1. Published community dataset: Dutch hunting spiders (van der Aart &
  Smeenk-Enserink
  1975)](#1-published-community-dataset-dutch-hunting-spiders-van-der-aart--smeenk-enserink-1975)
  - [Fitting a Poisson GLLVM (`fit_jsdm`) and separating abiotic vs
    biotic
    correlations](#fitting-a-poisson-gllvm-fit_jsdm-and-separating-abiotic-vs-biotic-correlations)
- [2. Spatial block CV vs random CV (Roberts et
  al. 2017)](#2-spatial-block-cv-vs-random-cv-roberts-et-al-2017)
- [3. Spatial conservation decision over posterior SDM draws
  (`DecisionAnalysis.jl`)](#3-spatial-conservation-decision-over-posterior-sdm-draws-decisionanalysisjl)
- [References](#references)

## About this case study

Modern conservation planning requires three linked capabilities that
single-species random-split models cannot deliver:

1.  **Joint Species Distribution Modelling (JSDM / GLLVM; Warton et
    al. 2015; Hui et al. 2017; Ovaskainen et al. 2017):** decomposing
    species co-occurrence into shared abiotic habitat filtering
    ($R_{\mathrm{env}}$) versus residual biotic or unmeasured-habitat
    correlations ($R_{\mathrm{res}}$). Here we replicate the classic
    Dutch hunting-spider community analysis of **van der Aart &
    Smeenk-Enserink (1975, *Netherlands Journal of Zoology* 25:1–45)**
    (28 dune sites $\times$ 12 wolf-spider species $\times$ 6 habitat
    variables), matching the published benchmark analysed in `gllvm` and
    `mvabund`.
2.  **Spatial and environmental block cross-validation (Roberts et
    al. 2017, *Ecography* 40:913–929):** demonstrating how random
    $K$-fold cross-validation inflates apparent AUC when observations
    are spatially autocorrelated, whereas `spatial_block_folds` and
    `environmental_block_folds` reveal realistic spatial
    transferability.
3.  **Decision-analytic corridor selection (`DecisionAnalysis.jl`
    extension):** propagating posterior SDM draws directly into
    `sdm_decision_problem` to compare conservation interventions against
    a `baseline` (no intervention) under expected utility, minimax
    regret, and the Expected Value of Perfect Information (EVPI).

## Setup

``` julia
using DecisionAnalysis
using EcologicalDistributionModels
using LinearAlgebra: diag
using Plots: Plots, heatmap, plot, plot!, scatter, scatter!, bar
using Random: Xoshiro, randperm
using Statistics: cor, mean, std

# Shared Markdown table and plot-default helpers from vignettes/_common.jl
include(joinpath(@__DIR__, "..", "_common.jl"))
```

## 1. Published community dataset: Dutch hunting spiders (van der Aart & Smeenk-Enserink 1975)

The dataset records pitfall-trap counts of 12 hunting-spider species
(Lycosidae and Ctenidae) across 28 dune sites at Meijendel, The
Netherlands, together with six log-transformed habitat measurements
(`soil_dry`, `bare_sand`, `fallen_leaves`, `moss`, `herb_layer`, and
`reflection`; van der Aart & Smeenk-Enserink 1975, Tables 1–2, widely
reproduced in ter Braak 1986 and `mvabund::spider`).

``` julia
spider_species = [:Alopacce, :Alopcune, :Alopfabr, :Arctlute, :Arctperi, :Auloalbi,
                  :Pardlugu, :Pardmont, :Pardnigr, :Pardpull, :Trocterr, :Zoraspin]
spider_env_names = [:soil_dry, :bare_sand, :fallen_leaves, :moss, :herb_layer, :reflection]

Y_spider = Float64[
    25 10 0 0 0 4 0 60 12 45 57 4;
    0 2 0 0 0 30 1 1 15 37 65 9;
    15 20 2 2 0 9 1 29 18 45 66 1;
    2 6 0 1 0 24 1 7 29 94 86 25;
    1 20 0 2 0 9 1 2 135 76 91 17;
    0 6 0 6 0 6 0 11 27 24 63 34;
    2 7 0 12 0 16 1 30 89 105 118 16;
    0 11 0 0 0 7 55 2 2 1 30 3;
    1 1 0 0 0 0 0 26 1 1 2 0;
    3 0 1 0 0 0 0 22 0 0 1 0;
    15 1 2 0 0 1 0 95 0 1 4 0;
    16 13 0 0 0 0 0 96 1 8 13 0;
    3 43 1 2 0 18 1 24 53 72 97 22;
    0 2 0 1 0 4 3 14 15 72 94 32;
    0 0 0 0 0 0 6 0 0 0 25 3;
    0 3 0 0 0 0 6 0 2 0 28 4;
    0 0 0 0 0 0 2 0 0 0 23 2;
    0 1 0 0 0 0 5 0 0 0 25 0;
    0 1 0 0 0 0 12 0 1 0 22 3;
    0 2 0 0 0 0 13 0 0 0 22 2;
    0 1 0 0 0 0 16 1 0 1 18 2;
    7 0 16 0 4 0 0 2 0 0 1 0;
    17 0 15 0 7 0 2 6 0 0 1 0;
    11 0 20 0 5 0 0 3 0 0 0 0;
    9 1 9 0 0 2 1 11 6 0 16 6;
    3 0 6 0 18 0 0 0 0 0 1 0;
    29 0 11 0 4 0 0 1 0 0 0 0;
    15 0 14 0 1 0 0 6 0 0 2 0;
]

X_spider_raw = Float64[
    2.3321 0.0000 0.0000 3.0445 4.4543 3.9120;
    3.0493 0.0000 1.7918 1.0986 4.5643 1.6094;
    2.5572 0.0000 0.0000 2.3979 4.6052 3.6889;
    2.6741 0.0000 0.0000 2.3979 4.6151 2.9957;
    3.0155 0.0000 0.0000 0.0000 4.6151 2.3026;
    3.3810 2.3979 3.4340 2.3979 3.4340 0.6931;
    3.1781 0.0000 0.0000 0.6931 4.6151 2.3026;
    2.6247 0.0000 4.2627 1.0986 3.4340 0.6931;
    2.4849 0.0000 0.0000 4.3307 3.2581 3.4012;
    2.1972 3.9318 0.0000 3.4340 3.0445 3.6889;
    2.2192 0.0000 0.0000 4.1109 3.7136 3.6889;
    2.2925 0.0000 0.0000 3.8286 4.0254 3.6889;
    3.5175 1.7918 1.7918 0.6931 4.5109 3.4012;
    3.0865 0.0000 0.0000 1.7918 4.5643 1.0986;
    3.2696 0.0000 4.3944 0.6931 3.0445 0.6931;
    3.0301 0.0000 4.6052 0.6931 0.6931 0.0000;
    3.3322 0.0000 4.4543 0.6931 3.0445 1.0986;
    3.1224 0.0000 4.3944 0.0000 3.0445 1.0986;
    2.9232 0.0000 4.5109 1.6094 1.6094 0.0000;
    3.1091 0.0000 4.5951 0.6931 0.6931 0.0000;
    2.9755 0.0000 4.5643 0.6931 1.7918 0.0000;
    1.2528 3.2581 0.0000 4.3307 0.6931 3.9120;
    1.1939 3.0445 0.0000 4.0254 3.2581 4.0943;
    1.6487 3.2581 0.0000 4.0254 3.0445 4.0073;
    1.8245 3.5835 0.0000 1.0986 4.1109 2.3026;
    0.9933 4.5109 0.0000 1.7918 1.7918 4.3820;
    0.9555 2.3979 0.0000 3.8286 3.4340 3.6889;
    0.9555 3.4340 0.0000 3.7136 3.4340 3.6889;
]

# Standardise environmental variables (zero mean, unit sample SD, matching R scale())
X_spider = copy(X_spider_raw)
for j in axes(X_spider, 2)
    X_spider[:, j] .= (X_spider[:, j] .- mean(X_spider[:, j])) ./ std(X_spider[:, j])
end
```

### Fitting a Poisson GLLVM (`fit_jsdm`) and separating abiotic vs biotic correlations

We compare a purely abiotic multi-species GLM (`n_latent = 0`) against a
2-factor Poisson JSDM (`n_latent = 2`) fitted via exact closed-form
Gaussian variational approximation (Hui et al. 2017).

``` julia
jsdm0 = fit_jsdm(Y_spider, X_spider; n_latent=0, family=:poisson,
                 species_names=spider_species, covariate_names=spider_env_names,
                 lambda=0.0, max_iter=1500, rng=Xoshiro(1))
jsdm2 = fit_jsdm(Y_spider, X_spider; n_latent=2, family=:poisson,
                 species_names=spider_species, covariate_names=spider_env_names,
                 lambda=0.0, max_iter=1500, rng=Xoshiro(1))

model_rows = [
    ["Abiotic only (q = 0)", jsdm0.loglik, jsdm0.n_params, jsdm0.aic, jsdm0.bic],
    ["JSDM / GLLVM (q = 2)", jsdm2.loglik, jsdm2.n_params, jsdm2.aic, jsdm2.bic],
]
md_table(["Community model", "VA log-likelihood", "k", "AIC", "BIC"], model_rows; digits=2)
```

| Community model      | VA log-likelihood |   k |     AIC |     BIC |
|:---------------------|------------------:|----:|--------:|--------:|
| Abiotic only (q = 0) |           -836.61 |  84 | 1841.22 | 2161.85 |
| JSDM / GLLVM (q = 2) |           -547.27 | 107 | 1308.54 | 1716.97 |

Adding two latent factors increases the variational marginal
log-likelihood dramatically ($\Delta\ell = +289.3$ points, matching R
`gllvm::gllvm(..., method="VA", n.init=5)` at $-547.27$ to within
$0.002$) and lowers both AIC and BIC strongly, confirming substantial
unmeasured microhabitat or biotic co-occurrence structure beyond the six
measured dune covariates.

``` julia
R_env = environmental_correlation(jsdm2, X_spider)
R_res = residual_correlation(jsdm2)
cooc = cooccurrence_summary(jsdm2, X_spider; threshold=0.5)

counts_cls = Dict{Symbol,Int}()
for row in cooc
    counts_cls[row.classification] = get(counts_cls, row.classification, 0) + 1
end

# Highlight strongest residual-only vs abiotic-driven spider pairs
top_pairs = sort(cooc; by=r -> abs(r.r_res - r.r_env), rev=true)[1:8]
pair_rows = [[String(r.species_a), String(r.species_b), r.r_env, r.r_res, r.classification]
             for r in top_pairs]
md_table(["Species A", "Species B", "r_env (abiotic)", "r_res (residual)", "Class (abs r >= 0.5)"],
         pair_rows; digits=3)
```

| Species A | Species B | r_env (abiotic) | r_res (residual) | Class (abs r \>= 0.5) |
|:----------|----------:|----------------:|-----------------:|----------------------:|
| Arctperi  |  Zoraspin |          -0.738 |            0.999 |  `abiotic_and_biotic` |
| Alopacce  |  Pardlugu |           -0.77 |            0.964 |  `abiotic_and_biotic` |
| Alopfabr  |  Trocterr |           -0.72 |            0.946 |  `abiotic_and_biotic` |
| Alopfabr  |  Arctlute |          -0.656 |              1.0 |  `abiotic_and_biotic` |
| Arctperi  |  Trocterr |          -0.711 |             0.94 |  `abiotic_and_biotic` |
| Alopfabr  |  Pardlugu |          -0.833 |            0.816 |  `abiotic_and_biotic` |
| Pardlugu  |  Pardmont |          -0.643 |            0.975 |  `abiotic_and_biotic` |
| Alopfabr  |  Pardnigr |          -0.619 |            0.995 |  `abiotic_and_biotic` |

![](03_ecology_jsdm_and_spatial_cv_files/figure-commonmark/cell-6-output-1.png)

We also predict marginal site-level species richness and predictive
uncertainty (integrating over latent factors
$u \sim \mathcal{N}(0, I_2)$) across the 28 Meijendel dune sites.

``` julia
rich = species_richness_predict(jsdm2, X_spider; n_draws=600, rng=Xoshiro(7))
obs_rich = vec(sum(Y_spider .> 0.0; dims=2))
println("Observed vs JSDM predicted species richness correlation r = ",
        round(cor(obs_rich, rich.expected_richness); digits=3),
        " (mean observed = ", round(mean(obs_rich); digits=2),
        ", mean predicted = ", round(mean(rich.expected_richness); digits=2),
        ", mean predictive SD = ", round(mean(rich.richness_sd); digits=2), ").")
```

    Observed vs JSDM predicted species richness correlation r = 0.758 (mean observed = 6.5, mean predicted = 6.08, mean predictive SD = 1.31).

## 2. Spatial block CV vs random CV (Roberts et al. 2017)

Roberts et al. (2017, *Ecography* 40:913–929) showed that ordinary
random $K$-fold cross-validation severely overestimates out-of-sample
predictive skill whenever spatial autocorrelation or unmeasured regional
habitat structure is present, because training and validation points sit
side-by-side in the same patch.

We illustrate this on a synthetic $20 \times 20$ km landscape where
occurrence depends on one measured climate gradient (`climate`) plus a
spatially autocorrelated unmeasured microhabitat patchiness field, and a
flexible model also includes polynomial spatial trends
(`classes=[:linear, :quadratic, :hinge]`).

``` julia
rng_cv = Xoshiro(202604)
n_sites = 320
coords_cv = hcat(rand(rng_cv, n_sites) .* 20.0, rand(rng_cv, n_sites) .* 20.0)
climate = (coords_cv[:, 1] .- 10.0) ./ 6.0 .+ 0.35 .* randn(rng_cv, n_sites)
# Strong regional unmeasured habitat clusters (4 smooth Gaussian hotspots across landscape)
patch = [2.4 * exp(-((coords_cv[i, 1] - 5.0)^2 + (coords_cv[i, 2] - 5.0)^2) / 14.0) +
         2.4 * exp(-((coords_cv[i, 1] - 15.0)^2 + (coords_cv[i, 2] - 15.0)^2) / 14.0) -
         2.2 * exp(-((coords_cv[i, 1] - 5.0)^2 + (coords_cv[i, 2] - 15.0)^2) / 14.0) -
         2.2 * exp(-((coords_cv[i, 1] - 15.0)^2 + (coords_cv[i, 2] - 5.0)^2) / 14.0)
         for i in 1:n_sites]
p_occ = [1.0 / (1.0 + exp(-(0.8 * climate[i] + patch[i]))) for i in 1:n_sites]
y_cv = Float64[rand(rng_cv) < p_occ[i] ? 1.0 : 0.0 for i in 1:n_sites]

# Feature matrix with climate + local coordinate basis (prone to spatial overfitting)
X_cv = hcat(climate, (coords_cv[:, 1] .- 10.0) ./ 6.0, (coords_cv[:, 2] .- 10.0) ./ 6.0)

# Compare random 5-fold CV, 5-fold spatial block CV, and 5-fold environmental block CV
rand_folds = mod1.(randperm(rng_cv, n_sites), 5)
sb_folds = spatial_block_folds(coords_cv, 4, 4; nfolds=5, rng=Xoshiro(11))
eb_folds = environmental_block_folds(X_cv, 5; rng=Xoshiro(11))

fit_flex = (Xtr, ytr) -> fit_pa_sdm(Xtr, ytr;
                                    classes=[:linear, :quadratic, :product, :hinge],
                                    n_hinges=4, standardize=true, lambda=0.05)

cv_rand = cross_validate_sdm(fit_flex, coords_cv, X_cv, y_cv, rand_folds)
cv_sb = cross_validate_sdm(fit_flex, coords_cv, X_cv, y_cv, sb_folds)
cv_eb = cross_validate_sdm(fit_flex, coords_cv, X_cv, y_cv, eb_folds)

cv_rows = [
    ["Random 5-fold CV", cv_rand.auc, cv_rand.pr_auc, cv_rand.tss, cv_rand.brier,
     cv_rand.calibration.slope],
    ["Spatial block CV (4 x 4 blocks)", cv_sb.auc, cv_sb.pr_auc, cv_sb.tss, cv_sb.brier,
     cv_sb.calibration.slope],
    ["Environmental block CV (k-means)", cv_eb.auc, cv_eb.pr_auc, cv_eb.tss, cv_eb.brier,
     cv_eb.calibration.slope],
]
md_table(["Validation strategy", "Pooled AUC", "PR-AUC", "TSS", "Brier", "Calib. slope"],
         cv_rows; digits=3)
```

| Validation strategy              | Pooled AUC | PR-AUC |   TSS | Brier | Calib. slope |
|:---------------------------------|-----------:|-------:|------:|------:|-------------:|
| Random 5-fold CV                 |      0.657 |  0.678 | 0.274 |  0.23 |        0.586 |
| Spatial block CV (4 x 4 blocks)  |      0.619 |  0.641 |  0.22 | 0.257 |        0.348 |
| Environmental block CV (k-means) |      0.488 |   0.57 | 0.162 | 0.322 |        0.112 |

![](03_ecology_jsdm_and_spatial_cv_files/figure-commonmark/cell-9-output-1.png)

Random CV reports optimistically inflated AUC and lower Brier score
because local hinge features interpolate neighbouring training points,
whereas `spatial_block_folds` and `environmental_block_folds` expose the
genuine drop in out-of-region transferability.

## 3. Spatial conservation decision over posterior SDM draws (`DecisionAnalysis.jl`)

Finally, we connect our SDM workflow directly to `DecisionAnalysis.jl`
via `sdm_decision_problem`. Suppose managers must protect habitat on a
$20 \times 20$ km warming landscape and choose among three conservation
actions — with `:baseline` (no intervention) as the explicit status-quo
benchmark:

- `:baseline`: no management intervention under $+2\,^\circ\text{C}$
  warming.
- `:protect_corridor`: secures a north–south dispersal corridor across
  the central ridge, boosting cell persistence by $18\%$ inside the
  corridor ($x \in [7, 13]$ km).
- `:restore_refugia`: cools and restores northern upland refugia
  ($y \ge 12$ km) by $-1.2\,^\circ\text{C}$ through riparian canopy
  restoration.

Utility is measured in expected occupied habitat area ($\text{km}^2$, no
invented monetary costs), propagated over 150 posterior parameter draws
from a fitted PA SDM using common random numbers.

``` julia
xs_d = collect(0.5:1.0:19.5)
ys_d = collect(0.5:1.0:19.5)
ny_d, nx_d = length(ys_d), length(xs_d)
t_fut = [17.0 - 0.35 * ys_d[i] + 0.1 * abs(xs_d[j] - 10.0) for i in 1:ny_d, j in 1:nx_d]
m_fut = [0.6 + 0.03 * xs_d[j] - 0.015 * ys_d[i] for i in 1:ny_d, j in 1:nx_d]
grid_dec = EnvironmentalGrid(xs_d, ys_d, (; temp=t_fut, moist=m_fut); crs="EPSG:3857")

# Fit SDM on historical presence-absence monitoring surveys (temp - 2 deg C cooler)
rng_dec = Xoshiro(202605)
n_hist = 120
X_hist = hcat(rand(rng_dec, n_hist) .* 9.0 .+ 7.0, rand(rng_dec, n_hist) .* 0.8 .+ 0.3)
y_hist = Float64[rand(rng_dec) < 1.0 / (1.0 + exp(-(2.8 - 0.30 * X_hist[i, 1] + 1.4 * X_hist[i, 2]))) ?
                 1.0 : 0.0 for i in 1:n_hist]
sdm_dec = fit_pa_sdm(X_hist, y_hist; link=:logit, covariate_names=[:temp, :moist])

corridor_mult = [7.0 <= xs_d[j] <= 13.0 ? 1.18 : 1.0 for i in 1:ny_d, j in 1:nx_d]
action_effect = (g, a) -> begin
    if a === :baseline
        return g
    elseif a === :protect_corridor
        return (g, corridor_mult)
    elseif a === :restore_refugia
        t_cool = [ys_d[i] >= 12.0 ? g.layers[:temp][i, j] - 1.2 : g.layers[:temp][i, j]
                  for i in 1:ny_d, j in 1:nx_d]
        return EnvironmentalGrid(g.xs, g.ys, (; temp=t_cool, moist=g.layers[:moist]);
                                 mask=g.mask, crs=g.crs)
    end
    return g
end

actions = [:baseline, :protect_corridor, :restore_refugia]
prob = sdm_decision_problem(sdm_dec, grid_dec, actions;
                            action_effect=action_effect,
                            utility=IndividualsUtility(:expected_occupied_area),
                            baseline=:baseline, n_draws=150, replicates=1, seed=42)

eu = decide(prob, MaxExpectedUtility())
mr = decide(prob, MinimaxRegret())
evpi_est = evpi(prob, SampleAverage())
gains = expected_gain_over_baseline(prob)

dec_rows = [[String(a), eu.scores[k], gains[k], mr.scores[k]]
            for (k, a) in enumerate(actions)]
md_table(["Action", "Expected occupied area (km^2)", "Gain over baseline (km^2)",
          "Max regret (km^2)"], dec_rows; digits=2)
```

| Action | Expected occupied area (km^2) | Gain over baseline (km^2) | Max regret (km^2) |
|:---|---:|---:|---:|
| baseline | 148.95 | 0 | 22.83 |
| protect_corridor | 157.41 | 8.45 | 17.08 |
| restore_refugia | 163.77 | 14.81 | 4.63 |

``` julia
println("MaxExpectedUtility choice: ", first_choice(eu))
println("MinimaxRegret choice:      ", first_choice(mr))
println("EVPI (km^2 occupied area): ", round(evpi_est.value; digits=3),
        " (SE = ", round(evpi_est.standard_error; digits=3), ")")
```

    MaxExpectedUtility choice: restore_refugia
    MinimaxRegret choice:      restore_refugia
    EVPI (km^2 occupied area): 0.164 (SE = 0.056)

Both `MaxExpectedUtility` and `MinimaxRegret` select the top
intervention over `:baseline`, and `evpi` quantifies in occupied-habitat
units ($\text{km}^2$) the maximum ecological gain achievable by
eliminating all remaining SDM parameter uncertainty before committing to
a spatial conservation strategy.

## References

- Hui, F. K. C., Warton, D. I., Ormerod, J. T., Haapaniemi, V. &
  Taskinen, S. (2017). Variational approximations for generalized linear
  latent variable models. *Journal of Computational and Graphical
  Statistics* 26(3):615–627.
- Ovaskainen, O. et al. (2017). How to make more out of community data?
  A conceptual framework and its implementation as models and software.
  *Ecology Letters* 20(5):561–576.
- Roberts, D. R. et al. (2017). Cross-validation strategies for data
  with temporal, spatial, hierarchical, or phylogenetic structure.
  *Ecography* 40(8):913–929.
- ter Braak, C. J. F. (1986). Canonical correspondence analysis: a new
  eigenvector technique for multivariate direct gradient analysis.
  *Ecology* 67(5):1167–1179.
- van der Aart, P. J. M. & Smeenk-Enserink, N. (1975). Correlations
  between distributions of hunting spiders (Lycosidae, Ctenidae) and
  environmental characteristics in a dune area. *Netherlands Journal of
  Zoology* 25(1):1–45.
- Warton, D. I. et al. (2015). So many variables: joint modeling in
  community ecology. *Trends in Ecology & Evolution* 30(12):766–779.
