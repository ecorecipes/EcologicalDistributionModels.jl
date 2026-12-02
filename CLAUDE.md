# EcologicalDistributionModels.jl

Statistical species distribution modelling (SDM), point-process MaxEnt equivalence,
integrated presence-only/presence–absence models, detection-corrected occupancy SDMs,
joint species distribution models (GLLVMs), spatial/environmental block cross-validation,
climate novelty surfaces (MESS, Mahalanobis), range dynamics, and decision-analysis
bridges for the `ecorecipes` Julia ecosystem.

## Invariants that must not be broken

- **Strictly Catlab-free core (ADR 0009):** zero `Catlab`, `GATlab`, or `ACSets` in
  `[deps]`, `[weakdeps]`, `[extras]`, `docs/`, or `vignettes/`. Never define or export
  `compose`, `otimes`, `id`, `mcopy`, `delete`, `braid`, `dom`, `codom`, `regret`, or
  `regrets` (`test/test_docstrings.jl` enforces this).
- **Zero `Core.Box` in any package method:** use top-level callable structs for
  optimisation objectives instead of closures writing to captured variables
  (`test/test_docstrings.jl` enforces this).
- **Zero precompilation method overwrites:** extension stubs (`fit_gam_sdm`, `fit_bart_sdm`,
  `spatial_outcome_table`, `sdm_decision_problem`, `from_raster_stack`, `to_raster_stack`)
  dispatch via `Base.get_extension(EcologicalDistributionModels, ...)` and throw
  `MissingSDMExtensionError` when unloaded.
- **Exact Renner & Warton (2013) MaxEnt–IPPP equivalence:** under matched penalty scaling
  `lambda_ippp = m * lambda_maxent`, `fit_ippp` and `fit_maxent` produce identical feature
  coefficients, relative intensity surfaces, and profile-likelihood Fisher standard errors.
- **Immutable grids and frozen training transforms:** `EnvironmentalGrid` implements
  presheaf identity and composition laws under `restrict_grid`; `FeatureSpec` freezes
  training standardisation and hinge knots for climate projection.
- **GPL boundary for cross-language validation:** R packages (`maxnet`, `dismo`, `ecospat`,
  `pROC`, `PresenceAbsence`, `gllvm`, `mgcv`) are validated strictly by comparing public
  numerical outputs through provenance-stamped JSON fixtures in
  `test/fixtures/validation/`. Never copy or translate GPL source code.
- **No `Manifest.toml` files committed** (in root, `docs/`, or `vignettes/`).

## Commands

```sh
julia +1.13 --project -e 'using Pkg; Pkg.instantiate(); Pkg.test()'
julia +1.13 --project=docs docs/make.jl --no-deploy
julia +1.13 scripts/render_vignettes.jl
julia +1.13 scripts/sync_vignettes.jl [--check]
Rscript validation/sdm_reference.R
../DecisionAnalysis.jl/validation/.venv/bin/python validation/scipy_sdm_reference.py
```

## Style

`Runic.jl` (`julia --project=@runic -m Runic --inplace .`); `snake_case` functions,
`CamelCase` types, leading underscore for internals; British spelling in prose and American
in identifiers; no emojis; typed exceptions under `DistributionModelError`; seeded
`Random.Xoshiro` everywhere.
