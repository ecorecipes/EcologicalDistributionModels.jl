# Category-Theoretic Blueprint (`CategoricalDistributionModels.jl`)

Following `ecorecipes` Architecture Decision Record 0009 (ADR 0009),
`EcologicalDistributionModels.jl` keeps its core strictly free of `Catlab`, `GATlab`, and
`ACSets`, and reserves all generic categorical names (`compose`, `otimes`, `id`, `mcopy`,
`delete`, `braid`, `dom`, `codom`). At the same time, its core data structures and
mathematical invariants are designed so that a lightweight companion package
`CategoricalDistributionModels.jl` can lift them functorially without duplicating any
statistical likelihood or spatial algorithm.

## 1. Presheaf and sheaf structure of `EnvironmentalGrid`

Let ``\mathcal{O}(D)`` be the poset category of rectangular sub-domains ``U \subseteq D``
ordered by inclusion ``\iota : U \hookrightarrow V``. An [`EnvironmentalGrid`](@ref) with
covariate bundle ``E`` defines a **presheaf** (in fact, a discrete sheaf on cell centres)

```math
\mathcal{E} : \mathcal{O}(D)^{\mathrm{op}} \longrightarrow \mathbf{Set},
\qquad
\mathcal{E}(V) = \{\text{covariate fields } V \to \mathbb{R}^p \text{ on unmasked cells}\},
```

whose contravariant restriction morphism ``\mathrm{res}^V_U : \mathcal{E}(V) \to
\mathcal{E}(U)`` is implemented directly by [`restrict_grid`](@ref):

1. **Identity law:** ``\mathrm{res}^V_V(g) = g`` (verified in `test/test_algebraic_laws.jl`).
2. **Composition law:** for any nested windows ``W \subseteq U \subseteq V``,
   ``\mathrm{res}^U_W \circ \mathrm{res}^V_U = \mathrm{res}^V_W``.
3. **Gluing / locality:** two covariate grids that agree on every cell of an open cover
   ``\{U_\alpha\}`` of ``V`` are identical on ``V``, and compatible local suitability maps
   glue uniquely onto ``V``.

A fitted pointwise species distribution model ``\hat{f} : \mathbb{R}^p \to [0, 1]`` acts
as a **natural transformation** ``\hat{f}_V : \mathcal{E}(V) \to \mathcal{S}(V)`` from the
covariate presheaf ``\mathcal{E}`` to the suitability presheaf ``\mathcal{S}``:

```
    E(V)  --- spatial_predict(m, -) --->  S(V)
     |                                     |
restrict_grid                         slice to U
     v                                     v
    E(U)  --- spatial_predict(m, -) --->  S(U)
```

Commutativity of this naturality square — restricting a landscape and then predicting
yields the exact same values as predicting on the full landscape and then restricting — is
verified directly in `test/test_algebraic_laws.jl`.

## 2. Climate projection as contravariant pullback with MESS transport support

Environmental change (warming, precipitation shift, or land-use transition) is a smooth map
of covariate spaces ``\phi : \mathcal{E}_{\mathrm{proj}} \to \mathcal{E}_{\mathrm{ref}}``
(or a change of environmental fields ``x_{\mathrm{fut}} : D \to \mathbb{R}^p`` over the
same geographic base ``D``). Projecting a fitted niche model ``\hat{f}`` trained on
reference environment ``X_{\mathrm{ref}}`` onto a future grid ``G_{\mathrm{fut}}`` is the
**contravariant pullback**

```math
(\phi^* \hat{f})(s) = \hat{f}\bigl(T_{\mathrm{ref}}(x_{\mathrm{fut}}(s))\bigr),
```

where ``T_{\mathrm{ref}}`` is the frozen feature map [`FeatureSpec`](@ref) carrying exact
training hinge knots and standardisation statistics.

Because statistical extrapolation outside the training environmental convex hull lacks
empirical support, [`mess_surface`](@ref) (Elith et al. 2010) and
[`mahalanobis_novelty`](@ref) define an explicit **transport-support sub-object**
``\mathrm{Supp}(\phi) = \{s \in D : \mathrm{MESS}(s) \ge 0\} \hookrightarrow D``. On
``\mathrm{Supp}(\phi)``, pullback predictions are strictly interpolative; on its
complement ``D \setminus \mathrm{Supp}(\phi)``, `most_dissimilar` witnesses the exact
covariate coordinate responsible for breaking transport validity.

## 3. Point-process / MaxEnt equivalence as a canonical quotient

In the presence-only point-process category, an [`IPPPModel`](@ref) specifies an intensity
measure ``\lambda(s)\,ds = \exp(\alpha + \phi(s)^\top \beta)\,ds`` on domain ``D``, while a
[`MaxEntModel`](@ref) specifies a probability density ``p(s) \propto \exp(\phi(s)^\top
\beta)`` in the quotient of intensities modulo positive scalar rescaling
``\lambda \sim c \lambda`` (``c > 0``). Profiling out the total expected abundance
``\hat{\alpha}(\beta) = \log m - \log \sum_q w_q e^{\phi_q^\top \beta}`` defines the
exact Renner & Warton (2013) isomorphism between L2-penalised MaxEnt and IPPP on the
feature slope fibre ``\beta`` and relative intensity surface, invariant to arbitrary
positive rescaling of quadrature weights ``w_q \mapsto c w_q``.

## 4. `IntegratedSDM` as a structured cospan / undirected wiring diagram

An [`IntegratedSDM`](@ref) (Fithian et al. 2015; Isaac et al. 2020) fuses an
observer-biased presence-only stream with an unbiased structured presence–absence stream
over a shared latent ecological niche vector ``\beta``:

```
    [PO thinned IPPP stream]                [PA structured cloglog stream]
      (alpha_po, beta, gamma)                      (alpha_pa, beta)
                \                                         /
                 +-----------> shared niche <------------+
                                  (beta)
```

Categorically, this is an **undirected wiring diagram** (algebra over the operad of
cospans of finite sets, Spivak 2013; Baez & Courser 2020):

- **Boxes** are the log-likelihood morphisms ``\ell_{\mathrm{PO}}(\alpha_{\mathrm{po}},
  \beta, \gamma)`` and ``\ell_{\mathrm{PA}}(\alpha_{\mathrm{pa}}, \beta)``.
- **Junctions** glue the ecological niche port ``\beta`` while keeping the observer-bias
  nuisance parameters ``(\alpha_{\mathrm{po}}, \gamma)`` private to the PO box and the
  absolute intensity anchor ``\alpha_{\mathrm{pa}}`` anchored by the PA box.
- **Additivity of Fisher information:** cospan composition sums log-likelihoods and hence
  sums Fisher information matrices ``\mathcal{I}_{\mathrm{ISDM}} = \iota_{\mathrm{PO}}^*
  \mathcal{I}_{\mathrm{PO}} + \iota_{\mathrm{PA}}^* \mathcal{I}_{\mathrm{PA}}``,
  guaranteeing strictly smaller asymptotic variance on ``\beta`` than the PA stream alone
  while removing the sampling bias of the PO stream (`bias_corrected_suitability`).

`EcologicalDistributionModelsResilienceCoreExt` already emits this exact three-event
provenance graph (`:po_stream`, `:pa_stream`, `:compose`) via
`ResilienceCore.derivation_ledger(isdm)`.

## 5. Detection-corrected `OccupancySDM` as Kleisli composition

A detection-corrected spatial occupancy model ([`OccupancySDM`](@ref); MacKenzie et al.
2002; Kéry et al. 2010) factors cleanly in the Kleisli category ``\mathbf{Kl}(\mathcal{D})``
of the finite distribution monad ``\mathcal{D}`` as the composite of two stochastic kernels:

1. **Ecological state kernel:** ``\Psi : \mathcal{E}(s) \to \mathcal{D}(\{\text{absent},
   \text{occupied}\})`` assigning site occupancy probability ``\psi(s) =
   \operatorname{logistic}(\alpha_\psi + x(s)^\top \beta)``.
2. **Imperfect-detection observation channel** (connecting directly to
   `EcologicalMonitoring.jl`): ``L_K : \{\text{absent}, \text{occupied}\} \to
   \mathcal{D}(\{0, 1\}^K)`` assigning replicated visit histories ``y_{i,1:K}`` with
   visit-level detection probabilities ``p_{ij} = \operatorname{logistic}(\alpha_p +
   w_{ij}^\top \gamma)``.

The observed marginal detection likelihood is exact Kleisli composition
``L_K \circ_{\mathrm{Kl}} \Psi``, and [`predict_suitability`](@ref) projects the underlying
ecological kernel ``\Psi`` unconfounded by ``L_K``.

## 6. Spatial coarsening and decision-theoretic fidelity bounds

Aggregating a fine grid ``G`` by factor ``f`` via [`coarsen_grid`](@ref) defines a
coarsening map ``\pi_f : G \to G_f``. Because nonlinear link functions (cloglog, logit) do
not commute with spatial averaging (Jensen's inequality), replacing fine-scale occupancy
predictions with coarsened predictions introduces a quantifiable discrepancy. Via
`EcologicalDistributionModelsResilienceCoreExt`, `ResilienceCore.coarsening_bound(model,
fine_grid, factor)` computes this area-weighted L1 occupancy defect as a
`ResilienceCore.CoarseningBound`, which composes associatively under
`ResilienceCore.compose_bounds` and connects directly into downstream
`DecisionAnalysis.jl` / `CategoricalDecisionAnalysis.jl` fidelity guarantees.
