"""
    EcologicalDistributionModelsResilienceCoreExt

Weak-dependency extension bridging `EcologicalDistributionModels.jl` and
`ResilienceCore.jl` for compositional provenance (`derivation_events`, `derivation_ledger`)
and spatial-coarsening fidelity bounds (`CoarseningBound`, `coarsening_bound`).
"""
module EcologicalDistributionModelsResilienceCoreExt

using EcologicalDistributionModels: AbstractSDM, EnvironmentalGrid, IPPPModel,
                                    IntegratedSDM, JSDMModel, MaxEntModel, OccupancySDM,
                                    PresenceAbsenceSDM, SDMEnsemble, SpatialDomainError,
                                    SpatialPrediction, _cell_edges, coarsen_grid,
                                    range_metrics, spatial_predict
using ResilienceCore: ResilienceCore, CoarseningBound, DerivationEvent, ModelLedger,
                      coarsening_bound, derivation_events, derivation_ledger
using StatsAPI: StatsAPI

function ResilienceCore.derivation_events(fit::IntegratedSDM;
                                          model_name::Symbol=:integrated_sdm)
    return DerivationEvent[DerivationEvent(:parameterize, :po_stream;
                                           inputs=vcat(fit.env_names, fit.bias_names),
                                           witness=Dict{Symbol,Any}(:n_po => fit.n_po,
                                                                    :n_background =>
                                                                        fit.n_background,
                                                                    :loglik_po =>
                                                                        fit.loglik_po),
                                           verification=:checked_runtime,
                                           note="Observer-biased presence-only thinned IPPP stream"),
                           DerivationEvent(:parameterize, :pa_stream;
                                           inputs=copy(fit.env_names),
                                           witness=Dict{Symbol,Any}(:n_pa => fit.n_pa,
                                                                    :loglik_pa =>
                                                                        fit.loglik_pa),
                                           verification=:checked_runtime,
                                           note="Unbiased structured presence-absence cloglog stream"),
                           DerivationEvent(:compose, model_name;
                                           inputs=Symbol[:po_stream, :pa_stream],
                                           witness=Dict{Symbol,Any}(:loglik => fit.loglik,
                                                                    :aic => fit.aic,
                                                                    :converged =>
                                                                        fit.converged,
                                                                    :n_env =>
                                                                        length(fit.env_names),
                                                                    :n_bias =>
                                                                        length(fit.bias_names)),
                                           verification=fit.converged ? :checked_runtime :
                                                        :unverified,
                                           note="Joint ISDM cospan gluing PO and PA streams over shared niche beta")]
end

function ResilienceCore.derivation_events(fit::Union{IPPPModel,MaxEntModel};
                                          model_name::Symbol=nameof(typeof(fit)))
    return DerivationEvent[DerivationEvent(:derive, :feature_transform;
                                           inputs=copy(fit.feature_spec.covariate_names),
                                           witness=Dict{Symbol,Any}(:classes =>
                                                                        fit.feature_spec.classes,
                                                                    :n_features =>
                                                                        length(fit.feature_spec.out_names),
                                                                    :standardize =>
                                                                        fit.feature_spec.standardize),
                                           verification=:checked_runtime,
                                           note="Feature engineering specification fitted on background quadrature"),
                           DerivationEvent(:parameterize, model_name;
                                           inputs=Symbol[:feature_transform],
                                           witness=Dict{Symbol,Any}(:n_presences =>
                                                                        fit.n_presences,
                                                                    :n_background =>
                                                                        fit.n_background,
                                                                    :loglik => fit.loglik,
                                                                    :aic => fit.aic,
                                                                    :entropy => fit.entropy,
                                                                    :converged =>
                                                                        fit.converged),
                                           verification=fit.converged ? :checked_runtime :
                                                        :unverified,
                                           note="Point-process / MaxEnt quadrature MLE")]
end

function ResilienceCore.derivation_events(fit::OccupancySDM;
                                          model_name::Symbol=:occupancy_sdm)
    return DerivationEvent[DerivationEvent(:parameterize, :detection_channel;
                                           inputs=copy(fit.det_names),
                                           witness=Dict{Symbol,Any}(:mean_p => fit.mean_p,
                                                                    :n_visits =>
                                                                        fit.n_visits),
                                           verification=:checked_runtime,
                                           note="Visit-level imperfect-detection observation channel"),
                           DerivationEvent(:compose, model_name;
                                           inputs=vcat(fit.occ_names, [:detection_channel]),
                                           witness=Dict{Symbol,Any}(:n_sites => fit.n_sites,
                                                                    :naive_occupancy =>
                                                                        fit.naive_occupancy,
                                                                    :mean_psi =>
                                                                        fit.mean_psi,
                                                                    :loglik => fit.loglik,
                                                                    :aic => fit.aic,
                                                                    :converged =>
                                                                        fit.converged),
                                           verification=fit.converged ? :checked_runtime :
                                                        :unverified,
                                           note="Detection-corrected spatial occupancy SDM")]
end

function ResilienceCore.derivation_events(fit::JSDMModel; model_name::Symbol=:jsdm)
    return DerivationEvent[DerivationEvent(:approximate, model_name;
                                           inputs=copy(fit.covariate_names),
                                           witness=Dict{Symbol,Any}(:family => fit.family,
                                                                    :link => fit.link,
                                                                    :n_sites => fit.n_sites,
                                                                    :n_species =>
                                                                        fit.n_species,
                                                                    :n_latent =>
                                                                        fit.n_latent,
                                                                    :loglik => fit.loglik,
                                                                    :aic => fit.aic,
                                                                    :converged =>
                                                                        fit.converged),
                                           verification=fit.converged ? :checked_runtime :
                                                        :unverified,
                                           note="Gaussian variational approximation JSDM/GLLVM (q=$(fit.n_latent))")]
end

function ResilienceCore.derivation_events(ens::SDMEnsemble;
                                          model_name::Symbol=:sdm_ensemble)
    evs = DerivationEvent[]
    for (nm, m) in zip(ens.model_names, ens.models)
        append!(evs, derivation_events(m; model_name=nm))
    end
    push!(evs,
          DerivationEvent(:compose, model_name; inputs=copy(ens.model_names),
                          witness=Dict{Symbol,Any}(:method => ens.method,
                                                   :weights => copy(ens.weights)),
                          verification=:checked_runtime,
                          note="Weighted SDM ensemble ($(length(ens.models)) members, method=:$(ens.method))"))
    return evs
end

function ResilienceCore.derivation_events(fit::AbstractSDM;
                                          model_name::Symbol=nameof(typeof(fit)))
    return DerivationEvent[DerivationEvent(:parameterize, model_name;
                                           inputs=Symbol[:spatial_data],
                                           witness=Dict{Symbol,Any}(:model_type =>
                                                                        nameof(typeof(fit)),
                                                                    :n_obs =>
                                                                        StatsAPI.nobs(fit)),
                                           verification=:checked_runtime,
                                           note="Fitted species distribution model $(nameof(typeof(fit)))")]
end

function ResilienceCore.derivation_ledger(fit::AbstractSDM;
                                          model_name::Symbol=nameof(typeof(fit)))
    evs = derivation_events(fit; model_name)
    meta = Dict{Symbol,Any}(:model_type => nameof(typeof(fit)))
    return ModelLedger(model_name, evs, meta)
end

function ResilienceCore.coarsening_bound(model::AbstractSDM,
                                         fine_grid::EnvironmentalGrid, factor::Integer;
                                         type::Symbol=:cloglog, metric::Symbol=:l1,
                                         fine_model::Symbol=:fine_sdm,
                                         coarse_model::Symbol=:coarse_sdm,
                                         note::AbstractString="")
    f = Int(factor)
    f >= 1 || throw(SpatialDomainError(:factor, factor, "coarsening factor must be >= 1"))
    coarse_grid = coarsen_grid(fine_grid, f)
    p_fine = spatial_predict(model, fine_grid; type)
    p_coarse = spatial_predict(model, coarse_grid; type)

    # Compare fine block-averaged occupancy vs coarsened-grid predicted occupancy
    ny_c, nx_c = length(coarse_grid.ys), length(coarse_grid.xs)
    xe_f = _cell_edges(fine_grid.xs)
    ye_f = _cell_edges(fine_grid.ys)
    dx_f = diff(xe_f)
    dy_f = diff(ye_f)

    total_area = 0.0
    l1_num = 0.0
    max_block_diff = 0.0
    fine_occ_area = 0.0
    coarse_occ_area = 0.0

    for j in 1:nx_c, i in 1:ny_c
        coarse_grid.mask[i, j] || continue
        pc = p_coarse.values[i, j]
        isfinite(pc) || continue
        rows = ((i - 1) * f + 1):(i * f)
        cols = ((j - 1) * f + 1):(j * f)
        blk_area = 0.0
        blk_occ = 0.0
        for c in cols, r in rows
            fine_grid.mask[r, c] || continue
            pf = p_fine.values[r, c]
            isfinite(pf) || continue
            a = dx_f[c] * dy_f[r]
            blk_area += a
            blk_occ += a * pf
        end
        blk_area > 0.0 || continue
        mean_pf = blk_occ / blk_area
        diff_b = abs(mean_pf - pc)
        diff_b > max_block_diff && (max_block_diff = diff_b)
        l1_num += blk_area * diff_b
        total_area += blk_area
        fine_occ_area += blk_occ
        coarse_occ_area += blk_area * pc
    end
    mean_block_diff = total_area > 0.0 ? (l1_num / total_area) : 0.0
    area_diff = abs(fine_occ_area - coarse_occ_area)
    bound_val = metric === :tv ? min(1.0, mean_block_diff) : mean_block_diff
    msg = isempty(note) ?
          "spatial coarsening factor $f: area-weighted L1 occupancy discrepancy = " *
          "$(round(mean_block_diff; digits=6)) (expected area $(round(fine_occ_area; digits=3)) " *
          "vs $(round(coarse_occ_area; digits=3)))" :
          String(note)
    witness = Dict{Symbol,Any}(:factor => f, :fine_expected_area => fine_occ_area,
                               :coarse_expected_area => coarse_occ_area,
                               :area_diff => area_diff,
                               :mean_block_diff => mean_block_diff,
                               :max_block_diff => max_block_diff,
                               :total_area => total_area)
    return coarsening_bound(fine_model, coarse_model, bound_val; metric,
                            method=:aggregation, witness, note=msg)
end

function ResilienceCore.coarsening_bound(fine_pred::SpatialPrediction,
                                         coarse_pred::SpatialPrediction;
                                         metric::Symbol=:l1,
                                         fine_model::Symbol=:fine_sdm,
                                         coarse_model::Symbol=:coarse_sdm,
                                         note::AbstractString="")
    rf = range_metrics(fine_pred)
    rc = range_metrics(coarse_pred)
    norm_f = rf.total_cells > 0 ?
             (rf.expected_area / sum(_cell_edges_area(fine_pred.grid))) : 0.0
    norm_c = rc.total_cells > 0 ?
             (rc.expected_area / sum(_cell_edges_area(coarse_pred.grid))) : 0.0
    eb = abs(norm_f - norm_c)
    msg = isempty(note) ?
          "mean expected occupancy discrepancy between fine ($(round(norm_f; digits=5))) " *
          "and coarse ($(round(norm_c; digits=5))) spatial predictions" :
          String(note)
    witness = Dict{Symbol,Any}(:fine_expected_area => rf.expected_area,
                               :coarse_expected_area => rc.expected_area,
                               :fine_mean_occupancy => norm_f,
                               :coarse_mean_occupancy => norm_c,
                               :area_diff => abs(rf.expected_area - rc.expected_area))
    return coarsening_bound(fine_model, coarse_model, eb; metric, method=:aggregation,
                            witness, note=msg)
end

function _cell_edges_area(grid::EnvironmentalGrid)
    dx = diff(_cell_edges(grid.xs))
    dy = diff(_cell_edges(grid.ys))
    areas = Float64[]
    for j in eachindex(dx), i in eachindex(dy)
        grid.mask[i, j] && push!(areas, dx[j] * dy[i])
    end
    return areas
end

end # module EcologicalDistributionModelsResilienceCoreExt
