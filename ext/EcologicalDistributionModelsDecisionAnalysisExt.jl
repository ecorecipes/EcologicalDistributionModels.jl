"""
    EcologicalDistributionModelsDecisionAnalysisExt

Weak-dependency extension bridging `EcologicalDistributionModels.jl` and
`DecisionAnalysis.jl`: connects posterior SDM ensembles and spatial management actions
directly into `DecisionAnalysis.OutcomeTable` ([`spatial_outcome_table`](@ref)) and
`DecisionAnalysis.DecisionProblem` ([`sdm_decision_problem`](@ref)).
"""
module EcologicalDistributionModelsDecisionAnalysisExt

using DecisionAnalysis: DecisionAnalysis, AbstractUtility, DecisionProblem,
                        IndividualsUtility, OutcomeTable, SampleBelief, outcomes,
                        payoff_table
using EcologicalDistributionModels: EcologicalDistributionModels, AbstractSDM,
                                    EnvironmentalGrid, SDMEnsemble,
                                    SpatialManagementProblem, _apply_param_draw
using EcologicalInterfaces: EcologicalInterfaces, apply_action, draw_weights,
                            no_intervention, outcome, parameter_draws, simulate,
                            with_parameters
using Random: Xoshiro

function _normalize_actions(actions)
    if actions isa AbstractVector{<:Pair}
        return [Symbol(first(p)) => last(p) for p in actions]
    elseif actions isa NamedTuple
        return [Symbol(k) => v for (k, v) in pairs(actions)]
    elseif actions isa AbstractDict
        return [Symbol(k) => v for (k, v) in pairs(actions)]
    else
        return [Symbol(a) => a for a in actions]
    end
end

function _spatial_outcome_table(prob::SpatialManagementProblem, actions;
                                n_draws::Integer=200, replicates::Integer=1,
                                seed::Integer=1, draws=nothing)
    nd = Int(n_draws)
    nd >= 1 || throw(ArgumentError("n_draws must be >= 1, got $n_draws"))
    act_pairs = _normalize_actions(actions)
    if prob.model isa SDMEnsemble
        # Mix draws across ensemble members in proportion to ensemble weights
        ens = prob.model
        M = length(ens.models)
        counts = max.(1, round.(Int, ens.weights .* nd))
        # Adjust largest weight so total draws equals nd
        diff_n = nd - sum(counts)
        if diff_n != 0
            idx_max = argmax(counts)
            counts[idx_max] = max(1, counts[idx_max] + diff_n)
        end
        total_draws = sum(counts)
        runs = NamedTuple[]
        param_rows = NamedTuple[]
        d_global = 0
        for m_idx in 1:M
            sub_m = ens.models[m_idx]
            nc = counts[m_idx]
            sub_draws = parameter_draws(sub_m; n_draws=nc, seed=Int(seed) + 1009 * m_idx)
            sub_keys = keys(sub_draws)
            sub_prob = SpatialManagementProblem(sub_m, prob.grid;
                                                action_effect=prob.action_effect,
                                                prediction_type=prob.prediction_type,
                                                threshold=prob.threshold)
            for k in 1:nc
                d_global += 1
                θ = NamedTuple{sub_keys}(Tuple(getfield(sub_draws, j)[k]
                                               for j in eachindex(sub_keys)))
                p_d = with_parameters(sub_prob, θ)
                push!(param_rows, (; draw=d_global, member=String(ens.model_names[m_idx])))
                for (a_lbl, a_val) in act_pairs
                    acted = apply_action(p_d, a_val)
                    for r in 1:Int(replicates)
                        rng_dr = Xoshiro(Int(seed) + 100003 * d_global + r)
                        out = outcome(acted, simulate(acted; rng=rng_dr))
                        push!(runs,
                              merge((; draw=d_global, action=a_lbl, replicate=r), out))
                    end
                end
            end
        end
        out_names = [:expected_occupied_area, :mean_suitability, :realized_occupied_area,
                     :persisted]
        return OutcomeTable(runs; outcomes=out_names, parameters=param_rows,
                            actions=[first(p) for p in act_pairs])
    end

    belief = if draws !== nothing
        draws isa SampleBelief ? draws : SampleBelief(draws)
    else
        d_tbl = parameter_draws(prob.model; n_draws=nd, seed=Int(seed))
        w = draw_weights(prob.model; n_draws=length(first(d_tbl)))
        SampleBelief(d_tbl; weights=w)
    end
    return outcomes(prob, act_pairs, belief; replicates=Int(replicates), seed=Int(seed),
                    on_error=:throw)
end

function _spatial_outcome_table(model::AbstractSDM, grid::EnvironmentalGrid, actions;
                                action_effect=(g, _) -> g,
                                prediction_type::Symbol=:cloglog,
                                threshold::Real=0.5,
                                n_draws::Integer=200, replicates::Integer=1,
                                seed::Integer=1, draws=nothing)
    prob = SpatialManagementProblem(model, grid; action_effect, prediction_type, threshold)
    return _spatial_outcome_table(prob, actions; n_draws, replicates, seed, draws)
end

function _sdm_decision_problem(prob::SpatialManagementProblem, actions;
                               utility::AbstractUtility=IndividualsUtility(:expected_occupied_area),
                               baseline=nothing, feasible=nothing,
                               n_draws::Integer=200, replicates::Integer=1,
                               seed::Integer=1, draws=nothing)
    tbl = _spatial_outcome_table(prob, actions; n_draws, replicates, seed, draws)
    payoff = payoff_table(tbl, utility)
    base_sym = baseline === nothing ? first(payoff.actions) : Symbol(baseline)
    return DecisionProblem(payoff, SampleBelief(tbl); feasible, baseline=base_sym)
end

function _sdm_decision_problem(model::AbstractSDM, grid::EnvironmentalGrid, actions;
                               action_effect=(g, _) -> g,
                               prediction_type::Symbol=:cloglog,
                               threshold::Real=0.5,
                               utility::AbstractUtility=IndividualsUtility(:expected_occupied_area),
                               baseline=nothing, feasible=nothing,
                               n_draws::Integer=200, replicates::Integer=1,
                               seed::Integer=1, draws=nothing)
    prob = SpatialManagementProblem(model, grid; action_effect, prediction_type, threshold)
    return _sdm_decision_problem(prob, actions; utility, baseline, feasible, n_draws,
                                 replicates, seed, draws)
end

end # module EcologicalDistributionModelsDecisionAnalysisExt
