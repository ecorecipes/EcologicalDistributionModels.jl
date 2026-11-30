@testset "Weak-dependency extensions (GAM, BART, DecisionAnalysis, ResilienceCore)" begin
    # Rasters remains intentionally unloaded in the test env -> must throw MissingSDMExtensionError
    @test_throws MissingSDMExtensionError from_raster_stack(nothing)
    @test_throws MissingSDMExtensionError to_raster_stack(nothing)

    rng = Xoshiro(2026)
    xs = collect(0.5:1.0:9.5)
    ys = collect(0.5:1.0:9.5)
    ny, nx = length(ys), length(xs)
    temp = [(xs[j] - 5.0) / 2.5 for i in 1:ny, j in 1:nx]
    moist = [(ys[i] - 5.0) / 2.5 for i in 1:ny, j in 1:nx]
    grid = EnvironmentalGrid(xs, ys, (; temp, moist); crs="EPSG:3857")

    n = 160
    X = randn(rng, n, 2)
    p_true = [1.0 / (1.0 + exp(-(0.4 - 0.8 * X[i, 1]^2 + 1.0 * X[i, 2]))) for i in 1:n]
    y = Float64[rand(rng) < p_true[i] ? 1.0 : 0.0 for i in 1:n]

    # 1. GAM extension
    gam_logit = fit_gam_sdm(X, y; covariate_names=[:temp, :moist], link=:logit, k=7)
    gam_cll = fit_gam_sdm(X, y; covariate_names=[:temp, :moist], link=:cloglog, k=7)
    @test gam_logit isa AbstractSDM
    @test isfinite(StatsAPI.loglikelihood(gam_logit)) && isfinite(StatsAPI.aic(gam_logit))
    @test StatsAPI.nobs(gam_logit) == n
    p_gam, se_gam = predict_suitability(gam_logit, X; se=true)
    @test all(0.0 .<= p_gam .<= 1.0) && all(>=(0.0), se_gam)
    @test roc_auc(y, p_gam) > 0.72
    sp_gam = spatial_predict(gam_logit, grid; se=true)
    @test sp_gam isa SpatialPrediction && sp_gam.se !== nothing
    @test size(sp_gam.values) == (ny, nx)
    d_gam = EcologicalInterfaces.parameter_draws(gam_logit; n_draws=30, seed=5)
    @test length(first(d_gam)) == 30
    @test occursin("GAMSDM", sprint(show, MIME("text/plain"), gam_logit))
    @test all(0.0 .<= predict_suitability(gam_cll, X) .<= 1.0)

    # 2. BART extension (:probit, :logit, :cloglog)
    bart_probit = fit_bart_sdm(X, y; covariate_names=[:temp, :moist], link=:probit,
                               ntrees=25, nburn=60, nsave=60, seed=7)
    bart_logit = fit_bart_sdm(X, y; covariate_names=[:temp, :moist], link=:logit,
                              ntrees=20, nburn=40, nsave=40, seed=8)
    bart_cll = fit_bart_sdm(X, y; covariate_names=[:temp, :moist], link=:cloglog,
                            ntrees=15, nburn=40, nsave=40, seed=9)
    @test bart_probit isa AbstractSDM
    @test StatsAPI.nobs(bart_probit) == n
    μ_bp, σ_bp = predict_suitability(bart_probit, X; return_sd=true)
    @test all(0.0 .<= μ_bp .<= 1.0) && all(>=(0.0), σ_bp)
    @test roc_auc(y, μ_bp) > 0.72
    sp_bart = spatial_predict(bart_probit, grid)
    @test sp_bart isa SpatialPrediction && sp_bart.se !== nothing
    @test all(x -> isfinite(x) && x >= 0.0, sp_bart.se)
    d_bart = EcologicalInterfaces.parameter_draws(bart_probit; n_draws=25, seed=1)
    w_bart = EcologicalInterfaces.draw_weights(bart_probit; n_draws=25)
    @test hasproperty(d_bart, :bart_draw) && length(d_bart.bart_draw) == 25
    @test sum(w_bart) ≈ 1.0
    @test all(0.0 .<= predict_suitability(bart_logit, X) .<= 1.0)
    @test all(0.0 .<= predict_suitability(bart_cll, X) .<= 1.0)
    @test occursin("BARTSDM", sprint(show, MIME("text/plain"), bart_probit))

    # 3. DecisionAnalysis extension (PA SDM, GAM, BART, and SDMEnsemble)
    pa_sdm = fit_pa_sdm(X, y; covariate_names=[:temp, :moist])
    act_fn = (g, a) -> begin
        if a === :baseline
            return g
        elseif a === :protect_corridor
            return (g, fill(1.12, size(g.mask)))
        elseif a === :assisted_migration
            t_new = g.layers[:temp] .- 0.4
            return EnvironmentalGrid(g.xs, g.ys, (; temp=t_new, moist=g.layers[:moist]);
                                     mask=g.mask, crs=g.crs)
        end
        return g
    end
    actions = [:baseline, :protect_corridor, :assisted_migration]
    tbl = spatial_outcome_table(pa_sdm, grid, actions; action_effect=act_fn,
                                n_draws=40, replicates=2, seed=11)
    @test tbl isa DecisionAnalysis.OutcomeTable
    @test DecisionAnalysis.action_labels(tbl) == actions
    prob = sdm_decision_problem(pa_sdm, grid, actions; action_effect=act_fn,
                                baseline=:baseline, n_draws=40, replicates=2, seed=11)
    @test prob isa DecisionAnalysis.DecisionProblem
    res_eu = DecisionAnalysis.decide(prob, DecisionAnalysis.MaxExpectedUtility())
    res_mr = DecisionAnalysis.decide(prob, DecisionAnalysis.MinimaxRegret())
    evpi_val = DecisionAnalysis.evpi(prob)
    evpi_est = DecisionAnalysis.evpi(prob, DecisionAnalysis.SampleAverage())
    @test DecisionAnalysis.first_choice(res_eu) in actions
    @test DecisionAnalysis.first_choice(res_mr) in actions
    @test evpi_val >= -1e-9
    @test evpi_est.value >= -1e-9

    # Also verify GAMSDM, BARTSDM, and SDMEnsemble flow cleanly into sdm_decision_problem
    prob_gam = sdm_decision_problem(gam_logit, grid, [:baseline, :protect_corridor];
                                    action_effect=act_fn, n_draws=15, seed=3)
    prob_bart = sdm_decision_problem(bart_probit, grid, [:baseline, :protect_corridor];
                                     action_effect=act_fn, n_draws=15, seed=3)
    ens = SDMEnsemble([pa_sdm, gam_logit]; method=:aic)
    prob_ens = sdm_decision_problem(ens, grid, [:baseline, :protect_corridor];
                                    action_effect=act_fn, n_draws=20, seed=3)
    @test DecisionAnalysis.first_choice(DecisionAnalysis.decide(prob_gam,
                                                                DecisionAnalysis.MaxExpectedUtility())) ==
          :protect_corridor
    @test DecisionAnalysis.first_choice(DecisionAnalysis.decide(prob_bart,
                                                                DecisionAnalysis.MaxExpectedUtility())) ==
          :protect_corridor
    @test DecisionAnalysis.first_choice(DecisionAnalysis.decide(prob_ens,
                                                                DecisionAnalysis.MaxExpectedUtility())) ==
          :protect_corridor

    # 4. ResilienceCore extension (derivation_events, derivation_ledger, coarsening_bound)
    road = [0.6 * temp[i, j] + 0.5 * moist[i, j] for i in 1:ny, j in 1:nx]
    g_isdm = EnvironmentalGrid(xs, ys, (; temp, moist, road))
    sim = simulate_isdm(g_isdm, [0.8, -0.6], [1.0]; env_layers=[:temp, :moist],
                        bias_layers=[:road], n_pa=80, rng=Xoshiro(17))
    isdm = fit_isdm(sim.po_env, sim.po_bias, sim.bg_env, sim.bg_bias, sim.bg_weights,
                    sim.pa_env, sim.pa_y; pa_area=sim.pa_area,
                    env_names=[:temp, :moist], bias_names=[:road])
    evs = ResilienceCore.derivation_events(isdm)
    @test length(evs) == 3
    @test evs[end].kind === :compose
    led = ResilienceCore.derivation_ledger(isdm)
    @test led isa ResilienceCore.ModelLedger
    @test haskey(ResilienceCore.ledger_dict(led), "events")
    @test occursin("IntegratedSDM", ResilienceCore.ledger_markdown(led))

    # CoarseningBound: factor 1 == 0 exactly; factor 2 >= 0 with witness
    cb1 = ResilienceCore.coarsening_bound(isdm, g_isdm, 1)
    cb2 = ResilienceCore.coarsening_bound(isdm, g_isdm, 2)
    @test cb1 isa ResilienceCore.CoarseningBound
    @test cb1.error_bound == 0.0
    @test cb2.error_bound >= 0.0 && isfinite(cb2.error_bound)
    @test cb2.witness[:factor] == 2
    p_fine = spatial_predict(isdm, g_isdm)
    p_coarse = spatial_predict(isdm, coarsen_grid(g_isdm, 2))
    cb_pred = ResilienceCore.coarsening_bound(p_fine, p_coarse)
    @test cb_pred isa ResilienceCore.CoarseningBound && cb_pred.error_bound >= 0.0
end
