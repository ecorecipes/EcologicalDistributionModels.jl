@testset "IPPP, MaxEnt, PA-GLM, Integrated SDM, Occupancy-SDM, and JSDM" begin
    # --------------------------------------------------------------------------
    # 1. IPPP & MaxEnt exact Renner & Warton (2013) equivalence
    # --------------------------------------------------------------------------
    xs = collect(0.5:1.0:19.5)
    ys = collect(0.5:1.0:19.5)
    ny, nx = length(ys), length(xs)
    temp = [(xs[j] - 10.0) / 5.0 for i in 1:ny, j in 1:nx]
    moist = [(ys[i] - 10.0) / 5.0 for i in 1:ny, j in 1:nx]
    grid = EnvironmentalGrid(xs, ys, (; temp, moist); crs="EPSG:3857")
    quad = background_quadrature(grid)

    rng = Xoshiro(42)
    β_true = [1.1, -0.7]
    α_true = -1.2
    int_true = exp.(α_true .+ quad.covariates * β_true)
    pres_idx = Int[]
    for q in eachindex(quad.weights)
        c = rand(rng, Poisson(quad.weights[q] * int_true[q]))
        for _ in 1:c
            push!(pres_idx, q)
        end
    end
    X_pres = quad.covariates[pres_idx, :]
    m = size(X_pres, 1)

    ippp0 = fit_ippp(X_pres, quad.covariates, quad.weights;
                     classes=[:linear, :quadratic], standardize=true,
                     covariate_names=[:temp, :moist], lambda=0.0)
    me0 = fit_maxent(X_pres, quad.covariates, quad.weights;
                     classes=[:linear, :quadratic], standardize=true,
                     covariate_names=[:temp, :moist], lambda=0.0)
    @test ippp0.converged && me0.converged
    @test ippp0.beta ≈ me0.beta atol=1e-6 rtol=1e-6
    @test ippp0.alpha ≈ log(m) - me0.log_Z atol=1e-6 rtol=1e-6
    # Profile-likelihood Fisher SEs match IPPP β-block SEs identically!
    @test ippp0.se[2:end] ≈ me0.se atol=1e-5 rtol=1e-5
    # Relative intensities match to high precision across architectures (ARM64 & x86_64)
    rel_ippp = predict_suitability(ippp0, quad.covariates; type=:relative)
    rel_me = predict_suitability(me0, quad.covariates; type=:relative)
    @test maximum(abs, rel_ippp .- rel_me) < 1e-6
    @test rel_ippp ≈ rel_me atol=1e-5 rtol=1e-6
    # Matched L2 penalty equivalence: λ_IPPP = m * λ_MaxEnt
    ippp_p = fit_ippp(X_pres, quad.covariates, quad.weights; lambda=2.0, standardize=true,
                      covariate_names=[:temp, :moist])
    me_p = fit_maxent(X_pres, quad.covariates, quad.weights; lambda=2.0 / m,
                      standardize=true, covariate_names=[:temp, :moist])
    @test ippp_p.beta ≈ me_p.beta atol=1e-7
    @test ippp_p.se[2:end] ≈ me_p.se atol=1e-6

    # Spatial prediction & SEs
    sp_ippp = spatial_predict(ippp0, grid; type=:cloglog, se=true)
    sp_me = spatial_predict(me0, grid; type=:cloglog, se=true)
    @test sp_ippp isa SpatialPrediction
    @test sp_ippp.se !== nothing && all(x -> isfinite(x) && x >= 0.0, sp_ippp.se)
    @test all(x -> 0.0 <= x <= 1.0, sp_me.values)
    @test length(collect(Tables.rows(sp_ippp))) == ny * nx
    @test occursin("IPPPModel", sprint(show, MIME("text/plain"), ippp0))
    @test occursin("MaxEntModel", sprint(show, MIME("text/plain"), me0))

    # OccurrenceDataset overload
    ds_po = OccurrenceDataset(:presence_only, quad.coords[pres_idx, :], X_pres;
                              covariate_names=[:temp, :moist])
    ippp_ds = fit_ippp(ds_po, grid; classes=[:linear], standardize=false)
    @test ippp_ds.converged

    # --------------------------------------------------------------------------
    # 2. Presence-Absence GLM SDM
    # --------------------------------------------------------------------------
    rng2 = Xoshiro(101)
    n_pa = 200
    X_pa = randn(rng2, n_pa, 2)
    off = log.(rand(rng2, n_pa) .+ 0.5)
    y_pa = Float64[rand(rng2) <
                   1.0 - exp(-exp(-0.5 + 1.2 * X_pa[i, 1] - 0.8 * X_pa[i, 2] + off[i])) ?
                   1.0 : 0.0 for i in 1:n_pa]
    pa_cll = fit_pa_sdm(X_pa, y_pa; link=:cloglog, offset=off,
                        covariate_names=[:temp, :moist])
    @test pa_cll.converged
    @test pa_cll.deviance < pa_cll.null_deviance
    @test isapprox(pa_cll.beta[1], 1.2; atol=0.45)
    @test isapprox(pa_cll.beta[2], -0.8; atol=0.45)
    p_hat, p_se = predict_suitability(pa_cll, X_pa; offset=off, se=true)
    @test all(0.0 .<= p_hat .<= 1.0) && all(>=(0.0), p_se)
    @test occursin("PresenceAbsenceSDM", sprint(show, MIME("text/plain"), pa_cll))

    # --------------------------------------------------------------------------
    # 3. Integrated SDM (Fithian et al. 2015) — bias correction verification
    # --------------------------------------------------------------------------
    # Road bias strongly correlated with temp so naive PO is severely biased!
    road = [0.8 * temp[i, j] + 0.6 * cos(ys[i] / 4.0) for i in 1:ny, j in 1:nx]
    g_isdm = EnvironmentalGrid(xs, ys, (; temp, moist, road))
    sim = simulate_isdm(g_isdm, [0.9, -0.8], [1.4]; env_layers=[:temp, :moist],
                        bias_layers=[:road], alpha_pa=-0.8, alpha_po=0.1, n_pa=180,
                        pa_area=1.0, rng=Xoshiro(2026))
    # Naive PO ignores road bias -> overestimates temp slope strongly
    naive_po = fit_ippp(sim.po_env, sim.bg_env, sim.bg_weights; standardize=false,
                        covariate_names=[:temp, :moist])
    isdm = fit_isdm(sim.po_env, sim.po_bias, sim.bg_env, sim.bg_bias, sim.bg_weights,
                    sim.pa_env, sim.pa_y; pa_area=sim.pa_area,
                    env_names=[:temp, :moist], bias_names=[:road])
    @test isdm.converged
    # Naive PO bias on temp is large (> 0.6); ISDM recovers true beta ≈ [0.9, -0.8] and gamma ≈ [1.4]
    @test abs(naive_po.beta[1] - 0.9) > 0.5
    @test abs(isdm.beta[1] - 0.9) < abs(naive_po.beta[1] - 0.9)
    @test abs(isdm.beta[1] - 0.9) < 0.35
    @test abs(isdm.gamma[1] - 1.4) < 0.35
    bc_pred, bc_se = bias_corrected_suitability(isdm, sim.bg_env; se=true)
    @test all(0.0 .<= bc_pred .<= 1.0) && all(>=(0.0), bc_se)
    sp_isdm = spatial_predict(isdm, g_isdm)
    @test cor(vec(sp_isdm.values), vec(sim.true_suitability.values)) > 0.95
    @test occursin("IntegratedSDM", sprint(show, MIME("text/plain"), isdm))

    # --------------------------------------------------------------------------
    # 4. Detection-Corrected Spatial Occupancy-SDM (Kéry et al. 2010)
    # --------------------------------------------------------------------------
    rng3 = Xoshiro(303)
    X_occ = randn(rng3, 180, 2)
    X_det = randn(rng3, 180, 4, 1)
    occ_sim = simulate_occupancy_sdm(X_occ, 0.3, [1.2, -0.9], -0.4, [0.8];
                                     X_det=X_det, n_visits=4, rng=rng3)
    # Add missing visits to verify missing-data support
    Y_occ = Matrix{Union{Missing,Int}}(occ_sim.Y)
    Y_occ[1, 4] = missing
    Y_occ[5, 3] = missing
    occ_fit = fit_occupancy_sdm(Y_occ, X_occ; X_det=X_det,
                                occ_names=[:temp, :moist], det_names=[:wind])
    @test occ_fit.converged
    @test occ_fit.mean_psi > occ_fit.naive_occupancy
    @test abs(occ_fit.beta_occ[1] - 1.2) < 0.5
    @test abs(occ_fit.beta_det[1] - 0.8) < 0.4
    ψ_hat, ψ_se = predict_suitability(occ_fit, X_occ; se=true)
    @test all(0.0 .<= ψ_hat .<= 1.0) && all(>=(0.0), ψ_se)
    @test occursin("OccupancySDM", sprint(show, MIME("text/plain"), occ_fit))

    # --------------------------------------------------------------------------
    # 5. JSDM (GLLVM) — exact analytic gradient verification + simulation recovery
    # --------------------------------------------------------------------------
    rng4 = Xoshiro(404)
    X_jsdm = randn(rng4, 60, 2)
    α_j = [-0.2, 0.1, -0.3, 0.2, 0.0, -0.1]
    B_j = [0.8 0.7 -0.7 -0.8 0.5 -0.5;
           -0.5 0.6 0.5 -0.4 -0.7 0.7]
    Λ_j = [0.9 0.0;
           0.85 0.2;
           -0.8 0.3;
           0.1 0.9;
           0.15 0.85;
           -0.2 -0.8]
    sim_b = simulate_jsdm(X_jsdm, α_j, B_j, Λ_j; family=:bernoulli, link=:probit, rng=rng4)
    sim_p = simulate_jsdm(X_jsdm, α_j .* 0.5 .+ 0.5, B_j .* 0.5, Λ_j .* 0.6;
                          family=:poisson, link=:log, rng=rng4)

    # Exact analytic gradient vs finite-difference check for all 3 (family, link) combos!
    for (fam, lnk, Y_mat) in ((:poisson, :log, sim_p.Y[1:10, :]),
                              (:bernoulli, :probit, sim_b.Y[1:10, :]),
                              (:bernoulli, :logit, sim_b.Y[1:10, :]))
        lay = EcologicalDistributionModels._jsdm_layout(10, 6, 2, 2)
        lf = fam === :poisson ? sum(SpecialFunctions.loggamma(y + 1.0) for y in Y_mat) : 0.0
        obj = EcologicalDistributionModels._JSDMVaObjective(Y_mat, lf, X_jsdm[1:10, :],
                                                            fam, lnk, lay, 0.01)
        θ_test = 0.2 .* randn(Xoshiro(99), lay.total)
        g_ana = zeros(lay.total)
        EcologicalDistributionModels._jsdm_elbo_and_grad!(g_ana, obj, θ_test)
        g_fd = zeros(lay.total)
        eps_fd = 1e-6
        for idx in eachindex(θ_test)
            θp = copy(θ_test)
            θp[idx] += eps_fd
            θm = copy(θ_test)
            θm[idx] -= eps_fd
            fp = EcologicalDistributionModels._jsdm_elbo_and_grad!(nothing, obj, θp)
            fm = EcologicalDistributionModels._jsdm_elbo_and_grad!(nothing, obj, θm)
            g_fd[idx] = (fp - fm) / (2.0 * eps_fd)
        end
        @test maximum(abs.(g_ana .- g_fd)) < 1e-6
    end

    jsdm_p = fit_jsdm(sim_p.Y, X_jsdm; n_latent=2, family=:poisson,
                      species_names=[:s1, :s2, :s3, :s4, :s5, :s6],
                      covariate_names=[:c1, :c2], rng=Xoshiro(1))
    jsdm_b = fit_jsdm(sim_b.Y, X_jsdm; n_latent=2, family=:bernoulli, link=:probit,
                      species_names=[:s1, :s2, :s3, :s4, :s5, :s6],
                      covariate_names=[:c1, :c2], rng=Xoshiro(1))
    @test isfinite(jsdm_p.loglik) && isfinite(jsdm_b.loglik)
    R_env_p = environmental_correlation(jsdm_p, X_jsdm)
    R_res_p = residual_correlation(jsdm_p)
    R_res_b = residual_correlation(jsdm_b; include_error=true)
    @test size(R_env_p) == (6, 6) && size(R_res_p) == (6, 6)
    @test all(≈(1.0), diag(R_res_p)) && R_res_p ≈ R_res_p'
    # Pairs (s1, s2) and (s4, s5) share positive residual latent loadings; (s1, s3) negative
    @test R_res_p[1, 2] > 0.3
    @test R_res_p[1, 3] < -0.3
    @test R_res_p[4, 5] > 0.3
    rich = species_richness_predict(jsdm_p, X_jsdm[1:8, :]; n_draws=200, rng=Xoshiro(5))
    @test length(rich.expected_richness) == 8
    @test all(0.0 .<= rich.expected_richness .<= 6.0)
    @test all(>=(0.0), rich.richness_sd)
    cooc = cooccurrence_summary(jsdm_p, X_jsdm; threshold=0.3)
    @test length(cooc) == div(6 * 5, 2)
    @test occursin("JSDMModel", sprint(show, MIME("text/plain"), jsdm_p))

    # --------------------------------------------------------------------------
    # 6. EcologicalInterfaces & SpatialManagementProblem
    # --------------------------------------------------------------------------
    draws = EcologicalInterfaces.parameter_draws(isdm; n_draws=50, seed=7)
    w_d = EcologicalInterfaces.draw_weights(isdm; n_draws=50)
    @test length(w_d) == 50 && sum(w_d) ≈ 1.0
    @test hasproperty(draws, :alpha_pa) && hasproperty(draws, :temp)
    @test EcologicalInterfaces.parameter_draws(isdm; n_draws=20, seed=7) ==
          EcologicalInterfaces.parameter_draws(isdm; n_draws=20, seed=7)

    prob = SpatialManagementProblem(isdm, g_isdm;
                                    action_effect=(g, a) -> begin
                                        a === :corridor ?
                                        (g, fill(1.15, size(g.mask))) : g
                                    end)
    θ1 = NamedTuple{keys(draws)}(Tuple(getfield(draws, j)[1] for j in 1:length(draws)))
    p_d = EcologicalInterfaces.with_parameters(prob, θ1)
    p_bau = EcologicalInterfaces.apply_action(p_d, EcologicalInterfaces.no_intervention)
    p_cor = EcologicalInterfaces.apply_action(p_d, :corridor)
    o_bau = EcologicalInterfaces.outcome(p_bau,
                                         EcologicalInterfaces.simulate(p_bau;
                                                                       rng=Xoshiro(1)))
    o_cor = EcologicalInterfaces.outcome(p_cor,
                                         EcologicalInterfaces.simulate(p_cor;
                                                                       rng=Xoshiro(1)))
    @test o_cor.expected_occupied_area >= o_bau.expected_occupied_area
end
