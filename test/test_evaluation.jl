@testset "Evaluation, Spatial Block CV, Extrapolation, Range Dynamics, and Ensembles" begin
    # 1. Core discrimination & calibration metrics
    y = [1, 1, 1, 1, 0, 0, 0, 0]
    p_perf = [0.95, 0.85, 0.75, 0.65, 0.35, 0.25, 0.15, 0.05]
    @test roc_auc(y, p_perf) ≈ 1.0
    @test pr_auc(y, p_perf) ≈ 1.0
    @test tss(y, p_perf).tss ≈ 1.0
    @test brier_score(y, [1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0]) ≈ 0.0
    @test roc_auc(y, fill(0.5, 8)) ≈ 0.5

    # Calibration slope recovers ~0 intercept and ~1 slope on well-calibrated probabilities
    rng = Xoshiro(2026)
    lp = randn(rng, 400) .* 1.5
    p_cal = 1.0 ./ (1.0 .+ exp.(-lp))
    y_cal = Float64[rand(rng) < p_cal[i] ? 1.0 : 0.0 for i in 1:400]
    cal = calibration_slope(y_cal, p_cal)
    @test abs(cal.intercept) < 0.3
    @test abs(cal.slope - 1.0) < 0.25

    # Continuous Boyce Index
    fit_bg = collect(range(0.01, 0.99; length = 400))
    obs_hi = clamp.(0.5 .+ 0.45 .* rand(Xoshiro(12), 80), 0.01, 0.99)
    cbi_res = continuous_boyce_index(fit_bg, obs_hi)
    @test cbi_res.cbi > 0.7

    # 2. Roberts et al. (2017): Spatial block CV vs Random CV on spatially structured data
    rng_cv = Xoshiro(77)
    n_cv = 240
    coords = hcat(rand(rng_cv, n_cv) .* 10.0, rand(rng_cv, n_cv) .* 10.0)
    # True niche depends smoothly on x1, PLUS a strong spatial hotspot omitted from X
    x1 = (coords[:, 1] .- 5.0) ./ 3.0 .+ 0.3 .* randn(rng_cv, n_cv)
    x2 = (coords[:, 2] .- 5.0) ./ 3.0 .+ 0.3 .* randn(rng_cv, n_cv)
    # Purely spatial spline-like coordinate features that overfit locally under random CV
    X_cv = hcat(x1, x2, sin.(coords[:, 1]), cos.(coords[:, 2]))
    y_cv = Float64[
        rand(rng_cv) <
            1.0 / (1.0 + exp(-(0.8 * x1[i] + 1.5 * sin(coords[i, 1])))) ?
            1.0 : 0.0 for i in 1:n_cv
    ]

    sb_folds = spatial_block_folds(coords, 4, 4; nfolds = 5, rng = Xoshiro(1))
    eb_folds = environmental_block_folds(X_cv, 5; rng = Xoshiro(1))
    bloo_folds = buffered_loo_folds(coords[1:30, :], 2.0)
    @test sort(unique(sb_folds)) == [1, 2, 3, 4, 5]
    @test sort(unique(eb_folds)) == [1, 2, 3, 4, 5]
    @test length(bloo_folds) == 30
    # Verify exclusion buffer holds for every buffered LOO split
    for (i, sp) in enumerate(bloo_folds)
        for j in sp.train
            @test hypot(coords[i, 1] - coords[j, 1], coords[i, 2] - coords[j, 2]) > 2.0
        end
    end

    cv_sb = cross_validate_sdm(
        (Xtr, ytr) -> fit_pa_sdm(Xtr, ytr; lambda = 1.0e-2),
        coords, X_cv, y_cv, sb_folds
    )
    cv_eb = cross_validate_sdm(
        (Xtr, ytr) -> fit_pa_sdm(Xtr, ytr; lambda = 1.0e-2),
        coords, X_cv, y_cv, eb_folds
    )
    cv_bloo = cross_validate_sdm(
        (Xtr, ytr) -> fit_pa_sdm(Xtr, ytr; lambda = 0.1),
        coords[1:30, :], X_cv[1:30, :], y_cv[1:30], bloo_folds
    )
    @test cv_sb isa CVResult && 0.5 < cv_sb.auc <= 1.0
    @test cv_eb isa CVResult && isfinite(cv_eb.auc)
    @test cv_bloo isa CVResult && isfinite(cv_bloo.brier)
    @test occursin("CVResult", sprint(show, MIME("text/plain"), cv_sb))

    # 3. MESS & Mahalanobis novelty on grids
    xs = collect(0.5:1.0:11.5)
    ys = collect(0.5:1.0:11.5)
    ny, nx = length(ys), length(xs)
    t_now = [20.0 - 0.8 * ys[i] for i in 1:ny, j in 1:nx]
    p_now = [900.0 + 20.0 * xs[j] for i in 1:ny, j in 1:nx]
    g_now = EnvironmentalGrid(xs, ys, (; temp = t_now, precip = p_now))
    # +4 °C climate warming creates novel hot cells in the south!
    g_warm = EnvironmentalGrid(xs, ys, (; temp = t_now .+ 4.0, precip = p_now))
    m_res = mess_surface(g_now, g_warm)
    @test m_res isa MESSResult
    @test m_res.fraction_novel > 0.25
    @test m_res.mess[1, 1] < 0.0
    @test m_res.most_dissimilar[1, 1] === :temp
    mah = mahalanobis_novelty(g_now, g_warm)
    @test size(mah.distance) == (ny, nx)
    @test all(x -> isfinite(x) && x >= 0.0, mah.distance)
    @test all(x -> 0.0 <= x <= 1.0, mah.p_value)

    # 4. Range dynamics & northward shift under warming
    # Species prefers cool temperatures around temp = 14 °C -> warming shifts range north (+y)!
    suit_now = [exp(-0.5 * ((t_now[i, j] - 14.0) / 2.0)^2) for i in 1:ny, j in 1:nx]
    suit_warm = [exp(-0.5 * ((t_now[i, j] + 4.0 - 14.0) / 2.0)^2) for i in 1:ny, j in 1:nx]
    pred_now = SpatialPrediction(g_now, suit_now, nothing, :cloglog, :test)
    pred_warm = SpatialPrediction(g_warm, suit_warm, nothing, :cloglog, :test)
    rm = range_metrics(pred_now, pred_warm; threshold = 0.5)
    @test rm.current.aoo > 0.0 && rm.current.eoo > 0.0
    # Centroid shifts due North (+y => bearing ≈ 0° or 360°, truncated by north edge at 11.5)
    @test rm.future.centroid[2] > rm.current.centroid[2] + 2.5
    @test rm.centroid_shift_distance > 2.5
    @test rm.centroid_shift_bearing < 15.0 || rm.centroid_shift_bearing > 345.0
    @test 0.0 < rm.overlap.D < 1.0 && 0.0 < rm.overlap.I < 1.0

    # 5. Permutation importance, response curve, and SDMEnsemble
    m1 = fit_pa_sdm(X_cv[:, 1:2], y_cv; link = :logit, covariate_names = [:x1, :x2])
    m2 = fit_pa_sdm(X_cv[:, 1:2], y_cv; link = :cloglog, covariate_names = [:x1, :x2])
    pi_res = permutation_importance(m1, X_cv[:, 1:2], y_cv; n_perm = 15, rng = Xoshiro(3))
    @test length(pi_res.names) == 2
    @test pi_res.raw_drop[1] > pi_res.raw_drop[2]
    rc = response_curve(m1, X_cv[:, 1:2], :x1; n_grid = 25)
    @test rc.variable === :x1 && length(rc.grid) == 25 && length(rc.response) == 25
    @test rc.response[end] > rc.response[1]

    ens_u = SDMEnsemble([m1, m2]; method = :uniform)
    ens_aic = SDMEnsemble([m1, m2]; method = :aic)
    @test sum(ens_u.weights) ≈ 1.0 && sum(ens_aic.weights) ≈ 1.0
    μ_e, σ_e = predict_suitability(ens_aic, X_cv[1:10, 1:2]; return_sd = true)
    @test length(μ_e) == 10 && all(>=(0.0), σ_e)
    g_ens = EnvironmentalGrid(
        collect(1.0:5.0), collect(1.0:5.0),
        (;
            x1 = [i - 3.0 for i in 1:5, j in 1:5],
            x2 = [j - 3.0 for i in 1:5, j in 1:5],
        )
    )
    sp_ens = spatial_predict(ens_aic, g_ens)
    @test sp_ens.se !== nothing && size(sp_ens.values) == (5, 5)
    @test occursin("SDMEnsemble", sprint(show, MIME("text/plain"), ens_aic))
end
