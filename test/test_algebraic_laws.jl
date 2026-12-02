@testset "Algebraic and categorical laws (ADR 0009)" begin
    xs = collect(0.5:1.0:11.5)
    ys = collect(0.5:1.0:11.5)
    ny, nx = length(ys), length(xs)
    temp = [12.0 + 0.4 * xs[j] - 0.6 * ys[i] for i in 1:ny, j in 1:nx]
    rain = [900.0 - 15.0 * xs[j] + 20.0 * ys[i] for i in 1:ny, j in 1:nx]
    mask = trues(ny, nx)
    mask[1, 1] = false
    V = EnvironmentalGrid(xs, ys, (; temp, rain); mask, crs = "EPSG:3857")

    # 1. Presheaf identity law: res^V_V(V) == V
    @test restrict_grid(V, (first(V.xs), last(V.xs)), (first(V.ys), last(V.ys))) == V

    # 2. Presheaf composition law: res^U_W ∘ res^V_U == res^V_W for W ⊆ U ⊆ V
    U_x, U_y = (2.0, 10.0), (1.0, 9.0)
    W_x, W_y = (4.0, 8.0), (3.0, 7.0)
    U = restrict_grid(V, U_x, U_y)
    @test restrict_grid(U, W_x, W_y) == restrict_grid(V, W_x, W_y)

    # 3. Climate-pullback naturality: restrict_grid then predict == predict then slice
    quad = background_quadrature(V)
    rng = Xoshiro(91)
    y_pa = Float64[
        rand(rng) <
            1.0 / (
                1.0 +
                exp(-(0.2 * quad.covariates[q, 1] - 0.002 * quad.covariates[q, 2] - 0.5))
            ) ?
            1.0 : 0.0 for q in 1:size(quad.covariates, 1)
    ]
    pa_mod = fit_pa_sdm(quad.covariates, y_pa; covariate_names = [:temp, :rain])
    pred_V = spatial_predict(pa_mod, V; type = :response)
    pred_U = spatial_predict(pa_mod, U; type = :response)
    ix_U = findall(x -> U_x[1] <= x <= U_x[2], V.xs)
    iy_U = findall(y -> U_y[1] <= y <= U_y[2], V.ys)
    # Exact naturality on every valid cell of U
    @test isequal(pred_U.values, pred_V.values[iy_U, ix_U])

    # 4. Exact MaxEnt ≡ IPPP equivalence & quadrature-weight scaling invariance
    X_pres = quad.covariates[findall(==(1.0), y_pa), :]
    m = size(X_pres, 1)
    ippp = fit_ippp(
        X_pres, quad.covariates, quad.weights; lambda = 1.5, standardize = true,
        covariate_names = [:temp, :rain]
    )
    me = fit_maxent(
        X_pres, quad.covariates, quad.weights; lambda = 1.5 / m, standardize = true,
        covariate_names = [:temp, :rain]
    )
    # Scaling quadrature weights by any positive constant c > 0 leaves MaxEnt β and relative intensity invariant
    me_scaled = fit_maxent(
        X_pres, quad.covariates, 7.3 .* quad.weights; lambda = 1.5 / m,
        standardize = true, covariate_names = [:temp, :rain]
    )
    @test ippp.beta ≈ me.beta atol = 1.0e-7
    @test me.beta ≈ me_scaled.beta atol = 1.0e-8
    @test ippp.alpha ≈ log(m) - me.log_Z atol = 1.0e-7
    @test predict_suitability(ippp, quad.covariates; type = :relative) ≈
        predict_suitability(me_scaled, quad.covariates; type = :relative) atol = 1.0e-7

    # 5. IntegratedSDM cospan Fisher-information monotonicity (Loewner order)
    # Adding the PO stream strictly increases Fisher information on shared ecological niche β
    road = [0.4 * temp[i, j] + 0.01 * rain[i, j] for i in 1:ny, j in 1:nx]
    g_isdm = EnvironmentalGrid(
        xs, ys,
        (;
            temp = (temp .- mean(temp)) ./ std(temp),
            rain = (rain .- mean(rain)) ./ std(rain),
            road = (road .- mean(road)) ./ std(road),
        )
    )
    sim = simulate_isdm(
        g_isdm, [0.9, -0.7], [1.1]; env_layers = [:temp, :rain],
        bias_layers = [:road], alpha_pa = -0.6, alpha_po = 0.2, n_pa = 100,
        rng = Xoshiro(55)
    )
    pa_only = fit_pa_sdm(
        sim.pa_env, sim.pa_y; link = :cloglog, offset = log.(sim.pa_area),
        covariate_names = [:temp, :rain]
    )
    isdm = fit_isdm(
        sim.po_env, sim.po_bias, sim.bg_env, sim.bg_bias, sim.bg_weights,
        sim.pa_env, sim.pa_y; pa_area = sim.pa_area,
        env_names = [:temp, :rain], bias_names = [:road]
    )
    # Asymptotic variance of ecological niche slopes decreases when fusing PO + PA
    @test all(isdm.se[3:4] .< pa_only.se[2:3])

    # 6. Niche overlap metric axioms: symmetry, reflexivity, positive scale invariance
    p_vec = abs.(vec(pred_V.values[V.mask])) .+ 0.01
    q_vec = reverse(p_vec)
    ov_pp = niche_overlap(p_vec, p_vec)
    ov_pq = niche_overlap(p_vec, q_vec)
    ov_qp = niche_overlap(q_vec, p_vec)
    ov_sc = niche_overlap(3.7 .* p_vec, 0.2 .* q_vec)
    @test ov_pp.D ≈ 1.0 atol = 1.0e-12
    @test ov_pp.I ≈ 1.0 atol = 1.0e-12
    @test ov_pp.hellinger ≈ 0.0 atol = 1.0e-12
    @test ov_pq.D ≈ ov_qp.D && ov_pq.I ≈ ov_qp.I
    @test ov_pq.D ≈ ov_sc.D && ov_pq.I ≈ ov_sc.I

    # 7. ResilienceCore.CoarseningBound identity & triangle inequality composition
    cb_1 = ResilienceCore.coarsening_bound(pa_mod, V, 1; fine_model = :g1, coarse_model = :g1)
    @test cb_1.error_bound == 0.0
    cb_12 = ResilienceCore.coarsening_bound(pa_mod, V, 2; fine_model = :g1, coarse_model = :g2)
    V2 = coarsen_grid(V, 2)
    cb_24 = ResilienceCore.coarsening_bound(pa_mod, V2, 2; fine_model = :g2, coarse_model = :g4)
    cb_chain = ResilienceCore.compose_bounds(cb_12, cb_24)
    @test cb_chain.error_bound ≈ cb_12.error_bound + cb_24.error_bound atol = 1.0e-12
    @test cb_chain.fine_model === :g1 && cb_chain.coarse_model === :g4
end
