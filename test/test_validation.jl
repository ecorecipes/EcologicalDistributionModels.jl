# Pure-Julia cross-language validation suite reading provenance-stamped R & Python JSON
# fixtures (test/fixtures/validation/*.json). Requires neither R nor Python at test time!

using JSON: JSON

function _json_mat(rows)
    nr = length(rows)
    nc = length(rows[1])
    M = Matrix{Float64}(undef, nr, nc)
    for i in 1:nr, j in 1:nc
        M[i, j] = Float64(rows[i][j])
    end
    return M
end

function _json_arr3(slices)
    d1 = length(slices)
    d2 = length(slices[1])
    d3 = length(slices[1][1])
    A = Array{Float64, 3}(undef, d1, d2, d3)
    for i in 1:d1, j in 1:d2, k in 1:d3
        A[i, j, k] = Float64(slices[i][j][k])
    end
    return A
end

@testset "Cross-language validation against R (stats, pROC, dismo, ecospat, maxnet, mgcv, gllvm)" begin
    r_path = joinpath(@__DIR__, "fixtures", "validation", "r_sdm_reference.json")
    @test isfile(r_path)
    R = JSON.parsefile(r_path)

    # 1. stats::glm (logit & cloglog with offset) — exact MLE parity
    pa = R["pa_glm"]
    X_pa = _json_mat(pa["X"])
    log_area = Float64.(pa["log_area"])
    y_logit = Float64.(pa["y_logit"])
    y_cll = Float64.(pa["y_cloglog"])

    m_logit = fit_pa_sdm(X_pa, y_logit; link = :logit, standardize = false)
    ref_l = pa["logit"]
    @test m_logit.coef ≈ Float64.(ref_l["coef"]) atol = 1.0e-7
    @test m_logit.se ≈ Float64.(ref_l["se"]) atol = 1.0e-6
    @test m_logit.vcov ≈ _json_mat(ref_l["vcov"]) atol = 1.0e-6
    @test m_logit.loglik ≈ Float64(ref_l["loglik"]) atol = 1.0e-7
    @test m_logit.deviance ≈ Float64(ref_l["deviance"]) atol = 1.0e-7
    @test m_logit.null_deviance ≈ Float64(ref_l["null_deviance"]) atol = 1.0e-7
    @test m_logit.aic ≈ Float64(ref_l["aic"]) atol = 1.0e-7
    @test predict_suitability(m_logit, X_pa) ≈ Float64.(ref_l["fitted"]) atol = 1.0e-7

    m_cll = fit_pa_sdm(X_pa, y_cll; link = :cloglog, offset = log_area, standardize = false)
    ref_c = pa["cloglog"]
    # R stats::glm terminates on relative deviance change < 1e-12 (~2e-7 in coef, quadratic around MLE)
    @test m_cll.coef ≈ Float64.(ref_c["coef"]) atol = 1.0e-6
    # Note: cloglog is a non-canonical link, so observed Hessian SEs (ForwardDiff) and
    # expected Fisher information SEs (R stats::glm IRLS) differ by O(n^{-1/2}) (~0.006 here).
    @test m_cll.se ≈ Float64.(ref_c["se"]) atol = 0.01
    @test m_cll.loglik ≈ Float64(ref_c["loglik"]) atol = 1.0e-7
    @test m_cll.deviance ≈ Float64(ref_c["deviance"]) atol = 1.0e-7
    @test m_cll.null_deviance ≈ Float64(ref_c["null_deviance"]) atol = 1.0e-7
    @test m_cll.aic ≈ Float64(ref_c["aic"]) atol = 1.0e-7
    @test predict_suitability(m_cll, X_pa; offset = log_area) ≈ Float64.(ref_c["fitted"]) atol = 1.0e-6

    # 2. pROC::auc & PresenceAbsence sensitivity/specificity/TSS
    rt = R["roc_and_tss"]
    @test roc_auc(Float64.(rt["y1"]), Float64.(rt["p1"])) ≈ Float64(rt["auc1"]) atol = 1.0e-12
    @test roc_auc(Float64.(rt["y2"]), Float64.(rt["p2"])) ≈ Float64(rt["auc2"]) atol = 1.0e-12
    t05 = tss(Float64.(rt["y1"]), Float64.(rt["p1"]); threshold = 0.5)
    @test t05.sensitivity ≈ Float64(rt["sens_05"]) atol = 1.0e-12
    @test t05.specificity ≈ Float64(rt["spec_05"]) atol = 1.0e-12
    @test t05.tss ≈ Float64(rt["tss_05"]) atol = 1.0e-12

    # 3. dismo::mess — exact Elith et al. (2010) parity
    ms = R["mess"]
    res_mess = mess_surface(
        _json_mat(ms["ref"]), _json_mat(ms["proj"]);
        var_names = Symbol.(ms["var_names"])
    )
    @test res_mess.similarities ≈ _json_mat(ms["similarities"]) atol = 1.0e-10
    @test res_mess.mess ≈ Float64.(ms["rmess"]) atol = 1.0e-10

    # 4. ecospat::ecospat.boyce
    by = R["boyce"]
    cbi_g = continuous_boyce_index(
        Float64.(by["fit_bg"]), Float64.(by["obs_good"]);
        window_width = 0.1, n_steps = 100, rm_duplicate = true
    )
    cbi_f = continuous_boyce_index(
        Float64.(by["fit_bg"]), Float64.(by["obs_flat"]);
        window_width = 0.1, n_steps = 100, rm_duplicate = true
    )
    @test isapprox(cbi_g.cbi, Float64(by["cbi_good"]); atol = 0.05)
    @test isapprox(cbi_f.cbi, Float64(by["cbi_flat"]); atol = 0.08)

    # 5. maxnet::maxnet (linear features, near-unpenalised)
    mn = R["maxnet"]
    X_pr_mn = _json_mat(mn["X_pres"])
    X_bg_mn = _json_mat(mn["X_bg"])
    X_probe_mn = _json_mat(mn["X_probe"])
    me_mn = fit_maxent(
        X_pr_mn, X_bg_mn, ones(size(X_bg_mn, 1));
        classes = [:linear], standardize = false, lambda = 0.0
    )
    @test me_mn.beta ≈ Float64.(mn["betas"]) atol = 2.0e-3
    @test me_mn.entropy ≈ Float64(mn["entropy"]) atol = 2.0e-3
    @test predict_suitability(me_mn, X_probe_mn; type = :cloglog) ≈
        Float64.(mn["cloglog"]) atol = 2.0e-3
    @test predict_suitability(me_mn, X_probe_mn; type = :logistic) ≈
        Float64.(mn["logistic"]) atol = 2.0e-3
    @test predict_suitability(me_mn, X_probe_mn; type = :raw) ≈
        Float64.(mn["exponential"]) atol = 2.0e-4

    # 6. mgcv::gam (binomial REML thin-plate splines)
    gm = R["gam_sdm"]
    X_gm = _json_mat(gm["X"])
    y_gm = Float64.(gm["y"])
    X_probe_gm = _json_mat(gm["X_probe"])
    gam_fit = fit_gam_sdm(
        X_gm, y_gm; covariate_names = [:x1, :x2], link = :logit, k = 8,
        method = :REML, bs = :tp
    )
    @test isapprox(StatsAPI.loglikelihood(gam_fit), Float64(gm["loglik"]); atol = 0.15)
    p_gm, se_gm = predict_suitability(gam_fit, X_probe_gm; se = true)
    @test maximum(abs.(p_gm .- Float64.(gm["probe_pred"]))) < 0.02
    @test maximum(abs.(se_gm .- Float64.(gm["probe_se"]))) < 0.02

    # 7. gllvm::gllvm on published 1975 Dutch hunting spider dataset
    sp = R["spider_jsdm"]
    Y_sp = _json_mat(sp["abund"])
    X_sp = _json_mat(sp["X_std"])
    snames = Symbol.(sp["species_names"])
    enames = Symbol.(sp["env_names"])

    jsdm_sp = fit_jsdm(
        Y_sp, X_sp; n_latent = 2, family = :poisson,
        species_names = snames, covariate_names = enames,
        lambda = 0.0, max_iter = 1500, rng = Xoshiro(1)
    )
    ref_pva = sp["poisson_va"]
    # Variational marginal log-likelihood matches gllvm global VA optimum tightly (< 0.1!)
    @test isapprox(jsdm_sp.loglik, Float64(ref_pva["loglik"]); atol = 0.1)
    # Environmental slopes correlate strongly with gllvm::gllvm Xcoef (note gllvm stores S x p);
    # the two rare Arctosa species (cols 4, 5) have flat likelihood ridges at large slopes
    B_ref = permutedims(_json_mat(ref_pva["Xcoef"]), (2, 1))
    @test cor(vec(jsdm_sp.beta), vec(B_ref)) > 0.92
    common_sp = [1, 2, 3, 6, 7, 8, 9, 10, 11, 12]
    @test cor(vec(jsdm_sp.beta[:, common_sp]), vec(B_ref[:, common_sp])) > 0.99
    # Abiotic & residual correlation matrices correlate strongly with gllvm
    R_env_j = environmental_correlation(jsdm_sp, X_sp)
    R_res_j = residual_correlation(jsdm_sp)
    R_env_ref = _json_mat(ref_pva["env_cor"])
    R_res_ref = _json_mat(ref_pva["res_cor"])
    off_idx = [CartesianIndex(i, j) for i in 1:12, j in 1:12 if i < j]
    @test cor(R_env_j[off_idx], R_env_ref[off_idx]) > 0.99
    @test cor(R_res_j[off_idx], R_res_ref[off_idx]) > 0.95

    # Probit binary community vs gllvm probit VA & LA:
    # Collapsed Gauss-Hermite Gaussian VA (ours) is strictly tighter than Albert-Chib
    # mean-field VA (gllvm method="VA") and bounded by the Laplace marginal logLik ("LA")!
    ref_bva = sp["probit_va"]
    Y_pb = _json_mat(ref_bva["Y"])
    X_pb = _json_mat(ref_bva["X"])
    jsdm_bin = fit_jsdm(
        Y_pb, X_pb; n_latent = 2, family = :bernoulli,
        link = :probit, lambda = 0.0, max_iter = 1500, rng = Xoshiro(1)
    )
    @test jsdm_bin.loglik > Float64(ref_bva["loglik"])
    @test jsdm_bin.loglik < Float64(ref_bva["loglik_la"]) + 5.0
    B_bin_ref = permutedims(_json_mat(ref_bva["Xcoef"]), (2, 1))
    @test cor(vec(jsdm_bin.beta), vec(B_bin_ref)) > 0.95
    R_bin_tot = residual_correlation(jsdm_bin; include_error = true)
    R_bin_ref = _json_mat(ref_bva["res_cor"])
    R_bin_la_ref = _json_mat(ref_bva["res_cor_la"])
    off8 = [CartesianIndex(i, j) for i in 1:8, j in 1:8 if i < j]
    @test cor(R_bin_tot[off8], R_bin_ref[off8]) > 0.7
    @test cor(R_bin_tot[off8], R_bin_la_ref[off8]) > 0.7
end

@testset "Cross-language validation against Python / SciPy" begin
    py_path = joinpath(@__DIR__, "fixtures", "validation", "py_sdm_reference.json")
    @test isfile(py_path)
    P = JSON.parsefile(py_path)

    # 1. Berman-Turner IPPP & MaxEnt exact equivalence
    im = P["ippp_maxent"]
    X_pres = _json_mat(im["X_pres"])
    X_bg = _json_mat(im["X_bg"])
    w_bg = Float64.(im["w_bg"])
    X_probe = _json_mat(im["X_probe"])

    ippp = fit_ippp(
        X_pres, X_bg, w_bg; classes = [:linear], standardize = false,
        lambda = Float64(im["lambda_ippp"])
    )
    me = fit_maxent(
        X_pres, X_bg, w_bg; classes = [:linear], standardize = false,
        lambda = Float64(im["lambda_maxent"])
    )
    @test ippp.coef ≈ Float64.(im["ippp_coef"]) atol = 1.0e-7
    @test ippp.se ≈ Float64.(im["ippp_se"]) atol = 1.0e-5
    @test ippp.loglik ≈ Float64(im["ippp_loglik"]) atol = 1.0e-7
    @test me.beta ≈ Float64.(im["maxent_beta"]) atol = 1.0e-7
    @test me.se ≈ Float64.(im["maxent_se"]) atol = 1.0e-5
    @test ippp.alpha ≈ Float64(im["alpha_equiv"]) atol = 1.0e-7
    @test me.entropy ≈ Float64(im["entropy"]) atol = 1.0e-7
    @test predict_suitability(me, X_probe; type = :cloglog) ≈ Float64.(im["cloglog"]) atol = 1.0e-7
    @test predict_suitability(me, X_probe; type = :logistic) ≈ Float64.(im["logistic"]) atol = 1.0e-7
    @test predict_suitability(me, X_probe; type = :raw) ≈ Float64.(im["raw"]) atol = 1.0e-7
    @test predict_suitability(me, X_probe; type = :relative) ≈ Float64.(im["relative"]) atol = 1.0e-7

    # 2. Integrated SDM (Fithian et al. 2015)
    is_ref = P["isdm"]
    isdm = fit_isdm(
        _json_mat(is_ref["X_po"]), _json_mat(is_ref["Z_po"]),
        _json_mat(is_ref["X_bg"]), _json_mat(is_ref["Z_bg"]),
        Float64.(is_ref["w_bg"]), _json_mat(is_ref["X_pa"]),
        Float64.(is_ref["y_pa"]); pa_area = Float64.(is_ref["area_pa"])
    )
    @test isdm.coef ≈ Float64.(is_ref["coef"]) atol = 1.0e-6
    @test isdm.se ≈ Float64.(is_ref["se"]) atol = 1.0e-4
    @test isdm.loglik ≈ Float64(is_ref["loglik"]) atol = 1.0e-6
    @test bias_corrected_suitability(isdm, _json_mat(is_ref["X_probe"])) ≈
        Float64.(is_ref["bias_corrected_suitability"]) atol = 1.0e-6

    # 3. Occupancy-SDM (Kéry et al. 2010) with missing visits
    oc_ref = P["occupancy_sdm"]
    occ = fit_occupancy_sdm(
        _json_mat(oc_ref["Y"]), _json_mat(oc_ref["X_occ"]);
        X_det = _json_arr3(oc_ref["X_det"])
    )
    @test occ.coef ≈ Float64.(oc_ref["coef"]) atol = 1.0e-6
    @test occ.se ≈ Float64.(oc_ref["se"]) atol = 1.0e-4
    @test occ.loglik ≈ Float64(oc_ref["loglik"]) atol = 1.0e-6
    @test predict_suitability(occ, _json_mat(oc_ref["X_probe"])) ≈
        Float64.(oc_ref["pred_probe"]) atol = 1.0e-6

    # 4. PR-AUC, TSS, Brier, Niche Overlap, Mahalanobis novelty
    mt = P["metrics"]
    y_ev = Float64.(mt["y"])
    p_ev = Float64.(mt["pred"])
    @test pr_auc(y_ev, p_ev) ≈ Float64(mt["pr_auc"]) atol = 1.0e-12
    t_opt = tss(y_ev, p_ev)
    @test t_opt.tss ≈ Float64(mt["tss_opt"]) atol = 1.0e-12
    @test t_opt.threshold ≈ Float64(mt["tss_threshold"]) atol = 1.0e-12
    @test brier_score(y_ev, p_ev) ≈ Float64(mt["brier"]) atol = 1.0e-12

    ov = niche_overlap(Float64.(mt["raw_p"]), Float64.(mt["raw_q"]))
    @test ov.D ≈ Float64(mt["schoener_D"]) atol = 1.0e-12
    @test ov.I ≈ Float64(mt["warren_I"]) atol = 1.0e-12
    @test ov.hellinger ≈ Float64(mt["hellinger"]) atol = 1.0e-12

    mah = mahalanobis_novelty(
        _json_mat(mt["mahal_ref"]), _json_mat(mt["mahal_proj"]);
        ridge = 0.0
    )
    @test mah.distance ≈ Float64.(mt["mahal_dist"]) atol = 1.0e-10
    @test mah.p_value ≈ Float64.(mt["mahal_pval"]) atol = 1.0e-10
end
