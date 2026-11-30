#!/usr/bin/env python3
"""Independent Python/SciPy numerical reference generator for EcologicalDistributionModels.jl.

Computes reference solutions directly from the textbook likelihood and evaluation formulas
using numpy + scipy.optimize / scipy.stats (sharing zero code with the Julia package), and
writes test/fixtures/validation/py_sdm_reference.json.
"""

import json
import os
import sys
import numpy as np
from scipy import optimize, special, stats


def logsumexp_weighted(eta, log_w):
    return float(special.logsumexp(eta + log_w))


def central_hessian(func, x, eps=1e-5):
    x = np.asarray(x, dtype=float)
    p = len(x)
    H = np.zeros((p, p), dtype=float)
    f0 = func(x)
    for i in range(p):
        ei = np.zeros(p)
        ei[i] = eps
        H[i, i] = (func(x + ei) - 2.0 * f0 + func(x - ei)) / (eps ** 2)
        for j in range(i + 1, p):
            ej = np.zeros(p)
            ej[j] = eps
            val = (
                func(x + ei + ej)
                - func(x + ei - ej)
                - func(x - ei + ej)
                + func(x - ei - ej)
            ) / (4.0 * eps ** 2)
            H[i, j] = val
            H[j, i] = val
    return H


def log_cloglog_p(eta):
    eta_c = np.clip(eta, -36.0, 36.0)
    a = np.exp(eta_c)
    return np.where(a < np.log(2.0), np.log(-np.expm1(-a)), np.log1p(-np.exp(-a)))


def log1m_cloglog_p(eta):
    return -np.exp(np.clip(eta, -36.0, 36.0))


def log_logistic(eta):
    return -np.logaddexp(0.0, -eta)


def log1m_logistic(eta):
    return -np.logaddexp(0.0, eta)


def main():
    out_path = "test/fixtures/validation/py_sdm_reference.json"
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    rng = np.random.default_rng(20261130)

    # --------------------------------------------------------------------------
    # 1. Berman-Turner IPPP & MaxEnt exact equivalence (with non-uniform weights)
    # --------------------------------------------------------------------------
    Q = 180
    X_bg = rng.normal(size=(Q, 2))
    w_bg = rng.uniform(0.5, 2.5, size=Q)
    log_w = np.log(w_bg)
    beta_true = np.array([0.85, -0.65])
    probs_bg = w_bg * np.exp(X_bg @ beta_true)
    probs_bg /= probs_bg.sum()
    m_pres = 75
    idx_p = rng.choice(Q, size=m_pres, replace=True, p=probs_bg)
    X_pres = X_bg[idx_p] + rng.normal(0.0, 0.12, size=(m_pres, 2))
    lam_ippp = 0.75
    lam_maxent = lam_ippp / m_pres

    def ippp_nll(theta):
        a = theta[0]
        b = theta[1:]
        lz = logsumexp_weighted(X_bg @ b, log_w)
        ll = m_pres * a + np.sum(X_pres @ b) - np.exp(a + lz)
        return -(ll - 0.5 * lam_ippp * np.sum(b ** 2))

    res_ippp = optimize.minimize(
        ippp_nll,
        np.array([np.log(m_pres / np.sum(w_bg)), 0.0, 0.0]),
        method="BFGS",
        options={"gtol": 1e-11},
    )
    theta_ippp = res_ippp.x
    H_ippp = central_hessian(ippp_nll, theta_ippp)
    vcov_ippp = np.linalg.inv(H_ippp)
    se_ippp = np.sqrt(np.diag(vcov_ippp))

    def maxent_nobj(b):
        lz = logsumexp_weighted(X_bg @ b, log_w)
        return lz - np.mean(X_pres @ b) + 0.5 * lam_maxent * np.sum(b ** 2)

    res_me = optimize.minimize(
        maxent_nobj, np.zeros(2), method="BFGS", options={"gtol": 1e-11}
    )
    beta_me = res_me.x
    H_me = central_hessian(lambda b: m_pres * maxent_nobj(b), beta_me)
    se_me = np.sqrt(np.diag(np.linalg.inv(H_me)))

    eta_bg = X_bg @ beta_me
    log_Z = logsumexp_weighted(eta_bg, log_w)
    p_bg = np.exp(eta_bg + log_w - log_Z)
    eta_offset = float(np.dot(p_bg, eta_bg))
    entropy = float(-np.sum(p_bg * np.log(p_bg)))
    alpha_equiv = float(np.log(m_pres) - log_Z)
    ll_ippp = float(
        m_pres * theta_ippp[0]
        + np.sum(X_pres @ theta_ippp[1:])
        - np.exp(theta_ippp[0] + logsumexp_weighted(X_bg @ theta_ippp[1:], log_w))
    )
    X_probe = np.array([[-1.5, 1.0], [-0.5, 0.2], [0.0, 0.0], [0.8, -0.6], [1.6, -1.2]])
    eta_probe = X_probe @ beta_me
    me_cloglog = (-np.expm1(-np.exp(eta_probe - eta_offset))).tolist()
    me_logistic = special.expit(eta_probe - eta_offset).tolist()
    me_raw = np.exp(eta_probe - log_Z).tolist()
    me_rel = np.exp(eta_probe - log_Z + np.log(np.sum(w_bg))).tolist()

    # --------------------------------------------------------------------------
    # 2. Fithian et al. (2015) Integrated SDM (PO + PA joint likelihood)
    # --------------------------------------------------------------------------
    Q_isdm = 160
    X_bg_i = rng.normal(size=(Q_isdm, 2))
    Z_bg_i = rng.normal(size=(Q_isdm, 1))
    w_bg_i = rng.uniform(0.8, 1.4, size=Q_isdm)
    log_w_i = np.log(w_bg_i)

    alpha_pa_t, alpha_po_t = -0.6, 0.2
    beta_t = np.array([1.1, -0.8])
    gamma_t = np.array([1.2])

    lam_po_q = w_bg_i * np.exp(alpha_po_t + X_bg_i @ beta_t + Z_bg_i @ gamma_t)
    counts_po = rng.poisson(lam_po_q)
    po_idx = np.repeat(np.arange(Q_isdm), counts_po)
    X_po_i = X_bg_i[po_idx]
    Z_po_i = Z_bg_i[po_idx]
    m_po_i = len(po_idx)

    n_pa_i = 90
    pa_idx = rng.integers(0, Q_isdm, size=n_pa_i)
    X_pa_i = X_bg_i[pa_idx]
    area_pa_i = rng.uniform(0.6, 1.8, size=n_pa_i)
    log_area_i = np.log(area_pa_i)
    p_pa_i = -np.expm1(-np.exp(alpha_pa_t + X_pa_i @ beta_t + log_area_i))
    y_pa_i = (rng.uniform(size=n_pa_i) < p_pa_i).astype(float)

    def isdm_nll(theta):
        a_pa, a_po = theta[0], theta[1]
        b = theta[2:4]
        g = theta[4:5]
        lz = logsumexp_weighted(X_bg_i @ b + Z_bg_i @ g, log_w_i)
        ll_po = m_po_i * a_po + np.sum(X_po_i @ b) + np.sum(Z_po_i @ g) - np.exp(a_po + lz)
        eta_pa = a_pa + X_pa_i @ b + log_area_i
        ll_pa = np.sum(y_pa_i * log_cloglog_p(eta_pa) + (1.0 - y_pa_i) * log1m_cloglog_p(eta_pa))
        return -(ll_po + ll_pa)

    res_isdm = optimize.minimize(
        isdm_nll, np.array([-0.5, 0.0, 0.0, 0.0, 0.0]), method="BFGS", options={"gtol": 1e-11}
    )
    theta_isdm = res_isdm.x
    H_isdm = central_hessian(isdm_nll, theta_isdm)
    se_isdm = np.sqrt(np.diag(np.linalg.inv(H_isdm)))
    bc_suit = (-np.expm1(-np.exp(theta_isdm[0] + X_probe @ theta_isdm[2:4]))).tolist()

    # --------------------------------------------------------------------------
    # 3. Detection-Corrected Occupancy-SDM (with missing visits)
    # --------------------------------------------------------------------------
    S_occ, K_occ = 80, 4
    X_occ = rng.normal(size=(S_occ, 2))
    X_det = rng.normal(size=(S_occ, K_occ, 1))
    psi_true = special.expit(-0.2 + 1.2 * X_occ[:, 0] - 0.8 * X_occ[:, 1])
    z_true = (rng.uniform(size=S_occ) < psi_true).astype(int)
    p_det_true = special.expit(0.3 + 0.7 * X_det[:, :, 0])
    Y_occ = np.zeros((S_occ, K_occ), dtype=int)
    for i in range(S_occ):
        for j in range(K_occ):
            if z_true[i] == 1 and rng.uniform() < p_det_true[i, j]:
                Y_occ[i, j] = 1
    # Mark 10% of visits as missing (-1)
    miss_mask = rng.uniform(size=(S_occ, K_occ)) < 0.1
    miss_mask[:, 0] = False  # keep at least 1 visit per site
    Y_occ[miss_mask] = -1

    def occ_nll(theta):
        ao = theta[0]
        bo = theta[1:3]
        ad = theta[3]
        bd = theta[4:5]
        eta_psi = ao + X_occ @ bo
        ll = 0.0
        for i in range(S_occ):
            lpsi = log_logistic(eta_psi[i])
            l1mpsi = log1m_logistic(eta_psi[i])
            ldet = 0.0
            ever = False
            for j in range(K_occ):
                yij = Y_occ[i, j]
                if yij < 0:
                    continue
                if yij == 1:
                    ever = True
                eta_p = ad + X_det[i, j, 0] * bd[0]
                ldet += log_logistic(eta_p) if yij == 1 else log1m_logistic(eta_p)
            if ever:
                ll += lpsi + ldet
            else:
                ll += np.logaddexp(lpsi + ldet, l1mpsi)
        return -ll

    res_occ = optimize.minimize(
        occ_nll, np.zeros(5), method="BFGS", options={"gtol": 1e-11}
    )
    theta_occ = res_occ.x
    H_occ = central_hessian(occ_nll, theta_occ)
    se_occ = np.sqrt(np.diag(np.linalg.inv(H_occ)))
    occ_pred_probe = special.expit(theta_occ[0] + X_probe @ theta_occ[1:3]).tolist()

    # --------------------------------------------------------------------------
    # 4. Evaluation metrics: PR-AUC, TSS, Brier, Niche Overlap, Mahalanobis
    # --------------------------------------------------------------------------
    y_ev = np.array([1, 1, 0, 1, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 1, 0, 0, 0], dtype=float)
    p_ev = np.array([0.92, 0.85, 0.78, 0.78, 0.65, 0.61, 0.55, 0.50, 0.48, 0.44,
                     0.40, 0.38, 0.31, 0.25, 0.22, 0.18, 0.15, 0.10, 0.08, 0.04])

    # Average precision (exact tied-threshold grouping)
    order = np.argsort(-p_ev)
    n_pos = int(np.sum(y_ev == 1.0))
    n_neg = len(y_ev) - n_pos
    tp = fp = 0.0
    prev_r = 0.0
    ap = 0.0
    best_tss = -2.0
    best_thr = 0.0
    i = 0
    while i < len(y_ev):
        s = p_ev[order[i]]
        while i < len(y_ev) and p_ev[order[i]] == s:
            if y_ev[order[i]] == 1.0:
                tp += 1.0
            else:
                fp += 1.0
            i += 1
        rec = tp / n_pos
        prec = tp / (tp + fp)
        ap += (rec - prev_r) * prec
        prev_r = rec
        spec = (n_neg - fp) / n_neg
        cur_tss = rec + spec - 1.0
        if cur_tss > best_tss:
            best_tss = cur_tss
            best_thr = float(s)

    brier = float(np.mean((y_ev - p_ev) ** 2))

    # Niche overlap (Schoener's D, Warren's I, Hellinger)
    raw_p = np.array([0.1, 0.5, 0.8, 0.9, 0.4, 0.2, 0.05, 0.7])
    raw_q = np.array([0.2, 0.3, 0.7, 0.6, 0.8, 0.5, 0.1, 0.4])
    pn = raw_p / np.sum(raw_p)
    qn = raw_q / np.sum(raw_q)
    schoener_D = float(1.0 - 0.5 * np.sum(np.abs(pn - qn)))
    hellinger_sq = float(np.sum((np.sqrt(pn) - np.sqrt(qn)) ** 2))
    warren_I = float(1.0 - 0.5 * hellinger_sq)
    hellinger = float(np.sqrt(hellinger_sq))

    # Mahalanobis novelty
    ref_m = rng.normal(loc=[10.0, 500.0, 300.0], scale=[3.0, 120.0, 80.0], size=(50, 3))
    proj_m = np.array([
        [10.0, 500.0, 300.0],
        [16.0, 750.0, 450.0],
        [22.0, 200.0, 600.0],
        [4.0, 480.0, 290.0],
    ])
    mu_m = np.mean(ref_m, axis=0)
    cov_m = np.cov(ref_m, rowvar=False, ddof=1)
    inv_cov_m = np.linalg.inv(cov_m)
    diffs = proj_m - mu_m
    d2_m = np.einsum("ij,jk,ik->i", diffs, inv_cov_m, diffs)
    dist_m = np.sqrt(d2_m)
    pval_m = stats.chi2.sf(d2_m, df=3)

    payload = {
        "provenance": {
            "script": "validation/scipy_sdm_reference.py",
            "python_version": sys.version.split()[0],
            "numpy_version": np.__version__,
            "scipy_version": stats.__name__ and __import__("scipy").__version__,
        },
        "ippp_maxent": {
            "X_pres": X_pres.tolist(),
            "X_bg": X_bg.tolist(),
            "w_bg": w_bg.tolist(),
            "X_probe": X_probe.tolist(),
            "lambda_ippp": lam_ippp,
            "lambda_maxent": lam_maxent,
            "ippp_coef": theta_ippp.tolist(),
            "ippp_se": se_ippp.tolist(),
            "ippp_loglik": ll_ippp,
            "maxent_beta": beta_me.tolist(),
            "maxent_se": se_me.tolist(),
            "alpha_equiv": alpha_equiv,
            "entropy": entropy,
            "eta_offset": eta_offset,
            "cloglog": me_cloglog,
            "logistic": me_logistic,
            "raw": me_raw,
            "relative": me_rel,
        },
        "isdm": {
            "X_po": X_po_i.tolist(),
            "Z_po": Z_po_i.tolist(),
            "X_bg": X_bg_i.tolist(),
            "Z_bg": Z_bg_i.tolist(),
            "w_bg": w_bg_i.tolist(),
            "X_pa": X_pa_i.tolist(),
            "y_pa": y_pa_i.tolist(),
            "area_pa": area_pa_i.tolist(),
            "X_probe": X_probe.tolist(),
            "coef": theta_isdm.tolist(),
            "se": se_isdm.tolist(),
            "loglik": float(-res_isdm.fun),
            "bias_corrected_suitability": bc_suit,
        },
        "occupancy_sdm": {
            "Y": Y_occ.tolist(),
            "X_occ": X_occ.tolist(),
            "X_det": X_det.tolist(),
            "X_probe": X_probe.tolist(),
            "coef": theta_occ.tolist(),
            "se": se_occ.tolist(),
            "loglik": float(-res_occ.fun),
            "pred_probe": occ_pred_probe,
        },
        "metrics": {
            "y": y_ev.tolist(),
            "pred": p_ev.tolist(),
            "pr_auc": float(ap),
            "tss_opt": float(best_tss),
            "tss_threshold": best_thr,
            "brier": brier,
            "raw_p": raw_p.tolist(),
            "raw_q": raw_q.tolist(),
            "schoener_D": schoener_D,
            "warren_I": warren_I,
            "hellinger": hellinger,
            "mahal_ref": ref_m.tolist(),
            "mahal_proj": proj_m.tolist(),
            "mahal_dist": dist_m.tolist(),
            "mahal_pval": pval_m.tolist(),
        },
    }

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print("Wrote", out_path)
    print(f"  IPPP vs MaxEnt |beta diff|: {np.max(np.abs(theta_ippp[1:] - beta_me)):.3e}")
    print(f"  ISDM logLik: {-res_isdm.fun:.6f}, coef: {np.round(theta_isdm, 4)}")
    print(f"  Occupancy-SDM logLik: {-res_occ.fun:.6f}, coef: {np.round(theta_occ, 4)}")
    print(f"  PR-AUC: {ap:.6f}, TSS*: {best_tss:.6f} @ {best_thr}, Brier: {brier:.6f}")
    print(f"  Schoener D: {schoener_D:.6f}, Warren I: {warren_I:.6f}")


if __name__ == "__main__":
    main()
