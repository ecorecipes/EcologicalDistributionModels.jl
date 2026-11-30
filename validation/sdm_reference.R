#!/usr/bin/env Rscript
# Cross-language numerical reference generator for EcologicalDistributionModels.jl.
#
# Compares only public numerical outputs of established CRAN packages (stats, maxnet,
# dismo, ecospat, pROC, PresenceAbsence, gllvm, mgcv) via a provenance-stamped JSON
# fixture under test/fixtures/validation/r_sdm_reference.json. No GPL source code is
# copied or translated into the Julia package (which is MIT-licensed).

suppressPackageStartupMessages({
  library(stats)
  library(maxnet)
  library(dismo)
  library(raster)
  library(ecospat)
  library(pROC)
  library(PresenceAbsence)
  library(gllvm)
  library(mgcv)
  library(mvabund)
  library(jsonlite)
})

out_path <- "test/fixtures/validation/r_sdm_reference.json"
dir.create(dirname(out_path), recursive = TRUE, showWarnings = FALSE)

# ------------------------------------------------------------------------------
# 1. Presence-Absence GLM (logit & cloglog with offset) via stats::glm
# ------------------------------------------------------------------------------
set.seed(20261130)
n_pa <- 120
x1_pa <- rnorm(n_pa)
x2_pa <- rnorm(n_pa)
area_pa <- exp(runif(n_pa, -0.5, 0.7))
log_area_pa <- log(area_pa)

eta_logit_true <- -0.4 + 1.3 * x1_pa - 0.9 * x2_pa
y_logit <- rbinom(n_pa, 1, plogis(eta_logit_true))
df_pa <- data.frame(y_logit = y_logit, x1 = x1_pa, x2 = x2_pa, log_area = log_area_pa)

fit_logit <- glm(y_logit ~ x1 + x2, data = df_pa, family = binomial(link = "logit"),
                 control = glm.control(epsilon = 1e-12, maxit = 100))
sum_logit <- summary(fit_logit)

eta_cll_true <- -0.8 + 1.1 * x1_pa - 0.7 * x2_pa + log_area_pa
y_cll <- rbinom(n_pa, 1, 1 - exp(-exp(eta_cll_true)))
df_pa$y_cll <- y_cll
fit_cll <- glm(y_cll ~ x1 + x2 + offset(log_area), data = df_pa,
               family = binomial(link = "cloglog"),
               control = glm.control(epsilon = 1e-12, maxit = 100))
sum_cll <- summary(fit_cll)

# ------------------------------------------------------------------------------
# 2. ROC-AUC (pROC) and TSS / sensitivity / specificity (PresenceAbsence)
# ------------------------------------------------------------------------------
set.seed(20261131)
y_roc1 <- c(rep(1, 25), rep(0, 35))
p_roc1 <- c(plogis(rnorm(25, 1.0, 0.9)), plogis(rnorm(35, -0.8, 0.9)))
auc1 <- as.numeric(pROC::auc(y_roc1, p_roc1, direction = "<", quiet = TRUE))

# Tied predictions case
y_roc2 <- c(1, 1, 1, 0, 1, 0, 0, 1, 0, 0)
p_roc2 <- c(0.9, 0.8, 0.6, 0.6, 0.5, 0.5, 0.4, 0.4, 0.2, 0.2)
auc2 <- as.numeric(pROC::auc(y_roc2, p_roc2, direction = "<", quiet = TRUE))

pa_df_eval <- data.frame(ID = seq_along(y_roc1), obs = y_roc1, pred = p_roc1)
cm_05 <- PresenceAbsence::cmx(pa_df_eval, threshold = 0.5)
sens_05 <- as.numeric(PresenceAbsence::sensitivity(cm_05, st.dev = FALSE))
spec_05 <- as.numeric(PresenceAbsence::specificity(cm_05, st.dev = FALSE))
tss_05 <- sens_05 + spec_05 - 1

# ------------------------------------------------------------------------------
# 3. MESS (dismo::mess) — exact Elith et al. (2010)
# ------------------------------------------------------------------------------
set.seed(20261132)
n_ref <- 60
ref_mat <- cbind(
  temp   = seq(5, 25, length.out = n_ref) + rnorm(n_ref, 0, 0.5),
  precip = seq(400, 1400, length.out = n_ref) + rnorm(n_ref, 0, 20),
  elev   = seq(100, 1800, length.out = n_ref) + rnorm(n_ref, 0, 30)
)
# Projection points covering interior, exact min/max boundaries, and novel climate
proj_mat <- cbind(
  temp   = c(2.0, 6.0, 15.0, 24.0, 29.0, 12.0, 18.0, 27.5, 4.5, 16.0,
             10.0, 20.0, 22.0, 8.0, 31.0, 14.0, 19.0, 11.0, 7.0, 26.5),
  precip = c(800, 300, 900, 1200, 1000, 1600, 700, 500, 1100, 950,
             450, 1350, 200, 850, 1500, 600, 1050, 1250, 380, 750),
  elev   = c(500, 900, 1000, 1500, 800, 1200, 2100, 400, 700, 50,
             1100, 1700, 600, 1400, 950, 300, 1950, 850, 1300, 1000)
)
# Pack into a 4 x 5 RasterStack (row-major values match proj_mat rows)
r_temp   <- raster(matrix(proj_mat[, 1], nrow = 4, ncol = 5, byrow = TRUE))
r_precip <- raster(matrix(proj_mat[, 2], nrow = 4, ncol = 5, byrow = TRUE))
r_elev   <- raster(matrix(proj_mat[, 3], nrow = 4, ncol = 5, byrow = TRUE))
st_proj  <- stack(r_temp, r_precip, r_elev)
names(st_proj) <- c("temp", "precip", "elev")
mess_out <- dismo::mess(st_proj, ref_mat, full = TRUE)
mess_vals <- getValues(mess_out)

# ------------------------------------------------------------------------------
# 4. Continuous Boyce Index (ecospat::ecospat.boyce)
# ------------------------------------------------------------------------------
set.seed(20261133)
fit_bg_cbi <- runif(300, 0.02, 0.98)
obs_good_cbi <- rbeta(70, 5.0, 1.4)
obs_good_cbi <- pmin(pmax(obs_good_cbi, min(fit_bg_cbi)), max(fit_bg_cbi))
boyce_good <- ecospat::ecospat.boyce(
  fit = fit_bg_cbi, obs = obs_good_cbi, nclass = 0, window.w = 0.1,
  res = 100, PEplot = FALSE, rm.duplicate = TRUE, method = "spearman"
)
obs_flat_cbi <- runif(70, 0.05, 0.95)
boyce_flat <- ecospat::ecospat.boyce(
  fit = fit_bg_cbi, obs = obs_flat_cbi, nclass = 0, window.w = 0.1,
  res = 100, PEplot = FALSE, rm.duplicate = TRUE, method = "spearman"
)

# ------------------------------------------------------------------------------
# 5. MaxEnt (maxnet::maxnet) — linear features, nearly unpenalised
# ------------------------------------------------------------------------------
set.seed(20261134)
n_bg_mn <- 250
n_pr_mn <- 60
X_bg_mn <- cbind(x1 = rnorm(n_bg_mn), x2 = rnorm(n_bg_mn))
# Presence locations biased toward positive x1 and negative x2
w_samp <- exp(0.9 * X_bg_mn[, 1] - 0.7 * X_bg_mn[, 2])
idx_pr <- sample.int(n_bg_mn, n_pr_mn, replace = TRUE, prob = w_samp)
X_pr_mn <- X_bg_mn[idx_pr, , drop = FALSE] + matrix(rnorm(n_pr_mn * 2, 0, 0.15), ncol = 2)
df_mn <- as.data.frame(rbind(X_pr_mn, X_bg_mn))
p_mn <- c(rep(1, n_pr_mn), rep(0, n_bg_mn))
mn_fit <- maxnet::maxnet(
  p = p_mn, data = df_mn,
  f = maxnet::maxnet.formula(p_mn, df_mn, classes = "l"),
  regmult = 1e-4, addsamplestobackground = FALSE
)
X_probe_mn <- data.frame(
  x1 = seq(-2.0, 2.0, length.out = 10),
  x2 = seq(1.5, -1.5, length.out = 10)
)
mn_cloglog <- as.numeric(predict(mn_fit, X_probe_mn, type = "cloglog"))
mn_logistic <- as.numeric(predict(mn_fit, X_probe_mn, type = "logistic"))
mn_exp <- as.numeric(predict(mn_fit, X_probe_mn, type = "exponential"))

# ------------------------------------------------------------------------------
# 6. GAM SDM (mgcv::gam) — binomial REML smooths
# ------------------------------------------------------------------------------
set.seed(20261135)
n_gam <- 180
x1_g <- runif(n_gam, -2, 2)
x2_g <- runif(n_gam, -2, 2)
eta_g <- 0.5 - 0.9 * x1_g^2 + 1.2 * sin(x2_g)
y_g <- rbinom(n_gam, 1, plogis(eta_g))
df_gam <- data.frame(y = y_g, x1 = x1_g, x2 = x2_g)
gam_fit <- mgcv::gam(
  y ~ s(x1, k = 8, bs = "tp") + s(x2, k = 8, bs = "tp"),
  data = df_gam, family = binomial(link = "logit"), method = "REML",
  control = mgcv::gam.control(epsilon = 1e-12)
)
probe_gam <- data.frame(
  x1 = seq(-1.8, 1.8, length.out = 15),
  x2 = seq(-1.8, 1.8, length.out = 15)
)
gam_pred_resp <- predict(gam_fit, newdata = probe_gam, type = "response", se.fit = TRUE)

# ------------------------------------------------------------------------------
# 7. JSDM / GLLVM (gllvm::gllvm) on published 1975 Dutch hunting spider dataset
#    van der Aart & Smeenk-Enserink (1975), Netherlands Journal of Zoology 25:1-45
# ------------------------------------------------------------------------------
data(spider, package = "mvabund")
spider_abund <- as.matrix(spider$abund)
spider_x_raw <- as.matrix(spider$x)
spider_x_std <- scale(spider_x_raw)
attr(spider_x_std, "scaled:center") <- NULL
attr(spider_x_std, "scaled:scale") <- NULL

gllvm_pois <- gllvm::gllvm(
  y = spider_abund, X = spider_x_std, family = "poisson",
  num.lv = 2, method = "VA", starting.val = "res", n.init = 5, seed = 1,
  sd.errors = FALSE
)
gllvm_res_cor <- gllvm::getResidualCor(gllvm_pois)
gllvm_env_lp <- spider_x_std %*% t(gllvm_pois$params$Xcoef)
gllvm_env_cor <- cor(gllvm_env_lp)

# Well-identified simulated binary presence-absence community (probit GLLVM VA)
set.seed(20261136)
n_pb <- 80; S_pb <- 8; p_pb <- 2; q_pb <- 2
X_pb <- matrix(rnorm(n_pb * p_pb), n_pb, p_pb)
colnames(X_pb) <- c("x1", "x2")
alpha_pb <- seq(-0.3, 0.3, length.out = S_pb)
B_pb <- matrix(c(0.8, -0.5, 0.7, 0.6, -0.7, 0.5, -0.8, -0.4,
                 0.5, -0.7, -0.5, 0.7, 0.4, 0.4, -0.4, -0.6), nrow = p_pb, ncol = S_pb)
L_pb <- matrix(c(0.9, 0.8, -0.8, 0.1, 0.2, -0.2, 0.6, -0.6,
                 0.0, 0.3, 0.2, 0.9, 0.8, -0.8, -0.5, 0.5), nrow = S_pb, ncol = q_pb)
U_pb <- matrix(rnorm(n_pb * q_pb), n_pb, q_pb)
eta_pb <- outer(rep(1, n_pb), alpha_pb) + X_pb %*% B_pb + U_pb %*% t(L_pb)
Y_pb <- ifelse(matrix(runif(n_pb * S_pb), n_pb, S_pb) < pnorm(eta_pb), 1, 0)
colnames(Y_pb) <- paste0("sp", seq_len(S_pb))
gllvm_bin <- gllvm::gllvm(
  y = Y_pb, X = X_pb, family = "binomial", link = "probit",
  num.lv = 2, method = "VA", starting.val = "res", n.init = 5, seed = 1,
  sd.errors = FALSE
)
gllvm_bin_res_cor <- gllvm::getResidualCor(gllvm_bin)
gllvm_bin_la <- gllvm::gllvm(
  y = Y_pb, X = X_pb, family = "binomial", link = "probit",
  num.lv = 2, method = "LA", starting.val = "res", n.init = 5, seed = 1,
  sd.errors = FALSE
)
gllvm_bin_la_res_cor <- gllvm::getResidualCor(gllvm_bin_la)

# ------------------------------------------------------------------------------
# Write JSON fixture with complete provenance
# ------------------------------------------------------------------------------
payload <- list(
  provenance = list(
    script = "validation/sdm_reference.R",
    r_version = R.version.string,
    packages = list(
      stats = as.character(packageVersion("stats")),
      maxnet = as.character(packageVersion("maxnet")),
      dismo = as.character(packageVersion("dismo")),
      ecospat = as.character(packageVersion("ecospat")),
      pROC = as.character(packageVersion("pROC")),
      PresenceAbsence = as.character(packageVersion("PresenceAbsence")),
      gllvm = as.character(packageVersion("gllvm")),
      mgcv = as.character(packageVersion("mgcv")),
      mvabund = as.character(packageVersion("mvabund")),
      jsonlite = as.character(packageVersion("jsonlite"))
    ),
    note = "Public numerical reference outputs only; no GPL source code is copied."
  ),
  pa_glm = list(
    X = unname(as.matrix(df_pa[, c("x1", "x2")])),
    log_area = log_area_pa,
    y_logit = y_logit,
    y_cloglog = y_cll,
    logit = list(
      coef = as.numeric(coef(fit_logit)),
      se = as.numeric(sum_logit$coefficients[, "Std. Error"]),
      vcov = unname(vcov(fit_logit)),
      loglik = as.numeric(logLik(fit_logit)),
      deviance = as.numeric(deviance(fit_logit)),
      null_deviance = as.numeric(fit_logit$null.deviance),
      aic = as.numeric(AIC(fit_logit)),
      fitted = as.numeric(fitted(fit_logit))
    ),
    cloglog = list(
      coef = as.numeric(coef(fit_cll)),
      se = as.numeric(sum_cll$coefficients[, "Std. Error"]),
      vcov = unname(vcov(fit_cll)),
      loglik = as.numeric(logLik(fit_cll)),
      deviance = as.numeric(deviance(fit_cll)),
      null_deviance = as.numeric(fit_cll$null.deviance),
      aic = as.numeric(AIC(fit_cll)),
      fitted = as.numeric(fitted(fit_cll))
    )
  ),
  roc_and_tss = list(
    y1 = y_roc1,
    p1 = p_roc1,
    auc1 = auc1,
    y2 = y_roc2,
    p2 = p_roc2,
    auc2 = auc2,
    sens_05 = sens_05,
    spec_05 = spec_05,
    tss_05 = tss_05
  ),
  mess = list(
    var_names = c("temp", "precip", "elev"),
    ref = unname(ref_mat),
    proj = unname(proj_mat),
    similarities = unname(mess_vals[, 1:3]),
    rmess = as.numeric(mess_vals[, 4])
  ),
  boyce = list(
    fit_bg = fit_bg_cbi,
    obs_good = obs_good_cbi,
    cbi_good = as.numeric(boyce_good$cor),
    obs_flat = obs_flat_cbi,
    cbi_flat = as.numeric(boyce_flat$cor)
  ),
  maxnet = list(
    X_pres = unname(X_pr_mn),
    X_bg = unname(X_bg_mn),
    X_probe = unname(as.matrix(X_probe_mn)),
    betas = as.numeric(mn_fit$betas),
    entropy = as.numeric(mn_fit$entropy),
    alpha = as.numeric(mn_fit$alpha),
    cloglog = mn_cloglog,
    logistic = mn_logistic,
    exponential = mn_exp
  ),
  gam_sdm = list(
    X = unname(as.matrix(df_gam[, c("x1", "x2")])),
    y = y_g,
    X_probe = unname(as.matrix(probe_gam)),
    loglik = as.numeric(logLik(gam_fit)),
    aic = as.numeric(AIC(gam_fit)),
    edf_total = sum(gam_fit$edf),
    fitted = as.numeric(fitted(gam_fit)),
    probe_pred = as.numeric(gam_pred_resp$fit),
    probe_se = as.numeric(gam_pred_resp$se.fit)
  ),
  spider_jsdm = list(
    citation = "van der Aart, P. J. M. & Smeenk-Enserink, N. (1975). Correlations between distributions of hunting spiders (Lycosidae, Ctenidae) and environmental characteristics in a dune area. Netherlands Journal of Zoology 25(1):1-45.",
    species_names = colnames(spider_abund),
    env_names = colnames(spider_x_raw),
    abund = unname(spider_abund),
    X_raw = unname(spider_x_raw),
    X_std = unname(spider_x_std),
    poisson_va = list(
      loglik = as.numeric(logLik(gllvm_pois)),
      beta0 = as.numeric(gllvm_pois$params$beta0),
      Xcoef = unname(gllvm_pois$params$Xcoef),
      res_cor = unname(gllvm_res_cor),
      env_cor = unname(gllvm_env_cor)
    ),
    probit_va = list(
      Y = unname(Y_pb),
      X = unname(X_pb),
      loglik = as.numeric(logLik(gllvm_bin)),
      loglik_la = as.numeric(logLik(gllvm_bin_la)),
      beta0 = as.numeric(gllvm_bin$params$beta0),
      Xcoef = unname(gllvm_bin$params$Xcoef),
      res_cor = unname(gllvm_bin_res_cor),
      res_cor_la = unname(gllvm_bin_la_res_cor)
    )
  )
)

write_json(payload, out_path, auto_unbox = TRUE, digits = 12, pretty = TRUE)
cat("Wrote", out_path, "\n")
cat("  PA logit logLik:", payload$pa_glm$logit$loglik, "cloglog logLik:", payload$pa_glm$cloglog$loglik, "\n")
cat("  pROC AUC1:", auc1, "AUC2 (tied):", auc2, "TSS@0.5:", tss_05, "\n")
cat("  MESS min/max:", min(payload$mess$rmess), "/", max(payload$mess$rmess), "\n")
cat("  Boyce good:", payload$boyce$cbi_good, "flat:", payload$boyce$cbi_flat, "\n")
cat("  maxnet betas:", paste(round(payload$maxnet$betas, 5), collapse = ", "), "\n")
cat("  mgcv GAM logLik:", payload$gam_sdm$loglik, "EDF:", payload$gam_sdm$edf_total, "\n")
cat("  gllvm spider Poisson VA logLik:", payload$spider_jsdm$poisson_va$loglik,
    "Probit VA logLik:", payload$spider_jsdm$probit_va$loglik, "\n")
