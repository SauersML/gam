#!/usr/bin/env Rscript
# Paired accuracy of gam and mgcv over many simulated data sets.
#
#   Rscript bench/accuracy_draws.R GAM_BINARY SEEDS CORES OUT.tsv [SCENARIO_REGEX [CHANGE]]
#
# SEEDS is a count (40) or a range (41:80). CHANGE adds a third arm on the same rows. It is
# the path of a second gam binary, to compare two builds, or an option such as
# double_penalty=false that is put in every s() and te(), to test one cause of a loss.
#
# One data set cannot tell a worse default from an unlucky draw, so every scenario is
# repeated over SEEDS and both programs fit the same rows of each. The error is the
# RMSE to the known truth on points neither program saw. A scenario is resolved only when
# the mean log error ratio is more than two paired standard errors from zero.
#
# mgcv is fitted twice: `mgcv` is what a user gets by typing the same formula, `mgcv_tuned`
# is what someone who knows the package would write, with select = TRUE and a k that is
# not the limit. gam has to hold its own against both.
#
# `random_*` scenarios draw a new truth for every seed and use the formula a user would
# type, with each program's own defaults. `suite_*` scenarios repeat the generating
# process of a single-draw case in tests/quality. A failed fit is counted, never dropped
# silently.
suppressPackageStartupMessages({library(mgcv); library(parallel)})

argv <- commandArgs(trailingOnly = TRUE)
if (length(argv) < 4) stop("usage: accuracy_draws.R GAM_BINARY SEEDS CORES OUT.tsv [SCENARIO_REGEX [CHANGE]]")
gam_bin <- normalizePath(argv[1]); cores <- as.integer(argv[3])
ends <- as.integer(strsplit(argv[2], ":")[[1]]); seeds <- if (length(ends) == 2) ends[1]:ends[2] else seq_len(ends)
out <- argv[4]; pattern <- if (length(argv) > 4) argv[5] else "."; change <- if (length(argv) > 5) argv[6]
other_bin <- if (!is.null(change) && file.exists(change)) normalizePath(change)

# ---- truths ------------------------------------------------------------------------
wiggly1 <- function() {
  j <- 1:40; a <- rnorm(40) * j^-runif(1, 0.25, 1)
  f <- function(x) drop(cos(outer(x, j * pi)) %*% a)
  unit(f, f(seq(0, 1, length.out = 2000)))
}
unit <- function(f, v) { m <- mean(v); s <- sd(v); function(...) (f(...) - m) / s }
smooth1 <- function() {
  j <- 1:12; a <- rnorm(12) * j^-runif(1, 1.5, 3)
  f <- function(x) drop(cos(outer(x, j * pi)) %*% a)
  unit(f, f(seq(0, 1, length.out = 400)))
}
# smooth1 is flat at both ends; with random phases the ends have slopes too.
sloped1 <- function() {
  j <- 1:12; a <- rnorm(12) * j^-runif(1, 1.5, 3); p <- runif(12, 0, 2 * pi)
  f <- function(x) drop(cos(outer(x, j * pi) + rep(p, each = length(x))) %*% a)
  unit(f, f(seq(0, 1, length.out = 400)))
}
# Nothing for a coarse basis to find: one tone of 8 to 16 waves, or a narrow bump on a smooth curve.
tone1 <- function() {
  w <- runif(1, 8, 16); p <- runif(1, 0, 2 * pi); f <- function(x) sin(2 * pi * w * x + p)
  unit(f, f(seq(0, 1, length.out = 2000)))
}
bump1 <- function() {
  g <- smooth1(); m <- runif(1, 0.15, 0.85); s <- runif(1, 0.03, 0.06)
  f <- function(x) 0.5 * g(x) + 3 * exp(-0.5 * ((x - m) / s)^2)
  unit(f, f(seq(0, 1, length.out = 2000)))
}
# Two straight lines that meet in a corner.
corner1 <- function() {
  m <- runif(1, 0.2, 0.8); f <- function(x) abs(x - m)
  unit(f, f(seq(0, 1, length.out = 2000)))
}
smooth2 <- function() {
  jk <- expand.grid(j = 0:6, k = 0:6)[-1, ]
  a <- rnorm(nrow(jk)) * (1 + jk$j^2 + jk$k^2)^(-runif(1, 1, 1.75))
  f <- function(x, z) drop((cos(outer(x, jk$j * pi)) * cos(outer(z, jk$k * pi))) %*% a)
  g <- expand.grid(x = seq(0, 1, length.out = 40), z = seq(0, 1, length.out = 40))
  unit(f, f(g$x, g$z))
}

# ---- responses ---------------------------------------------------------------------
rtweedie15 <- function(mu, phi) {
  lambda <- sqrt(mu) / (phi * 0.5); theta <- phi * 0.5 * sqrt(mu)
  k <- rpois(length(mu), lambda)
  ifelse(k == 0, 0, rgamma(length(mu), shape = pmax(k, 1), scale = theta))
}
families <- list(
  gaussian = list(gam = "gaussian", mgcv = quote(gaussian()), inv = identity,
                  draw = function(eta, noise) rnorm(length(eta), eta, noise)),
  binomial = list(gam = "binomial", mgcv = quote(binomial()), inv = plogis,
                  draw = function(eta, noise) rbinom(length(eta), 1, plogis(eta))),
  poisson = list(gam = "poisson", mgcv = quote(poisson()), inv = exp,
                 draw = function(eta, noise) rpois(length(eta), exp(eta))),
  gamma = list(gam = "gamma(log)", mgcv = quote(Gamma(link = "log")), inv = exp,
               draw = function(eta, noise) rgamma(length(eta), shape = 1 / noise, scale = exp(eta) * noise)),
  negbin = list(gam = "negative-binomial", mgcv = quote(nb()), inv = exp,
                draw = function(eta, noise) rnbinom(length(eta), size = 1 / noise, mu = exp(eta))),
  tweedie = list(gam = "tweedie(1.5)", mgcv = quote(Tweedie(1.5, link = "log")), inv = exp,
                 draw = function(eta, noise) rtweedie15(exp(eta), noise)),
  beta = list(gam = "beta", mgcv = quote(betar(link = "logit")), inv = plogis,
              draw = function(eta, noise) {
                mu <- plogis(eta); y <- rbeta(length(eta), mu / noise, (1 - mu) / noise)
                pmin(pmax(y, 1e-6), 1 - 1e-6)
              }))

# ---- scenarios ---------------------------------------------------------------------
# Each entry returns training covariates, test covariates and the true linear predictor
# of both; `gam` and `mgcv` are the two formulas. The seed depends on the position in the
# list, so add new scenarios at the end.
uniform <- function(n, names) setNames(as.data.frame(matrix(runif(n * length(names)), n)), names)
scenario <- function(family, n, noise, gam, mgcv, covariates, truth, test = 600L) list(
  family = family, n = n, noise = noise, gam = gam, mgcv = mgcv, covariates = covariates,
  truth = truth, test = test)
loguniform <- function(a, b) function() exp(runif(1, log(a), log(b)))
fixed <- function(v) function() v
xz <- function(n) uniform(n, c("x", "z"))
additive <- function(base, scale, draw) function() {
  f <- draw(); g <- draw(); slope <- sample(c(-1, 1), 1) * sqrt(12)
  function(d) base + scale * (f(d$x1) + g(d$x2) + slope * (d$x3 - 0.5))
}
one <- function(base, scale, draw = smooth1) function() { f <- draw(); function(d) base + scale * f(d$x) }
two <- function(base, scale) function() { f <- smooth2(); function(d) base + scale * f(d$x, d$z) }
four <- "y ~ s(x1) + s(x2) + s(x3) + s(x4)"
add <- function(family, n, noise, base, scale, draw = smooth1) scenario(
  family, n, noise, four, four, function(n) uniform(n, paste0("x", 1:4)), additive(base, scale, draw))
s1 <- function(family, n, noise, base, scale, truth = one(base, scale)) scenario(
  family, n, noise, "y ~ s(x)", "y ~ s(x)", function(n) uniform(n, "x"), truth)
te <- function(family, n, noise, base, scale) scenario(
  family, n, noise, "y ~ te(x, z)", "y ~ te(x, z)", xz, two(base, scale))
wave <- function(base) function() function(d) base + sin(pi * d$x) * cos(pi * d$z)
suite_te <- function(family, noise, base) scenario(
  family, 300L, fixed(noise), "y ~ te(x, z, k=7)", "y ~ te(x, z, k = 7)", xz, wave(base))
levels3 <- c("a", "b", "c")

scenarios <- list(
  random_s_gaussian_n100 = s1("gaussian", 100L, loguniform(0.2, 2), 0, 1),
  random_s_gaussian_n500 = s1("gaussian", 500L, loguniform(0.2, 2), 0, 1),
  random_s_null_n200 = s1("gaussian", 200L, fixed(1), 0, 0),
  random_s_binomial_n500 = s1("binomial", 500L, fixed(NA), 0, 1),
  random_s_poisson_n300 = s1("poisson", 300L, fixed(NA), 1, 0.6),
  random_add_gaussian = add("gaussian", 400L, loguniform(0.3, 3), 0, 1),
  random_add_binomial = add("binomial", 1000L, fixed(NA), 0, 0.8),
  random_add_poisson = add("poisson", 400L, fixed(NA), 0.5, 0.4),
  random_add_gamma = add("gamma", 400L, loguniform(0.1, 1), 1, 0.4),
  random_add_negbin = add("negbin", 400L, loguniform(0.1, 1), 1, 0.4),
  random_te_gaussian = te("gaussian", 400L, loguniform(0.2, 2), 0, 1),
  random_te_poisson = te("poisson", 400L, fixed(NA), 1, 0.5),
  random_te_tweedie = te("tweedie", 400L, fixed(2), 2, 0.5),
  random_te_beta = te("beta", 400L, fixed(0.05), 0, 0.6),
  random_s2_gaussian = scenario("gaussian", 400L, loguniform(0.2, 2), "y ~ s(x, z)", "y ~ s(x, z)", xz, two(0, 1)),
  random_by_gaussian = scenario(
    "gaussian", 450L, loguniform(0.2, 2), "y ~ g + s(x, by=g)", "y ~ g + s(x, by = g)",
    function(n) data.frame(x = runif(n), g = factor(sample(levels3, n, TRUE), levels3)),
    function() {
      f <- list(a = smooth1(), b = smooth1(), c = function(x) 0 * x)
      function(d) { e <- numeric(nrow(d)); for (l in levels3) e[d$g == l] <- f[[l]](d$x[d$g == l]); e }
    }),
  random_group_gaussian = scenario(
    "gaussian", 400L, loguniform(0.3, 2), "y ~ s(x) + group(g)", "y ~ s(x) + s(g, bs = \"re\")",
    function(n) data.frame(x = runif(n), g = factor(sprintf("g%02d", sample(20, n, TRUE)), sprintf("g%02d", 1:20))),
    function() { f <- smooth1(); u <- rnorm(20, 0, 0.5); function(d) f(d$x) + u[as.integer(d$g)] }),
  suite_te_tweedie = suite_te("tweedie", 2, 2),
  suite_te_beta = suite_te("beta", 1 / 20, 0),
  suite_te_poisson = suite_te("poisson", NA, 0),
  suite_te_negbin = suite_te("negbin", 1 / 3, 2),
  suite_te_gamma = suite_te("gamma", 1 / 4, 2),
  suite_te_poisson_quadratic = scenario(
    "poisson", 300L, fixed(NA), "y ~ te(x, z, k=[6,6])", "y ~ te(x, z, bs = \"ps\", k = c(6, 6))",
    function(n) data.frame(x = runif(n, -2, 2), z = runif(n, -2, 2)),
    function() function(d) 0.8 + 0.3 * sin(d$x) + 0.2 * d$z^2),
  random_wiggly_gaussian_n1000 = s1("gaussian", 1000L, loguniform(0.2, 2), 0, 1,
                                    function() { f <- wiggly1(); function(d) f(d$x) }),
  random_wiggly_binomial_n3000 = s1("binomial", 3000L, fixed(NA), 0, 1.5,
                                    function() { f <- wiggly1(); function(d) 1.5 * f(d$x) }),
  random_sloped_gaussian_n200 = s1("gaussian", 200L, loguniform(0.2, 2), 0, 1, one(0, 1, sloped1)),
  random_sloped_binomial_n500 = s1("binomial", 500L, fixed(NA), 0, 1, one(0, 1, sloped1)),
  random_add_sloped_gaussian = add("gaussian", 400L, loguniform(0.3, 3), 0, 1, sloped1),
  random_add_sloped_poisson = add("poisson", 400L, fixed(NA), 0.5, 0.4, sloped1),
  random_tone_gaussian_n1000 = s1("gaussian", 1000L, loguniform(0.2, 2), 0, 1, one(0, 1, tone1)),
  random_bump_gaussian_n1000 = s1("gaussian", 1000L, loguniform(0.2, 2), 0, 1, one(0, 1, bump1)),
  # A covariate with a long tail, and a curve that is even in its ranks, not in its values.
  random_skew_gaussian_n3000 = scenario(
    "gaussian", 3000L, fixed(0.5), "y ~ s(x)", "y ~ s(x)",
    function(n) data.frame(x = qlnorm(runif(n, 0.002, 0.998))),
    function() {
      w <- runif(1, 1, 3); p <- runif(1, 0, 2 * pi)
      function(d) sqrt(2) * sin(2 * pi * w * plnorm(d$x) + p)
    }),
  random_bump_gaussian_n100 = s1("gaussian", 100L, loguniform(0.2, 2), 0, 1, one(0, 1, bump1)),
  random_corner_gaussian_n400 = s1("gaussian", 400L, loguniform(0.2, 2), 0, 1, one(0, 1, corner1)))

# ---- one draw ----------------------------------------------------------------------
rmse <- function(a, b) sqrt(mean((a - b)^2))
row <- function(name, seed, arm, eta = NA, mu = NA, sec = NA, error = "") data.frame(
  scenario = name, seed = seed, arm = arm, rmse_eta = eta, rmse_mu = mu, sec = sec,
  error = substr(gsub("[\t\r\n]+", " ", error), 1, 900))

fit_gam <- function(name, seed, arm, bin, formula, family, dir, eta, mu) {
  model <- file.path(dir, paste0(arm, ".gam")); pred <- file.path(dir, paste0(arm, ".csv")); log <- file.path(dir, "log")
  t0 <- proc.time()[["elapsed"]]
  rc <- system2("timeout", c("300", shQuote(bin), "fit", file.path(dir, "train.csv"), shQuote(formula),
                             "--family", shQuote(family), "--out", model), stdout = log, stderr = log)
  sec <- proc.time()[["elapsed"]] - t0
  if (rc == 0) rc <- system2(bin, c("predict", model, file.path(dir, "test.csv"), "--out", pred), stdout = log, stderr = log)
  if (rc != 0) {
    text <- readLines(log, warn = FALSE); text <- text[nzchar(text)]
    hit <- grep("error", text, ignore.case = TRUE, value = TRUE)
    return(row(name, seed, arm, sec = sec, error = paste("rc", rc, c(hit, tail(text, 1), "no output")[1])))
  }
  p <- read.csv(pred)
  row(name, seed, arm, rmse(p$linear_predictor_plugin, eta), rmse(p$posterior_mean, mu), sec)
}

tuned <- function(f) {
  f <- gsub("s\\((x[0-9]?(, by = g)?)\\)", "s(\\1, k = 40)", f)
  sub("te(x, z)", "te(x, z, k = 8)", sub("s(x, z)", "s(x, z, k = 60)", f, fixed = TRUE), fixed = TRUE)
}

fit_mgcv <- function(name, seed, arm, formula, select, family, train, test, eta, mu) tryCatch({
  t0 <- proc.time()[["elapsed"]]
  m <- suppressWarnings(gam(as.formula(formula), family = eval(family$mgcv), data = train, method = "REML", select = select))
  sec <- proc.time()[["elapsed"]] - t0
  row(name, seed, arm, rmse(as.numeric(predict(m, test)), eta),
      rmse(as.numeric(predict(m, test, type = "response")), mu), sec)
}, error = function(e) row(name, seed, arm, error = conditionMessage(e)))

one_draw <- function(job) {
  s <- scenarios[[job$name]]; family <- families[[s$family]]
  set.seed(1000003L * (match(job$name, names(scenarios)) %% 97L) + job$seed)
  truth <- s$truth(); noise <- s$noise()
  train <- s$covariates(s$n); test <- s$covariates(s$test)
  train$y <- family$draw(truth(train), noise)
  eta <- truth(test); mu <- family$inv(eta)
  dir <- tempfile("draw"); dir.create(dir)
  write.csv(train, file.path(dir, "train.csv"), row.names = FALSE, quote = FALSE)
  write.csv(test, file.path(dir, "test.csv"), row.names = FALSE, quote = FALSE)
  ours <- fit_gam(job$name, job$seed, "gam", gam_bin, s$gam, family$gam, dir, eta, mu)
  changed <- if (!is.null(other_bin)) fit_gam(job$name, job$seed, "changed", other_bin, s$gam, family$gam, dir, eta, mu)
  else if (!is.null(change)) fit_gam(
    job$name, job$seed, "changed", gam_bin,
    gsub("\\b(s|te)\\(([^()]*)\\)", paste0("\\1(\\2, ", change, ")"), s$gam), family$gam, dir, eta, mu)
  rbind(ours, changed,
        fit_mgcv(job$name, job$seed, "mgcv", s$mgcv, FALSE, family, train, test, eta, mu),
        fit_mgcv(job$name, job$seed, "mgcv_tuned", tuned(s$mgcv), TRUE, family, train, test, eta, mu))
}

# ---- run and summarise -------------------------------------------------------------
wanted <- grep(pattern, names(scenarios), value = TRUE)
jobs <- do.call(c, lapply(seeds, function(seed) lapply(wanted, function(name) list(name = name, seed = seed))))
done <- mclapply(jobs, function(job) tryCatch(one_draw(job), error = function(e)
  row(job$name, job$seed, "driver", error = conditionMessage(e))), mc.cores = cores, mc.preschedule = FALSE)
results <- do.call(rbind, done)
write.table(results, out, sep = "\t", quote = FALSE, row.names = FALSE)

compare <- function(ours, theirs) {
  cat(sprintf("\n%s against %s: log error ratio, negative favours %s\n", ours, theirs, ours))
  cat(sprintf("%-32s %5s %5s | %8s %7s %6s %-10s | %8s %7s | %7s %7s\n", "scenario", "pairs", "fail",
              "eta%", "sem%", "wins", "verdict", "mean%", "sem%", "sec", "vs_sec"))
  sem <- function(v) sd(v) / sqrt(length(v))
  for (name in wanted) {
    r <- results[results$scenario == name, ]
    w <- merge(r[r$arm == ours, ], r[r$arm == theirs, ], by = "seed", suffixes = c(".a", ".b"))
    ok <- w[!is.na(w$rmse_eta.a) & !is.na(w$rmse_eta.b), ]
    e <- log(ok$rmse_eta.a / ok$rmse_eta.b); m <- log(ok$rmse_mu.a / ok$rmse_mu.b)
    z <- mean(e) / sem(e)
    verdict <- if (is.na(z) || abs(z) < 2) "tie" else if (z < 0) ours else theirs
    cat(sprintf("%-32s %5d %5d | %+8.2f %7.2f %6.2f %-10s | %+8.2f %7.2f | %7.2f %7.2f\n", name, nrow(ok),
                sum(is.na(w$rmse_eta.a)), 100 * mean(e), 100 * sem(e), mean(e < 0), verdict,
                100 * mean(m), 100 * sem(m), median(w$sec.a, na.rm = TRUE), median(w$sec.b, na.rm = TRUE)))
  }
}
compare("gam", "mgcv"); compare("gam", "mgcv_tuned")
if (!is.null(change)) { compare("changed", "gam"); compare("changed", "mgcv_tuned") }
bad <- results[nzchar(results$error), ]
if (nrow(bad)) {
  cat("\nfailures\n")
  bad$kind <- substr(gsub("[-+]?[0-9.]+(e[-+]?[0-9]+)?", "#", bad$error), 1, 150)
  t <- sort(table(paste(bad$scenario, bad$arm, bad$kind, sep = " | ")), decreasing = TRUE)
  for (k in names(t)) cat(sprintf("%4d  %s\n", t[[k]], k))
}
