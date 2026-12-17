# One fit and one prediction by mgcv: fit_mgcv.R mgcv_gam|mgcv_bam FAMILY FORMULA COLUMNS THREADS DIR
suppressPackageStartupMessages(library(mgcv))
a <- commandArgs(trailingOnly = TRUE)
names <- strsplit(a[4], ",")[[1]]; threads <- as.integer(a[5]); dir <- a[6]

read <- function(file, names) {
  path <- file.path(dir, file)
  d <- as.data.frame(matrix(readBin(path, "double", file.size(path) / 8), ncol = length(names)))
  names(d) <- names
  if ("g" %in% names) d$g <- factor(d$g)
  d
}
train <- read("train.bin", c(names, "y")); test <- read("test.bin", names)
family <- switch(a[2], gaussian = gaussian(), binomial = binomial(), poisson = poisson(),
                 gamma = Gamma(link = "log"), negbin = nb())
formula <- as.formula(a[3])

fit_s <- system.time(m <- if (a[1] == "mgcv_gam") {
  gam(formula, family = family, data = train, method = "REML", control = gam.control(nthreads = threads))
} else {
  bam(formula, family = family, data = train, method = "fREML", discrete = TRUE, nthreads = threads)
})[["elapsed"]]
predict_s <- system.time(p <- predict(m, test, type = "response"))[["elapsed"]]
writeBin(as.double(p), file.path(dir, "pred.bin"))
cat(sprintf('{"fit_s": %.6f, "predict_s": %.6f, "version": "%s"}', fit_s, predict_s,
            packageVersion("mgcv")), file = file.path(dir, "out.json"))
