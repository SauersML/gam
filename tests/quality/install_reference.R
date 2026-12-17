# R packages the quality suite compares against. Binaries come from the Posit
# repository of the running distribution; any package that does not load fails
# the install, before a comparison could go unmeasured.
packages <- c("mgcv", "survival", "MASS", "gamlss", "gamlss.cens", "gamboostLSS",
              "flexsurv", "rstpm2", "lme4", "scam", "fields")
release <- readLines("/etc/os-release")
distribution <- sub("VERSION_CODENAME=", "", grep("^VERSION_CODENAME=", release, value = TRUE))
options(repos = sprintf("https://packagemanager.posit.co/cran/__linux__/%s/latest", distribution),
        HTTPUserAgent = sprintf("R/%s R (%s)", getRversion(),
                                paste(getRversion(), R.version$platform, R.version$arch, R.version$os)),
        Ncpus = 4)
missing <- packages[!vapply(packages, requireNamespace, logical(1), quietly = TRUE)]
if (length(missing)) install.packages(missing)
for (package in packages) library(package, character.only = TRUE)
for (package in packages) cat(package, as.character(packageVersion(package)), "\n")
