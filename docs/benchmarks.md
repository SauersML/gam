# Speed against mgcv and pyGAM

Fit time, prediction time, peak memory and accuracy of gam, mgcv and pyGAM on eleven everyday
models with 1,000, 10,000 and 100,000 rows. The losses come first.

- **mgcv's `bam` is much faster.** gam fits faster in 4 of 30 cases that both finish, and is often more than
  100 times slower on large data. `bam` groups the values of each covariate, so its work hardly grows with
  the number of rows.
- **Against mgcv's `gam` and pyGAM's search the picture is mixed.** gam fits faster in 13 of 28 and 13 of 24
  cases. It is slowest for logistic, Poisson and gamma models and for many smooths on few rows.
- **gam did not finish everything.** It needed more than 180 seconds for the logistic model with 10,000 rows, so
  100,000 rows were not tried, and for the Poisson model with 100,000. One negative binomial fit was refused.
- **gam is usually at least as accurate.** Its error is lower in 20 of 28 cases against mgcv's `gam`, 21 of 30
  against `bam` and 17 of 24 against pyGAM's search.
- **Known fault in this version, repaired since:** with 4 smooths and 100,000 rows the error of the Gaussian and
  gamma models is more than twice that of mgcv, and higher than with 10,000 rows. On 17 December 2026 it was 0.020
  and 0.016 on the first of the two data sets, against a median of 0.036 for mgcv.

Each number is the median of two simulated data sets, so small differences mean nothing. The machine is a
shared one, and absolute times vary between runs. [bench/speed](https://github.com/SauersML/gam/tree/main/bench/speed)
has the models, the method and the commands to repeat this. The numbers are from
[this run](https://github.com/SauersML/gam/actions/runs/49706165005), with the engine of commit `18b0e0924`.

- `gam`: gamfit, defaults (smoothing chosen by REML/LAML), version 0.1.276
- `mgcv_gam`: mgcv `gam(method = "REML")`, version 1.9.5
- `mgcv_bam`: mgcv `bam(method = "fREML", discrete = TRUE)`, its mode for large data, version 1.9.5
- `pygam_grid`: pyGAM `gridsearch()`, its way of choosing the smoothing, version 0.12.0
- `pygam_fixed`: pyGAM `fit()`, which does not choose the smoothing (every penalty is 0.6), version 0.12.0
- Measured on AMD EPYC 9V74 80-Core Processor, Linux, 4 threads, 2026-12-16.

## Where gam is slower

gam fits slower than the fastest other tool that chooses the smoothing in 29 of 33 cases.

| model | rows | gam, s | fastest other, s | tool | times slower |
|---|--:|--:|--:|---|--:|
| logistic, 4 smooths | 10,000 | no fit | 0.169 | `mgcv_bam` |  |
| logistic, 4 smooths | 100,000 | no fit | 0.534 | `mgcv_bam` |  |
| Poisson, 4 smooths | 100,000 | no fit | 0.577 | `mgcv_bam` |  |
| logistic, 4 smooths | 1,000 | 26 | 0.143 | `mgcv_bam` | 182.3 |
| Poisson, 4 smooths | 10,000 | 28.7 | 0.185 | `mgcv_bam` | 154.8 |
| random intercept | 100,000 | 29.8 | 0.207 | `mgcv_bam` | 143.5 |
| 20 smooths | 1,000 | 79.5 | 0.598 | `mgcv_bam` | 132.9 |
| gamma, 4 smooths | 100,000 | 93.4 | 0.731 | `mgcv_bam` | 127.7 |
| 20 smooths | 100,000 | 116 | 0.972 | `mgcv_bam` | 119.1 |
| tensor product | 100,000 | 13.8 | 0.119 | `mgcv_bam` | 116.2 |
| negative binomial, 4 smooths | 100,000 | 135 | 2.56 | `mgcv_bam` | 52.8 |
| 4 smooths | 10,000 | 5.09 | 0.141 | `mgcv_bam` | 36.1 |
| one smooth | 100,000 | 4 | 0.111 | `mgcv_bam` | 36.1 |
| 4 smooths | 1,000 | 3.78 | 0.125 | `mgcv_bam` | 30.3 |
| tensor product | 10,000 | 1.43 | 0.0495 | `mgcv_bam` | 29.0 |
| 4 smooths | 100,000 | 5.9 | 0.237 | `mgcv_bam` | 24.8 |
| 20 smooths | 10,000 | 10.5 | 0.467 | `mgcv_bam` | 22.6 |
| Poisson, 4 smooths | 1,000 | 3.17 | 0.143 | `mgcv_bam` | 22.2 |
| random intercept | 10,000 | 3.37 | 0.154 | `mgcv_bam` | 21.9 |
| gamma, 4 smooths | 10,000 | 4.1 | 0.21 | `mgcv_bam` | 19.5 |
| negative binomial, 4 smooths | 10,000 | 5.11 | 0.344 | `mgcv_bam` | 14.9 |
| negative binomial, 4 smooths | 1,000 | 2.15 | 0.178 | `mgcv_bam` | 12.1 |
| gamma, 4 smooths | 1,000 | 1.44 | 0.155 | `mgcv_bam` | 9.3 |
| tensor product | 1,000 | 0.306 | 0.039 | `mgcv_bam` | 7.9 |
| one smooth | 10,000 | 0.353 | 0.058 | `mgcv_bam` | 6.1 |
| smooth per group | 100,000 | 1.13 | 0.192 | `mgcv_bam` | 5.9 |
| random intercept | 1,000 | 0.462 | 0.148 | `mgcv_bam` | 3.1 |
| smooth per group | 10,000 | 0.183 | 0.122 | `mgcv_bam` | 1.5 |
| one smooth | 1,000 | 0.0583 | 0.0495 | `mgcv_bam` | 1.2 |

## Fit time, seconds

| model | rows | `gam` | `mgcv_gam` | `mgcv_bam` | `pygam_grid` | `pygam_fixed` |
|---|--:|--:|--:|--:|--:|--:|
| one smooth | 1,000 | 0.0583 | 0.079 | 0.0495 | 0.0772 | **0.00893** |
| one smooth | 10,000 | 0.353 | 0.478 | 0.058 | 0.473 | **0.0465** |
| one smooth | 100,000 | 4 | 4.8 | **0.111** | 3.82 | 0.35 |
| 4 smooths | 1,000 | 3.78 | 0.294 | 0.125 | 0.323 | **0.0297** |
| 4 smooths | 10,000 | 5.09 | 2.37 | **0.141** | 1.58 | 0.161 |
| 4 smooths | 100,000 | 5.9 | 20.7 | **0.237** | 16.4 | 1.58 |
| 20 smooths | 1,000 | 79.5 | 7.03 | 0.598 | 3.65 | **0.304** |
| 20 smooths | 10,000 | 10.5 | 27.5 | **0.467** | 10.7 | 1.16 |
| 20 smooths | 100,000 | 116 | over 180 s | **0.972** | 93.7 | 11 |
| logistic, 4 smooths | 1,000 | 26 | 0.315 | 0.143 | 0.418 | **0.0518** |
| logistic, 4 smooths | 10,000 | over 180 s | 2.51 | **0.169** | 1.9 | 0.265 |
| logistic, 4 smooths | 100,000 |  | 22.8 | **0.534** | 20.8 | 3.31 |
| Poisson, 4 smooths | 1,000 | 3.17 | 0.322 | 0.143 | 0.433 | **0.0686** |
| Poisson, 4 smooths | 10,000 | 28.7 | 2.77 | **0.185** | 1.98 | 0.366 |
| Poisson, 4 smooths | 100,000 | over 180 s | 23 | **0.577** | 20.9 | 4.43 |
| gamma, 4 smooths | 1,000 | 1.44 | 0.476 | 0.155 | 0.568 | **0.0556** |
| gamma, 4 smooths | 10,000 | 4.1 | 3.48 | **0.21** | 2.12 | 0.23 |
| gamma, 4 smooths | 100,000 | 93.4 | 30.6 | **0.731** | 21.3 | 2.68 |
| negative binomial, 4 smooths | 1,000 | 2.15 | 0.337 | **0.178** |  |  |
| negative binomial, 4 smooths | 10,000 | 5.11 | 2.93 | **0.344** |  |  |
| negative binomial, 4 smooths | 100,000 | 135 | 25.5 | **2.56** |  |  |
| tensor product | 1,000 | 0.306 | 0.081 | 0.039 | 1.77 | **0.0367** |
| tensor product | 10,000 | 1.43 | 0.358 | **0.0495** | 2.85 | 0.197 |
| tensor product | 100,000 | 13.8 | 4.38 | **0.119** | 21.1 | 1.99 |
| 2-D surface | 1,000 | **0.0788** | 0.129 | 0.0895 |  |  |
| 2-D surface | 10,000 | **0.829** | 1.27 | 0.971 |  |  |
| 2-D surface | 100,000 | **1.72** | 12.3 | 1.77 |  |  |
| random intercept | 1,000 | 0.462 | 2.59 | **0.148** | 2.72 | 0.225 |
| random intercept | 10,000 | 3.37 | 16.7 | **0.154** | 5.76 | 0.57 |
| random intercept | 100,000 | 29.8 | over 180 s | **0.207** | 42.4 | 3.95 |
| smooth per group | 1,000 | **0.0612** | 0.31 | 0.109 | 1.66 | 0.0876 |
| smooth per group | 10,000 | 0.183 | 1.84 | **0.122** | 2.8 | 0.236 |
| smooth per group | 100,000 | 1.13 | 16.3 | **0.192** | 20.3 | 1.9 |

## Prediction time for as many new rows, seconds

| model | rows | `gam` | `mgcv_gam` | `mgcv_bam` | `pygam_grid` | `pygam_fixed` |
|---|--:|--:|--:|--:|--:|--:|
| one smooth | 1,000 | **0.000902** | 0.015 | 0.0165 | 0.00127 | 0.00135 |
| one smooth | 10,000 | **0.00165** | 0.226 | 0.018 | 0.0139 | 0.0144 |
| one smooth | 100,000 | 0.108 | 2.23 | **0.031** | 0.109 | 0.0969 |
| 4 smooths | 1,000 | **0.00156** | 0.048 | 0.0515 | 0.00478 | 0.00492 |
| 4 smooths | 10,000 | **0.006** | 0.887 | 0.0565 | 0.0357 | 0.0292 |
| 4 smooths | 100,000 | 0.212 | 8.84 | **0.113** | 0.324 | 0.32 |
| 20 smooths | 1,000 | **0.0037** | 0.225 | 0.233 | 0.0196 | 0.0194 |
| 20 smooths | 10,000 | **0.0253** | 4.4 | 0.266 | 0.134 | 0.14 |
| 20 smooths | 100,000 | **0.556** | over 180 s | 0.668 | 1.42 | 1.43 |
| logistic, 4 smooths | 1,000 | 0.00792 | 0.048 | 0.0505 | 0.00445 | **0.00433** |
| logistic, 4 smooths | 10,000 | over 180 s | 0.879 | 0.057 | **0.0292** | 0.035 |
| logistic, 4 smooths | 100,000 |  | 8.79 | **0.107** | 0.307 | 0.314 |
| Poisson, 4 smooths | 1,000 | **0.00232** | 0.048 | 0.051 | 0.00587 | 0.00469 |
| Poisson, 4 smooths | 10,000 | **0.0107** | 0.892 | 0.0575 | 0.0309 | 0.0315 |
| Poisson, 4 smooths | 100,000 | over 180 s | 8.82 | **0.11** | 0.313 | 0.311 |
| gamma, 4 smooths | 1,000 | **0.00228** | 0.0485 | 0.0505 | 0.00459 | 0.00443 |
| gamma, 4 smooths | 10,000 | **0.0119** | 0.876 | 0.0575 | 0.0309 | 0.0341 |
| gamma, 4 smooths | 100,000 | 0.28 | 8.81 | **0.108** | 0.33 | 0.305 |
| negative binomial, 4 smooths | 1,000 | **0.00213** | 0.0475 | 0.05 |  |  |
| negative binomial, 4 smooths | 10,000 | **0.0114** | 0.879 | 0.0575 |  |  |
| negative binomial, 4 smooths | 100,000 | 0.309 | 8.84 | **0.115** |  |  |
| tensor product | 1,000 | **0.000944** | 0.0045 | 0.006 | 0.0032 | 0.00281 |
| tensor product | 10,000 | **0.00327** | 0.015 | 0.009 | 0.0248 | 0.0424 |
| tensor product | 100,000 | 0.0661 | 0.129 | **0.0365** | 0.224 | 0.211 |
| 2-D surface | 1,000 | **0.00124** | 0.036 | 0.039 |  |  |
| 2-D surface | 10,000 | **0.00843** | 0.642 | 0.657 |  |  |
| 2-D surface | 100,000 | **0.138** | 6.45 | 1.18 |  |  |
| random intercept | 1,000 | **0.00252** | 0.0165 | 0.019 | 0.00359 | 0.00808 |
| random intercept | 10,000 | **0.0119** | 0.247 | 0.0205 | 0.0258 | 0.0563 |
| random intercept | 100,000 | 0.486 | over 180 s | **0.049** | 0.264 | 0.252 |
| smooth per group | 1,000 | **0.00204** | 0.0485 | 0.0505 | 0.00474 | 0.00301 |
| smooth per group | 10,000 | **0.00864** | 0.889 | 0.0535 | 0.0317 | 0.0254 |
| smooth per group | 100,000 | 0.12 | 8.93 | **0.082** | 0.225 | 0.209 |

## Peak memory of the process, MB

| model | rows | `gam` | `mgcv_gam` | `mgcv_bam` | `pygam_grid` | `pygam_fixed` |
|---|--:|--:|--:|--:|--:|--:|
| one smooth | 1,000 | **110** | 163 | 163 | 128 | 128 |
| one smooth | 10,000 | 182 | 213 | 165 | 142 | **142** |
| one smooth | 100,000 | 866 | 366 | **199** | 290 | 287 |
| 4 smooths | 1,000 | 158 | 185 | 165 | 133 | **132** |
| 4 smooths | 10,000 | 303 | 246 | **175** | 188 | 182 |
| 4 smooths | 100,000 | 997 | 738 | **204** | 688 | 684 |
| 20 smooths | 1,000 | 462 | 227 | 197 | 197 | **172** |
| 20 smooths | 10,000 | 636 | 450 | **194** | 463 | 406 |
| 20 smooths | 100,000 | 4332 | over 180 s | **271** | 2844 | 2780 |
| logistic, 4 smooths | 1,000 | 241 | 185 | 170 | 134 | **132** |
| logistic, 4 smooths | 10,000 | over 180 s | 246 | **186** | 194 | 189 |
| logistic, 4 smooths | 100,000 |  | 687 | **238** | 699 | 686 |
| Poisson, 4 smooths | 1,000 | **127** | 185 | 172 | 134 | 132 |
| Poisson, 4 smooths | 10,000 | 239 | 246 | **186** | 192 | 187 |
| Poisson, 4 smooths | 100,000 | over 180 s | 630 | **249** | 698 | 693 |
| gamma, 4 smooths | 1,000 | **124** | 190 | 180 | 134 | 132 |
| gamma, 4 smooths | 10,000 | 207 | 246 | **186** | 195 | 188 |
| gamma, 4 smooths | 100,000 | 1026 | 665 | **249** | 701 | 686 |
| negative binomial, 4 smooths | 1,000 | **124** | 186 | 187 |  |  |
| negative binomial, 4 smooths | 10,000 | 204 | 246 | **191** |  |  |
| negative binomial, 4 smooths | 100,000 | 1020 | 758 | **290** |  |  |
| tensor product | 1,000 | **121** | 167 | 154 | 136 | 133 |
| tensor product | 10,000 | 271 | 194 | **163** | 201 | 193 |
| tensor product | 100,000 | 1267 | 519 | **195** | 787 | 784 |
| 2-D surface | 1,000 | **112** | 171 | 163 |  |  |
| 2-D surface | 10,000 | 245 | **227** | 236 |  |  |
| 2-D surface | 100,000 | 565 | 542 | **277** |  |  |
| random intercept | 1,000 | 159 | 207 | 192 | 152 | **143** |
| random intercept | 10,000 | 294 | 456 | **194** | 274 | 252 |
| random intercept | 100,000 | 1039 | over 180 s | **204** | 1384 | 1362 |
| smooth per group | 1,000 | **113** | 186 | 163 | 136 | 133 |
| smooth per group | 10,000 | **144** | 216 | 171 | 201 | 193 |
| smooth per group | 100,000 | 405 | 669 | **205** | 789 | 785 |

## Error: RMSE to the true mean, as a share of its standard deviation

| model | rows | `gam` | `mgcv_gam` | `mgcv_bam` | `pygam_grid` | `pygam_fixed` |
|---|--:|--:|--:|--:|--:|--:|
| one smooth | 1,000 | 0.091 | 0.092 | 0.092 | **0.076** | 0.117 |
| one smooth | 10,000 | 0.029 | 0.028 | 0.028 | **0.026** | 0.041 |
| one smooth | 100,000 | 0.009 | 0.007 | 0.008 | **0.007** | 0.011 |
| 4 smooths | 1,000 | **0.137** | 0.149 | 0.149 | 0.183 | 0.233 |
| 4 smooths | 10,000 | **0.051** | 0.057 | 0.058 | 0.064 | 0.082 |
| 4 smooths | 100,000 | 0.073 | 0.036 | 0.035 | **0.023** | 0.025 |
| 20 smooths | 1,000 | **0.246** | 0.266 | 0.266 | 0.316 | 0.524 |
| 20 smooths | 10,000 | **0.092** | 0.097 | 0.097 | 0.121 | 0.180 |
| 20 smooths | 100,000 | **0.036** | over 180 s | 0.045 | 0.046 | 0.060 |
| logistic, 4 smooths | 1,000 | **0.256** | 0.269 | 0.268 | 0.287 | 0.364 |
| logistic, 4 smooths | 10,000 | over 180 s | **0.077** | 0.077 | 0.089 | 0.116 |
| logistic, 4 smooths | 100,000 |  | 0.040 | 0.040 | **0.039** | 0.041 |
| Poisson, 4 smooths | 1,000 | **0.132** | 0.133 | 0.132 | 0.155 | 0.259 |
| Poisson, 4 smooths | 10,000 | **0.049** | 0.053 | 0.054 | 0.071 | 0.087 |
| Poisson, 4 smooths | 100,000 | over 180 s | 0.031 | 0.031 | **0.024** | 0.029 |
| gamma, 4 smooths | 1,000 | **0.130** | 0.136 | 0.136 | 0.195 | 0.214 |
| gamma, 4 smooths | 10,000 | **0.045** | 0.050 | 0.051 | 0.055 | 0.072 |
| gamma, 4 smooths | 100,000 | 0.096 | 0.036 | 0.036 | **0.018** | 0.023 |
| negative binomial, 4 smooths | 1,000 | **0.176** | 0.184 | 0.184 |  |  |
| negative binomial, 4 smooths | 10,000 | **0.053** | 0.064 | 0.065 |  |  |
| negative binomial, 4 smooths | 100,000 | **0.029** | 0.037 | 0.037 |  |  |
| tensor product | 1,000 | 0.143 | 0.142 | 0.142 | 0.145 | **0.139** |
| tensor product | 10,000 | 0.059 | 0.060 | 0.060 | **0.051** | 0.056 |
| tensor product | 100,000 | 0.024 | 0.044 | 0.044 | **0.021** | 0.024 |
| 2-D surface | 1,000 | 0.163 | 0.136 | **0.136** |  |  |
| 2-D surface | 10,000 | 0.059 | **0.053** | 0.053 |  |  |
| 2-D surface | 100,000 | **0.023** | 0.027 | 0.030 |  |  |
| random intercept | 1,000 | **0.333** | 0.333 | 0.333 | 0.387 | 0.409 |
| random intercept | 10,000 | 0.122 | 0.121 | **0.121** | 0.123 | 0.129 |
| random intercept | 100,000 | 0.038 | over 180 s | **0.038** | 0.038 | 0.039 |
| smooth per group | 1,000 | **0.194** | 0.202 | 0.202 | 0.248 | 0.293 |
| smooth per group | 10,000 | **0.049** | 0.057 | 0.057 | 0.067 | 0.083 |
| smooth per group | 100,000 | **0.020** | 0.034 | 0.034 | 0.027 | 0.042 |

## Fits that did not finish

- `gam`, logistic, 4 smooths, 10,000 rows, seed 0: over 180 s
- `gam`, negative binomial, 4 smooths, 10,000 rows, seed 0: exit 1: lacement of 6.538e-8. A fit is only minted when both analytic partials are stationary at one identical point; resume from theta=1.000000e0 and rho=[10.354609973247749, 17.258515539690926, 12.174572741247092, -0.03319659629177582, 7.59794830736227, 4.687658869547099, 25.35058371473256, 18.256690277778336]. / variant: EstimationError::NegativeBinomialAlternationDidNotConverge / category: convergence
- `mgcv_gam`, 20 smooths, 100,000 rows, seed 0: over 180 s
- `gam`, Poisson, 4 smooths, 100,000 rows, seed 0: over 180 s
- `mgcv_gam`, random intercept, 100,000 rows, seed 0: over 180 s

## A million rows

One data set per model, 8 threads, at most 240 seconds per fit, with the engine of commit `59e69668c`. The random
intercept and the smooth per group were not measured. gam did not finish five of the other nine models. Where it
did, it needs 5 to 18 times the memory of `bam`, and for 20 smooths it had reached 46 GB when the time was up. For
the two surfaces its error is less than half of `bam`'s. The higher error with 4 smooths is probably the known fault
above. mgcv's `gam` finished only the tensor product, in 110 seconds; with one smooth R crashed.

| model | `gam`, s | `mgcv_bam`, s | `gam`, GB | `mgcv_bam`, GB | `gam`, error | `mgcv_bam`, error |
|---|--:|--:|--:|--:|--:|--:|
| one smooth | 8.15 | 1.8 | 2.4 | 0.37 | 0.005 | 0.004 |
| 4 smooths | 65.8 | 2 | 9.4 | 0.53 | 0.047 | 0.031 |
| 20 smooths | over 240 s | 13.4 | 46 | 1.7 |  | 0.033 |
| logistic, 4 smooths | over 240 s | 8.21 | 6.1 | 0.58 |  | 0.032 |
| Poisson, 4 smooths | over 240 s | 7.62 | 6 | 0.59 |  | 0.029 |
| gamma, 4 smooths | over 240 s | 11.8 | 6.3 | 0.59 |  | 0.034 |
| negative binomial, 4 smooths | over 240 s | 64.4 | 6.4 | 0.88 |  | 0.033 |
| tensor product | 23.3 | 1.6 | 3.8 | 0.46 | 0.012 | 0.042 |
| 2-D surface | 18.1 | 22.5 | 3.9 | 0.73 | 0.011 | 0.026 |
