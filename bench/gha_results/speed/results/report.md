- `gam`: gamfit, defaults (smoothing chosen by REML/LAML), version 0.1.280
- `mgcv_gam`: mgcv `gam(method = "REML")`, version 1.9.4
- `mgcv_bam`: mgcv `bam(method = "fREML", discrete = TRUE)`, its mode for large data, version 1.9.4
- `pygam_grid`: pyGAM `gridsearch()`, its way of choosing the smoothing, version 0.12.0
- `pygam_fixed`: pyGAM `fit()`, which does not choose the smoothing (every penalty is 0.6), version 0.12.0
- Measured on AMD EPYC 9V74 80-Core Processor, Linux, 4 threads, 2026-12-28.

## Where gam is slower

gam fits slower than the fastest other tool that chooses the smoothing in 21 of 33 cases.

| model | rows | gam, s | fastest other, s | tool | times slower |
|---|--:|--:|--:|---|--:|
| Poisson, 4 smooths | 100,000 | 17 | 0.584 | `mgcv_bam` | 29.2 |
| gamma, 4 smooths | 100,000 | 18.5 | 0.732 | `mgcv_bam` | 25.3 |
| negative binomial, 4 smooths | 100,000 | 51.3 | 2.53 | `mgcv_bam` | 20.3 |
| logistic, 4 smooths | 100,000 | 9.79 | 0.552 | `mgcv_bam` | 17.7 |
| tensor product | 100,000 | 1.79 | 0.112 | `mgcv_bam` | 16.0 |
| smooth per group | 100,000 | 2.66 | 0.206 | `mgcv_bam` | 12.9 |
| logistic, 4 smooths | 10,000 | 2.48 | 0.232 | `mgcv_bam` | 10.7 |
| 20 smooths | 100,000 | 27.7 | 2.61 | `mgcv_bam` | 10.6 |
| Poisson, 4 smooths | 10,000 | 2.17 | 0.231 | `mgcv_bam` | 9.4 |
| negative binomial, 4 smooths | 10,000 | 3.03 | 0.354 | `mgcv_bam` | 8.6 |
| gamma, 4 smooths | 10,000 | 1.54 | 0.25 | `mgcv_bam` | 6.2 |
| tensor product | 10,000 | 0.22 | 0.049 | `mgcv_bam` | 4.5 |
| 4 smooths | 100,000 | 1.26 | 0.287 | `mgcv_bam` | 4.4 |
| tensor product | 1,000 | 0.162 | 0.037 | `mgcv_bam` | 4.4 |
| one smooth | 100,000 | 0.272 | 0.113 | `mgcv_bam` | 2.4 |
| 2-D surface | 1,000 | 0.152 | 0.068 | `mgcv_bam` | 2.2 |
| 20 smooths | 10,000 | 3.35 | 2.05 | `mgcv_bam` | 1.6 |
| Poisson, 4 smooths | 1,000 | 0.312 | 0.201 | `mgcv_bam` | 1.6 |
| smooth per group | 10,000 | 0.201 | 0.147 | `mgcv_bam` | 1.4 |
| gamma, 4 smooths | 1,000 | 0.281 | 0.208 | `mgcv_bam` | 1.4 |
| negative binomial, 4 smooths | 1,000 | 0.284 | 0.247 | `mgcv_bam` | 1.1 |

## Fit time, seconds

| model | rows | `gam` | `mgcv_gam` | `mgcv_bam` | `pygam_grid` | `pygam_fixed` |
|---|--:|--:|--:|--:|--:|--:|
| one smooth | 1,000 | 0.0125 | 0.165 | 0.121 | 0.0736 | **0.00812** |
| one smooth | 10,000 | 0.0474 | 0.287 | 0.132 | 0.414 | **0.0431** |
| one smooth | 100,000 | 0.272 | 5.32 | **0.113** | 2.92 | 0.266 |
| 4 smooths | 1,000 | 0.0538 | 2.54 | 0.18 | 0.295 | **0.0272** |
| 4 smooths | 10,000 | 0.162 | 4.03 | 0.189 | 1.56 | **0.155** |
| 4 smooths | 100,000 | 1.26 | 53.1 | **0.287** | 15.1 | 1.44 |
| 20 smooths | 1,000 | 0.393 | 32.8 | 3.06 | 3.63 | **0.308** |
| 20 smooths | 10,000 | 3.35 | 50.4 | 2.05 | 10.1 | **1.11** |
| 20 smooths | 100,000 | 27.7 | over 300 s | **2.61** | 84 | 9.97 |
| logistic, 4 smooths | 1,000 | 0.204 | 2.13 | 0.207 | 0.397 | **0.0541** |
| logistic, 4 smooths | 10,000 | 2.48 | 3.23 | **0.232** | 1.86 | 0.247 |
| logistic, 4 smooths | 100,000 | 9.79 | 59.9 | **0.552** | 18.7 | 2.88 |
| Poisson, 4 smooths | 1,000 | 0.312 | 1.95 | 0.201 | 0.42 | **0.0626** |
| Poisson, 4 smooths | 10,000 | 2.17 | 3.59 | **0.231** | 1.85 | 0.328 |
| Poisson, 4 smooths | 100,000 | 17 | 66.7 | **0.584** | 17.5 | 3.83 |
| gamma, 4 smooths | 1,000 | 0.281 | 4.34 | 0.208 | 0.559 | **0.0558** |
| gamma, 4 smooths | 10,000 | 1.54 | 6.83 | 0.25 | 1.91 | **0.217** |
| gamma, 4 smooths | 100,000 | 18.5 | 115 | **0.732** | 18.4 | 2.35 |
| negative binomial, 4 smooths | 1,000 | 0.284 | 3.6 | **0.247** |  |  |
| negative binomial, 4 smooths | 10,000 | 3.03 | 4.87 | **0.354** |  |  |
| negative binomial, 4 smooths | 100,000 | 51.3 | 77.8 | **2.53** |  |  |
| tensor product | 1,000 | 0.162 | 0.07 | **0.037** | 1.92 | 0.0381 |
| tensor product | 10,000 | 0.22 | 1.56 | **0.049** | 2.69 | 0.266 |
| tensor product | 100,000 | 1.79 | 15.7 | **0.112** | 17.9 | 1.66 |
| 2-D surface | 1,000 | 0.152 | 0.184 | **0.068** |  |  |
| 2-D surface | 10,000 | **0.15** | 2.03 | 0.4 |  |  |
| 2-D surface | 100,000 | **0.519** | 25 | 1.05 |  |  |
| random intercept | 1,000 | 0.397 | 10.5 | 1.8 | 2.73 | **0.173** |
| random intercept | 10,000 | 0.504 | 66.4 | 1.97 | 5.38 | **0.5** |
| random intercept | 100,000 | **1.54** | over 300 s | 2.22 | 35.5 | 3.36 |
| smooth per group | 1,000 | 0.0617 | 2.52 | 0.145 | 1.74 | **0.0393** |
| smooth per group | 10,000 | 0.201 | 3.54 | **0.147** | 2.59 | 0.166 |
| smooth per group | 100,000 | 2.66 | 66.4 | **0.206** | 17.8 | 1.66 |

## Prediction time for as many new rows, seconds

| model | rows | `gam` | `mgcv_gam` | `mgcv_bam` | `pygam_grid` | `pygam_fixed` |
|---|--:|--:|--:|--:|--:|--:|
| one smooth | 1,000 | **0.000817** | 0.007 | 0.009 | 0.00115 | 0.00118 |
| one smooth | 10,000 | **0.00227** | 0.085 | 0.01 | 0.0128 | 0.0127 |
| one smooth | 100,000 | 0.0262 | 0.809 | **0.023** | 0.0826 | 0.085 |
| 4 smooths | 1,000 | **0.00105** | 0.02 | 0.022 | 0.00407 | 0.00389 |
| 4 smooths | 10,000 | **0.0075** | 0.323 | 0.029 | 0.0335 | 0.0333 |
| 4 smooths | 100,000 | **0.056** | 3.19 | 0.085 | 0.289 | 0.285 |
| 20 smooths | 1,000 | **0.00334** | 0.085 | 0.094 | 0.0175 | 0.0172 |
| 20 smooths | 10,000 | **0.0348** | 1.6 | 0.127 | 0.119 | 0.135 |
| 20 smooths | 100,000 | 0.829 | over 300 s | **0.493** | 1.25 | 1.24 |
| logistic, 4 smooths | 1,000 | **0.00206** | 0.02 | 0.022 | 0.00429 | 0.00429 |
| logistic, 4 smooths | 10,000 | **0.0198** | 0.315 | 0.028 | 0.0263 | 0.0302 |
| logistic, 4 smooths | 100,000 | 0.203 | 3.2 | **0.079** | 0.254 | 0.265 |
| Poisson, 4 smooths | 1,000 | **0.00153** | 0.02 | 0.022 | 0.00396 | 0.004 |
| Poisson, 4 smooths | 10,000 | **0.0124** | 0.318 | 0.029 | 0.0286 | 0.0305 |
| Poisson, 4 smooths | 100,000 | 0.132 | 3.15 | **0.078** | 0.27 | 0.266 |
| gamma, 4 smooths | 1,000 | **0.0018** | 0.02 | 0.022 | 0.00402 | 0.00394 |
| gamma, 4 smooths | 10,000 | **0.0114** | 0.315 | 0.029 | 0.0294 | 0.0256 |
| gamma, 4 smooths | 100,000 | 0.129 | 3.12 | **0.078** | 0.27 | 0.268 |
| negative binomial, 4 smooths | 1,000 | **0.00135** | 0.02 | 0.022 |  |  |
| negative binomial, 4 smooths | 10,000 | **0.0129** | 0.315 | 0.029 |  |  |
| negative binomial, 4 smooths | 100,000 | 0.129 | 3.18 | **0.077** |  |  |
| tensor product | 1,000 | **0.00189** | 0.004 | 0.005 | 0.00299 | 0.00293 |
| tensor product | 10,000 | 0.00975 | 0.014 | **0.009** | 0.0225 | 0.0171 |
| tensor product | 100,000 | 0.0553 | 0.114 | **0.035** | 0.191 | 0.191 |
| 2-D surface | 1,000 | **0.00146** | 0.014 | 0.017 |  |  |
| 2-D surface | 10,000 | **0.0066** | 0.21 | 0.22 |  |  |
| 2-D surface | 100,000 | **0.0725** | 2.06 | 0.61 |  |  |
| random intercept | 1,000 | **0.00196** | 0.01 | 0.011 | 0.00337 | 0.003 |
| random intercept | 10,000 | **0.0087** | 0.103 | 0.014 | 0.0227 | 0.0207 |
| random intercept | 100,000 | 0.0784 | over 300 s | **0.042** | 0.236 | 0.242 |
| smooth per group | 1,000 | **0.00243** | 0.021 | 0.023 | 0.00321 | 0.00313 |
| smooth per group | 10,000 | **0.0159** | 0.32 | 0.025 | 0.0271 | 0.0186 |
| smooth per group | 100,000 | 0.278 | 3.16 | **0.053** | 0.186 | 0.186 |

## Peak memory of the process, MB

| model | rows | `gam` | `mgcv_gam` | `mgcv_bam` | `pygam_grid` | `pygam_fixed` |
|---|--:|--:|--:|--:|--:|--:|
| one smooth | 1,000 | **114** | 166 | 166 | 152 | 152 |
| one smooth | 10,000 | **121** | 216 | 168 | 166 | 166 |
| one smooth | 100,000 | 217 | 385 | **203** | 314 | 310 |
| 4 smooths | 1,000 | **120** | 190 | 168 | 158 | 157 |
| 4 smooths | 10,000 | **149** | 249 | 179 | 213 | 208 |
| 4 smooths | 100,000 | 498 | 743 | **210** | 709 | 709 |
| 20 smooths | 1,000 | **159** | 236 | 201 | 225 | 199 |
| 20 smooths | 10,000 | 411 | 478 | **199** | 494 | 435 |
| 20 smooths | 100,000 | 2023 | over 300 s | **274** | 2845 | 2809 |
| logistic, 4 smooths | 1,000 | **121** | 190 | 176 | 159 | 157 |
| logistic, 4 smooths | 10,000 | 266 | 249 | **190** | 220 | 214 |
| logistic, 4 smooths | 100,000 | 1269 | 701 | **242** | 727 | 722 |
| Poisson, 4 smooths | 1,000 | **130** | 190 | 176 | 159 | 157 |
| Poisson, 4 smooths | 10,000 | 265 | 249 | **191** | 220 | 217 |
| Poisson, 4 smooths | 100,000 | 1280 | 682 | **250** | 722 | 721 |
| gamma, 4 smooths | 1,000 | **123** | 194 | 181 | 159 | 157 |
| gamma, 4 smooths | 10,000 | **186** | 249 | 190 | 214 | 220 |
| gamma, 4 smooths | 100,000 | 1271 | 753 | **254** | 722 | 721 |
| negative binomial, 4 smooths | 1,000 | **121** | 191 | 191 |  |  |
| negative binomial, 4 smooths | 10,000 | 200 | 249 | **195** |  |  |
| negative binomial, 4 smooths | 100,000 | 1558 | 762 | **298** |  |  |
| tensor product | 1,000 | **120** | 171 | 158 | 162 | 160 |
| tensor product | 10,000 | **149** | 201 | 167 | 228 | 220 |
| tensor product | 100,000 | 758 | 520 | **196** | 817 | 809 |
| 2-D surface | 1,000 | **116** | 178 | 167 |  |  |
| 2-D surface | 10,000 | **128** | 231 | 240 |  |  |
| 2-D surface | 100,000 | **251** | 559 | 283 |  |  |
| random intercept | 1,000 | **145** | 213 | 197 | 180 | 170 |
| random intercept | 10,000 | **174** | 477 | 199 | 299 | 278 |
| random intercept | 100,000 | 496 | over 300 s | **207** | 1414 | 1388 |
| smooth per group | 1,000 | **119** | 189 | 166 | 161 | 160 |
| smooth per group | 10,000 | **156** | 222 | 176 | 228 | 220 |
| smooth per group | 100,000 | 575 | 694 | **207** | 817 | 809 |

## Error: RMSE to the true mean, as a share of its standard deviation (worst data set)

| model | rows | `gam` | `mgcv_gam` | `mgcv_bam` | `pygam_grid` | `pygam_fixed` |
|---|--:|--:|--:|--:|--:|--:|
| one smooth | 1,000 | 0.068 (0.094) | 0.074 (0.096) | 0.074 (0.096) | **0.053** (0.105) | 0.114 (0.132) |
| one smooth | 10,000 | 0.030 (0.031) | 0.029 (0.032) | 0.029 (0.032) | **0.027** (0.028) | 0.042 (0.045) |
| one smooth | 100,000 | 0.011 (0.011) | 0.010 (0.010) | 0.010 (0.010) | **0.008** (0.009) | 0.014 (0.014) |
| 4 smooths | 1,000 | **0.130** (0.146) | 0.133 (0.145) | 0.133 (0.145) | 0.164 (0.184) | 0.224 (0.229) |
| 4 smooths | 10,000 | **0.052** (0.059) | 0.058 (0.060) | 0.059 (0.060) | 0.068 (0.072) | 0.089 (0.090) |
| 4 smooths | 100,000 | **0.021** (0.022) | 0.035 (0.035) | 0.034 (0.035) | 0.023 (0.023) | 0.026 (0.027) |
| 20 smooths | 1,000 | **0.260** (0.288) | 0.277 (0.322) | 0.277 (0.322) | 0.319 (0.346) | 0.560 (0.582) |
| 20 smooths | 10,000 | **0.089** (0.090) | 0.091 (0.093) | 0.091 (0.094) | 0.114 (0.115) | 0.166 (0.170) |
| 20 smooths | 100,000 | **0.036** (0.037) | over 300 s | 0.044 (0.045) | 0.046 (0.047) | 0.061 (0.062) |
| logistic, 4 smooths | 1,000 | 0.249 (0.284) | **0.246** (0.293) | 0.246 (0.292) | 0.296 (0.318) | 0.391 (0.457) |
| logistic, 4 smooths | 10,000 | **0.112** (0.121) | 0.124 (0.127) | 0.124 (0.127) | 0.150 (0.150) | 0.175 (0.190) |
| logistic, 4 smooths | 100,000 | **0.034** (0.034) | 0.042 (0.043) | 0.042 (0.043) | 0.044 (0.046) | 0.056 (0.057) |
| Poisson, 4 smooths | 1,000 | **0.113** (0.118) | 0.126 (0.146) | 0.127 (0.145) | 0.159 (0.160) | 0.243 (0.270) |
| Poisson, 4 smooths | 10,000 | **0.054** (0.059) | 0.060 (0.060) | 0.060 (0.061) | 0.072 (0.072) | 0.084 (0.090) |
| Poisson, 4 smooths | 100,000 | **0.020** (0.022) | 0.033 (0.034) | 0.033 (0.033) | 0.022 (0.027) | 0.027 (0.029) |
| gamma, 4 smooths | 1,000 | **0.113** (0.124) | 0.119 (0.134) | 0.120 (0.134) | 0.186 (0.186) | 0.198 (0.256) |
| gamma, 4 smooths | 10,000 | **0.050** (0.057) | 0.054 (0.057) | 0.056 (0.058) | 0.070 (0.073) | 0.070 (0.087) |
| gamma, 4 smooths | 100,000 | **0.017** (0.019) | 0.036 (0.037) | 0.036 (0.037) | 0.020 (0.021) | 0.024 (0.025) |
| negative binomial, 4 smooths | 1,000 | **0.182** (0.216) | 0.189 (0.228) | 0.188 (0.229) |  |  |
| negative binomial, 4 smooths | 10,000 | 0.073 (0.077) | **0.072** (0.074) | 0.072 (0.075) |  |  |
| negative binomial, 4 smooths | 100,000 | **0.029** (0.032) | 0.041 (0.044) | 0.041 (0.044) |  |  |
| tensor product | 1,000 | 0.176 (0.183) | 0.153 (0.174) | 0.153 (0.174) | 0.148 (0.185) | **0.147** (0.183) |
| tensor product | 10,000 | 0.061 (0.073) | 0.066 (0.068) | 0.065 (0.068) | **0.058** (0.069) | 0.062 (0.068) |
| tensor product | 100,000 | 0.025 (0.025) | 0.044 (0.045) | 0.044 (0.045) | **0.019** (0.023) | 0.023 (0.025) |
| 2-D surface | 1,000 | 0.152 (0.180) | **0.146** (0.188) | 0.146 (0.188) |  |  |
| 2-D surface | 10,000 | 0.066 (0.070) | **0.062** (0.065) | 0.062 (0.065) |  |  |
| 2-D surface | 100,000 | **0.022** (0.025) | 0.028 (0.029) | 0.030 (0.031) |  |  |
| random intercept | 1,000 | 0.309 (0.310) | **0.308** (0.311) | 0.308 (0.311) | 0.363 (0.372) | 0.362 (0.384) |
| random intercept | 10,000 | 0.126 (0.134) | **0.125** (0.134) | 0.125 (0.134) | 0.128 (0.136) | 0.132 (0.141) |
| random intercept | 100,000 | 0.041 (0.041) | over 300 s | **0.041** (0.041) | 0.041 (0.041) | 0.041 (0.042) |
| smooth per group | 1,000 | **0.173** (0.193) | 0.182 (0.190) | 0.182 (0.190) | 0.234 (0.245) | 0.284 (0.293) |
| smooth per group | 10,000 | **0.053** (0.066) | 0.057 (0.072) | 0.058 (0.072) | 0.068 (0.083) | 0.085 (0.092) |
| smooth per group | 100,000 | **0.023** (0.023) | 0.036 (0.037) | 0.036 (0.036) | 0.028 (0.029) | 0.042 (0.043) |

## Fits that did not finish

- `mgcv_gam`, 20 smooths, 100,000 rows, seed 0: over 300 s
- `mgcv_gam`, 20 smooths, 100,000 rows, seed 1: not run, over 300 s at 100,000 rows
- `mgcv_gam`, 20 smooths, 100,000 rows, seed 2: not run, over 300 s at 100,000 rows
- `mgcv_gam`, random intercept, 100,000 rows, seed 0: over 300 s
- `mgcv_gam`, random intercept, 100,000 rows, seed 1: not run, over 300 s at 100,000 rows
- `mgcv_gam`, random intercept, 100,000 rows, seed 2: not run, over 300 s at 100,000 rows
- `gam`: gamfit, defaults (smoothing chosen by REML/LAML), version 0.1.280
- `mgcv_gam`: mgcv `gam(method = "REML")`, version 1.9.4
- Measured on AMD EPYC 9V74 80-Core Processor, Linux, 4 threads, 2026-12-28.

## Hard models: Where gam is slower

gam fits slower than the fastest other tool that chooses the smoothing in 16 of 65 cases.

| model | rows | gam, s | fastest other, s | tool | times slower |
|---|--:|--:|--:|---|--:|
| clusters, 4-D matern k=12, 4,800 rows | 4,800 | no fit | 2.13 | `mgcv_gam` |  |
| by population, 16-D matern k=12, 768 rows | 768 | no fit | 0.783 | `mgcv_gam` |  |
| by longitude, 6-D matern k=24, 768 rows | 768 | 2.8 | 0.528 | `mgcv_gam` | 5.3 |
| by population, 16-D matern k=6, 768 rows | 768 | 3.56 | 0.807 | `mgcv_gam` | 4.4 |
| by population, 16-D matern k=24, 768 rows | 768 | 3.18 | 0.793 | `mgcv_gam` | 4.0 |
| one region, 16-D duchon k=4, 16 rows | 16 | 0.159 | 0.06 | `mgcv_gam` | 2.7 |
| by latitude, 6-D matern k=24, 768 rows | 768 | 1.21 | 0.553 | `mgcv_gam` | 2.2 |
| by longitude, 6-D matern k=12, 768 rows | 768 | 1.12 | 0.509 | `mgcv_gam` | 2.2 |
| by latitude, 6-D matern k=12, 768 rows | 768 | 1.17 | 0.536 | `mgcv_gam` | 2.2 |
| clusters, 4-D matern k=24, 4,800 rows | 4,800 | 4.71 | 2.94 | `mgcv_gam` | 1.6 |
| fractional, 1-D matern k=24, 409 rows | 409 | 0.247 | 0.208 | `mgcv_gam` | 1.2 |
| clusters, 4-D thin plate k=24, 4,800 rows | 4,800 | 2.12 | 1.88 | `mgcv_gam` | 1.1 |
| by latitude, 6-D matern k=6, 768 rows | 768 | 0.584 | 0.525 | `mgcv_gam` | 1.1 |
| sine, 1-D matern k=24, 409 rows | 409 | 0.215 | 0.197 | `mgcv_gam` | 1.1 |
| one region, 3-D thin plate k=12, 4,800 rows | 4,800 | 0.494 | 0.467 | `mgcv_gam` | 1.1 |
| disease, 16-D matern k=24, 3,200 rows | 3,200 | 3.88 | 3.77 | `mgcv_gam` | 1.0 |

## Hard models: Fit time, seconds

| model | rows | `gam` | `mgcv_gam` |
|---|--:|--:|--:|
| demand, 5 days | 48 | **0.0221** | 2.16 |
| demand, 31 days | 360 | **0.0233** | 1.56 |
| disease, 16-D thin plate k=24, 3,200 rows | 3,200 | **0.258** |  |
| disease, 16-D duchon k=24, 3,200 rows | 3,200 | **0.148** | 3.89 |
| disease, 16-D matern k=24, 3,200 rows | 3,200 | 3.88 | **3.77** |
| one region, 16-D thin plate k=6, 4,800 rows | 4,800 | **0.119** |  |
| one region, 16-D thin plate k=12, 4,800 rows | 4,800 | **0.146** |  |
| one region, 16-D thin plate k=24, 4,800 rows | 4,800 | **0.706** |  |
| one region, 16-D duchon k=6, 4,800 rows | 4,800 | **0.125** | 4.19 |
| one region, 16-D duchon k=12, 4,800 rows | 4,800 | **0.146** | 4.2 |
| one region, 16-D duchon k=6, 48 rows | 48 | **0.0157** | 0.032 |
| one region, 16-D duchon k=6, 96 rows | 96 | **0.0183** | 0.131 |
| one region, 16-D duchon k=6, 480 rows | 480 | **0.0433** | 0.494 |
| one region, 16-D duchon k=4, 9 rows | 9 | **0.102** | 0.616 |
| one region, 16-D duchon k=4, 16 rows | 16 | 0.159 | **0.06** |
| one region, 16-D duchon k=4, 48 rows | 48 | **0.0137** | 0.036 |
| one region, 16-D duchon k=24, 4,800 rows | 4,800 | **0.735** | 4.98 |
| one region, 16-D matern k=6, 4,800 rows | 4,800 | **0.848** | 4.9 |
| one region, 16-D matern k=12, 4,800 rows | 4,800 | **1.29** | 4.92 |
| one region, 16-D matern k=24, 4,800 rows | 4,800 | **2.55** | 4.73 |
| one region, 3-D thin plate k=6, 4,800 rows | 4,800 | **0.255** | 0.463 |
| one region, 3-D thin plate k=12, 4,800 rows | 4,800 | 0.494 | **0.467** |
| one region, 3-D thin plate k=24, 4,800 rows | 4,800 | **1.05** | 2.61 |
| one region, 3-D duchon k=6, 4,800 rows | 4,800 | **0.101** | 2.1 |
| one region, 3-D duchon k=12, 4,800 rows | 4,800 | **0.358** | 2.14 |
| one region, 3-D duchon k=24, 4,800 rows | 4,800 | **0.978** | 2.64 |
| one region, 3-D matern k=6, 4,800 rows | 4,800 | **0.974** | 2.05 |
| one region, 3-D matern k=12, 4,800 rows | 4,800 | **1.26** | 2.1 |
| one region, 3-D matern k=24, 4,800 rows | 4,800 | **2.21** | 2.42 |
| clusters, 16-D thin plate k=12, 4,800 rows | 4,800 | **0.147** |  |
| clusters, 16-D duchon k=12, 4,800 rows | 4,800 | **0.154** | 4.21 |
| clusters, 16-D matern k=12, 4,800 rows | 4,800 | **1.62** | 4.82 |
| clusters, 4-D thin plate k=6, 4,800 rows | 4,800 | **0.299** | 0.701 |
| clusters, 4-D thin plate k=12, 4,800 rows | 4,800 | **0.181** | 0.577 |
| clusters, 4-D thin plate k=24, 4,800 rows | 4,800 | 2.12 | **1.88** |
| clusters, 4-D duchon k=6, 4,800 rows | 4,800 | **0.106** | 2.35 |
| clusters, 4-D duchon k=12, 4,800 rows | 4,800 | **0.134** | 2.35 |
| clusters, 4-D duchon k=24, 4,800 rows | 4,800 | **0.843** | 3.12 |
| clusters, 4-D matern k=6, 4,800 rows | 4,800 | **1.7** | 2.12 |
| clusters, 4-D matern k=12, 4,800 rows | 4,800 | failed | **2.13** |
| clusters, 4-D matern k=24, 4,800 rows | 4,800 | 4.71 | **2.94** |
| by population, 16-D thin plate k=6, 768 rows | 768 | **0.0628** |  |
| by population, 16-D thin plate k=12, 768 rows | 768 | **0.237** |  |
| by population, 16-D thin plate k=24, 768 rows | 768 | **0.193** |  |
| by population, 16-D duchon k=6, 768 rows | 768 | **0.029** | 0.771 |
| by population, 16-D duchon k=12, 768 rows | 768 | **0.0333** | 0.777 |
| by population, 16-D duchon k=24, 768 rows | 768 | **0.534** | 0.834 |
| by population, 16-D matern k=6, 768 rows | 768 | 3.56 | **0.807** |
| by population, 16-D matern k=12, 768 rows | 768 | failed | **0.783** |
| by population, 16-D matern k=24, 768 rows | 768 | 3.18 | **0.793** |
| by population, 16-D duchon k=50, 768 rows | 768 | **1.93** | 2.46 |
| by population, 16-D duchon k=50, marginal slope, one range per axis, 768 rows | 768 | **1.4** |  |
| by latitude, 6-D thin plate k=6, 768 rows | 768 | **0.188** | 0.715 |
| by latitude, 6-D thin plate k=12, 768 rows | 768 | **0.0914** | 0.689 |
| by latitude, 6-D thin plate k=24, 768 rows | 768 | **0.201** | 0.708 |
| by latitude, 6-D duchon k=6, 768 rows | 768 | **0.0263** | 0.546 |
| by latitude, 6-D duchon k=12, 768 rows | 768 | **0.0319** | 0.559 |
| by latitude, 6-D duchon k=24, 768 rows | 768 | **0.0483** | 0.614 |
| by latitude, 6-D matern k=6, 768 rows | 768 | 0.584 | **0.525** |
| by latitude, 6-D matern k=12, 768 rows | 768 | 1.17 | **0.536** |
| by latitude, 6-D matern k=24, 768 rows | 768 | 1.21 | **0.553** |
| by longitude, 6-D thin plate k=6, 768 rows | 768 | **0.232** | 1.43 |
| by longitude, 6-D thin plate k=12, 768 rows | 768 | **0.133** | 1.32 |
| by longitude, 6-D thin plate k=24, 768 rows | 768 | **0.243** | 1.3 |
| by longitude, 6-D duchon k=6, 768 rows | 768 | **0.0283** | 0.561 |
| by longitude, 6-D duchon k=12, 768 rows | 768 | **0.105** | 0.524 |
| by longitude, 6-D duchon k=24, 768 rows | 768 | **0.23** | 0.524 |
| by longitude, 6-D matern k=6, 768 rows | 768 | **0.254** | 0.526 |
| by longitude, 6-D matern k=12, 768 rows | 768 | 1.12 | **0.509** |
| by longitude, 6-D matern k=24, 768 rows | 768 | 2.8 | **0.528** |
| fractional, 1-D matern k=24, 409 rows | 409 | 0.247 | **0.208** |
| random walk, 1-D matern k=24, 409 rows | 409 | **0.0704** | 0.172 |
| sine, 1-D matern k=24, 409 rows | 409 | 0.215 | **0.197** |
| cliff, 16-D matern k=16, 4,800 rows | 4,800 | **1.75** | 4.98 |
| one region, 16-D thin plate k=12, flexible(probit), 4,800 rows | 4,800 | **2.59** |  |
| one region, 16-D thin plate k=24, flexible(probit), 4,800 rows | 4,800 | **3.64** |  |
| by latitude, 6-D thin plate k=24, flexible(probit), 768 rows | 768 | **0.394** |  |
| one region, 16-D thin plate k=6, flexible(probit), 4,800 rows | 4,800 | **2.79** |  |
| by population, 16-D thin plate k=24, flexible(probit), 768 rows | 768 | **1.08** |  |
| by population, 16-D thin plate k=6, flexible(probit), 768 rows | 768 | **0.853** |  |
| by latitude, 6-D duchon k=12, flexible(probit), 768 rows | 768 | **1.04** |  |
| by latitude, 6-D duchon k=24, flexible(probit), 768 rows | 768 | **1.2** |  |
| by latitude, 6-D duchon k=6, flexible(probit), 768 rows | 768 | **0.956** |  |
| by latitude, 6-D thin plate k=6, flexible(probit), 768 rows | 768 | **1.01** |  |
| by population, 16-D thin plate k=12, flexible(probit), 768 rows | 768 | **0.377** |  |
| one region, 3-D matern k=12, marginal slope, 4,800 rows | 4,800 | **18.5** |  |
| by longitude, 6-D matern k=12, marginal slope, 768 rows | 768 | **3.78** |  |
| by population, 16-D matern k=12, marginal slope, 768 rows | 768 | failed |  |
| by population, 16-D matern k=24, marginal slope, 768 rows | 768 | failed |  |
| five groups, 7-D default duchon k=9, marginal slope, pooled score law, 20,000 rows | 20,000 | **3.01** |  |

## Hard models: Prediction time for as many new rows, seconds

| model | rows | `gam` | `mgcv_gam` |
|---|--:|--:|--:|
| demand, 5 days | 48 | **0.000555** | 0.005 |
| demand, 31 days | 360 | **0.00081** | 0.006 |
| disease, 16-D thin plate k=24, 3,200 rows | 3,200 | **0.00934** |  |
| disease, 16-D duchon k=24, 3,200 rows | 3,200 | **0.0111** | 1.51 |
| disease, 16-D matern k=24, 3,200 rows | 3,200 | **0.00672** | 1.55 |
| one region, 16-D thin plate k=6, 4,800 rows | 4,800 | **0.00769** |  |
| one region, 16-D thin plate k=12, 4,800 rows | 4,800 | **0.00829** |  |
| one region, 16-D thin plate k=24, 4,800 rows | 4,800 | **0.0121** |  |
| one region, 16-D duchon k=6, 4,800 rows | 4,800 | **0.014** | 2.39 |
| one region, 16-D duchon k=12, 4,800 rows | 4,800 | **0.0151** | 2.31 |
| one region, 16-D duchon k=6, 48 rows | 48 | **0.00117** | 0.006 |
| one region, 16-D duchon k=6, 96 rows | 96 | **0.00118** | 0.008 |
| one region, 16-D duchon k=6, 480 rows | 480 | **0.00218** | 0.055 |
| one region, 16-D duchon k=4, 9 rows | 9 | **0.00115** | 0.006 |
| one region, 16-D duchon k=4, 16 rows | 16 | **0.00103** | 0.005 |
| one region, 16-D duchon k=4, 48 rows | 48 | **0.00113** | 0.006 |
| one region, 16-D duchon k=24, 4,800 rows | 4,800 | **0.0159** | 2.31 |
| one region, 16-D matern k=6, 4,800 rows | 4,800 | **0.00762** | 2.27 |
| one region, 16-D matern k=12, 4,800 rows | 4,800 | **0.00844** | 2.3 |
| one region, 16-D matern k=24, 4,800 rows | 4,800 | **0.00897** | 2.31 |
| one region, 3-D thin plate k=6, 4,800 rows | 4,800 | **0.00668** | 0.048 |
| one region, 3-D thin plate k=12, 4,800 rows | 4,800 | **0.00715** | 0.045 |
| one region, 3-D thin plate k=24, 4,800 rows | 4,800 | **0.00817** | 0.057 |
| one region, 3-D duchon k=6, 4,800 rows | 4,800 | **0.00926** | 0.762 |
| one region, 3-D duchon k=12, 4,800 rows | 4,800 | **0.0087** | 0.68 |
| one region, 3-D duchon k=24, 4,800 rows | 4,800 | **0.0103** | 0.683 |
| one region, 3-D matern k=6, 4,800 rows | 4,800 | **0.0057** | 0.729 |
| one region, 3-D matern k=12, 4,800 rows | 4,800 | **0.00734** | 0.733 |
| one region, 3-D matern k=24, 4,800 rows | 4,800 | **0.00785** | 0.753 |
| clusters, 16-D thin plate k=12, 4,800 rows | 4,800 | **0.0091** |  |
| clusters, 16-D duchon k=12, 4,800 rows | 4,800 | **0.0147** | 2.34 |
| clusters, 16-D matern k=12, 4,800 rows | 4,800 | **0.00869** | 2.33 |
| clusters, 4-D thin plate k=6, 4,800 rows | 4,800 | **0.00631** | 0.096 |
| clusters, 4-D thin plate k=12, 4,800 rows | 4,800 | **0.00826** | 0.097 |
| clusters, 4-D thin plate k=24, 4,800 rows | 4,800 | **0.00935** | 0.105 |
| clusters, 4-D duchon k=6, 4,800 rows | 4,800 | **0.00817** | 0.823 |
| clusters, 4-D duchon k=12, 4,800 rows | 4,800 | **0.00839** | 0.748 |
| clusters, 4-D duchon k=24, 4,800 rows | 4,800 | **0.00959** | 0.891 |
| clusters, 4-D matern k=6, 4,800 rows | 4,800 | **0.00609** | 0.879 |
| clusters, 4-D matern k=12, 4,800 rows | 4,800 | failed | **0.864** |
| clusters, 4-D matern k=24, 4,800 rows | 4,800 | **0.00831** | 0.91 |
| by population, 16-D thin plate k=6, 768 rows | 768 | **0.00258** |  |
| by population, 16-D thin plate k=12, 768 rows | 768 | **0.00268** |  |
| by population, 16-D thin plate k=24, 768 rows | 768 | **0.00357** |  |
| by population, 16-D duchon k=6, 768 rows | 768 | **0.00393** | 0.137 |
| by population, 16-D duchon k=12, 768 rows | 768 | **0.00404** | 0.142 |
| by population, 16-D duchon k=24, 768 rows | 768 | **0.00428** | 0.129 |
| by population, 16-D matern k=6, 768 rows | 768 | **0.00229** | 0.131 |
| by population, 16-D matern k=12, 768 rows | 768 | failed | **0.134** |
| by population, 16-D matern k=24, 768 rows | 768 | **0.00258** | 0.127 |
| by population, 16-D duchon k=50, 768 rows | 768 | **0.00581** | 0.133 |
| by population, 16-D duchon k=50, marginal slope, one range per axis, 768 rows | 768 | **0.131** |  |
| by latitude, 6-D thin plate k=6, 768 rows | 768 | **0.00164** | 0.016 |
| by latitude, 6-D thin plate k=12, 768 rows | 768 | **0.00193** | 0.016 |
| by latitude, 6-D thin plate k=24, 768 rows | 768 | **0.00229** | 0.015 |
| by latitude, 6-D duchon k=6, 768 rows | 768 | **0.00213** | 0.046 |
| by latitude, 6-D duchon k=12, 768 rows | 768 | **0.00198** | 0.047 |
| by latitude, 6-D duchon k=24, 768 rows | 768 | **0.00237** | 0.085 |
| by latitude, 6-D matern k=6, 768 rows | 768 | **0.0015** | 0.045 |
| by latitude, 6-D matern k=12, 768 rows | 768 | **0.0017** | 0.046 |
| by latitude, 6-D matern k=24, 768 rows | 768 | **0.002** | 0.046 |
| by longitude, 6-D thin plate k=6, 768 rows | 768 | **0.00191** | 0.016 |
| by longitude, 6-D thin plate k=12, 768 rows | 768 | **0.00202** | 0.016 |
| by longitude, 6-D thin plate k=24, 768 rows | 768 | **0.00291** | 0.016 |
| by longitude, 6-D duchon k=6, 768 rows | 768 | **0.00211** | 0.045 |
| by longitude, 6-D duchon k=12, 768 rows | 768 | **0.0026** | 0.047 |
| by longitude, 6-D duchon k=24, 768 rows | 768 | **0.00289** | 0.049 |
| by longitude, 6-D matern k=6, 768 rows | 768 | **0.00181** | 0.07 |
| by longitude, 6-D matern k=12, 768 rows | 768 | **0.00173** | 0.068 |
| by longitude, 6-D matern k=24, 768 rows | 768 | **0.00224** | 0.054 |
| fractional, 1-D matern k=24, 409 rows | 409 | **0.000715** | 0.011 |
| random walk, 1-D matern k=24, 409 rows | 409 | **0.000659** | 0.011 |
| sine, 1-D matern k=24, 409 rows | 409 | **0.000677** | 0.011 |
| cliff, 16-D matern k=16, 4,800 rows | 4,800 | **0.00706** | 2.28 |
| one region, 16-D thin plate k=12, flexible(probit), 4,800 rows | 4,800 | **0.582** |  |
| one region, 16-D thin plate k=24, flexible(probit), 4,800 rows | 4,800 | **0.571** |  |
| by latitude, 6-D thin plate k=24, flexible(probit), 768 rows | 768 | **0.0443** |  |
| one region, 16-D thin plate k=6, flexible(probit), 4,800 rows | 4,800 | **0.329** |  |
| by population, 16-D thin plate k=24, flexible(probit), 768 rows | 768 | **0.00359** |  |
| by population, 16-D thin plate k=6, flexible(probit), 768 rows | 768 | **0.0436** |  |
| by latitude, 6-D duchon k=12, flexible(probit), 768 rows | 768 | **0.105** |  |
| by latitude, 6-D duchon k=24, flexible(probit), 768 rows | 768 | **0.107** |  |
| by latitude, 6-D duchon k=6, flexible(probit), 768 rows | 768 | **0.0804** |  |
| by latitude, 6-D thin plate k=6, flexible(probit), 768 rows | 768 | **0.194** |  |
| by population, 16-D thin plate k=12, flexible(probit), 768 rows | 768 | **0.0455** |  |
| one region, 3-D matern k=12, marginal slope, 4,800 rows | 4,800 | **1.47** |  |
| by longitude, 6-D matern k=12, marginal slope, 768 rows | 768 | **1.05** |  |
| by population, 16-D matern k=12, marginal slope, 768 rows | 768 | failed |  |
| by population, 16-D matern k=24, marginal slope, 768 rows | 768 | failed |  |
| five groups, 7-D default duchon k=9, marginal slope, pooled score law, 20,000 rows | 20,000 | **0.68** |  |

## Hard models: Peak memory of the process, MB

| model | rows | `gam` | `mgcv_gam` |
|---|--:|--:|--:|
| demand, 5 days | 48 | **114** | 163 |
| demand, 31 days | 360 | **116** | 171 |
| disease, 16-D thin plate k=24, 3,200 rows | 3,200 | **123** |  |
| disease, 16-D duchon k=24, 3,200 rows | 3,200 | **125** | 1640 |
| disease, 16-D matern k=24, 3,200 rows | 3,200 | **128** | 1500 |
| one region, 16-D thin plate k=6, 4,800 rows | 4,800 | **120** |  |
| one region, 16-D thin plate k=12, 4,800 rows | 4,800 | **121** |  |
| one region, 16-D thin plate k=24, 4,800 rows | 4,800 | **133** |  |
| one region, 16-D duchon k=6, 4,800 rows | 4,800 | **123** | 1574 |
| one region, 16-D duchon k=12, 4,800 rows | 4,800 | **125** | 1574 |
| one region, 16-D duchon k=6, 48 rows | 48 | **113** | 154 |
| one region, 16-D duchon k=6, 96 rows | 96 | **113** | 159 |
| one region, 16-D duchon k=6, 480 rows | 480 | **114** | 225 |
| one region, 16-D duchon k=4, 9 rows | 9 | **112** | 220 |
| one region, 16-D duchon k=4, 16 rows | 16 | **112** | 153 |
| one region, 16-D duchon k=4, 48 rows | 48 | **113** | 154 |
| one region, 16-D duchon k=24, 4,800 rows | 4,800 | **136** | 1574 |
| one region, 16-D matern k=6, 4,800 rows | 4,800 | **125** | 1635 |
| one region, 16-D matern k=12, 4,800 rows | 4,800 | **126** | 1635 |
| one region, 16-D matern k=24, 4,800 rows | 4,800 | **140** | 1635 |
| one region, 3-D thin plate k=6, 4,800 rows | 4,800 | **118** | 216 |
| one region, 3-D thin plate k=12, 4,800 rows | 4,800 | **120** | 216 |
| one region, 3-D thin plate k=24, 4,800 rows | 4,800 | **132** | 220 |
| one region, 3-D duchon k=6, 4,800 rows | 4,800 | **119** | 551 |
| one region, 3-D duchon k=12, 4,800 rows | 4,800 | **121** | 582 |
| one region, 3-D duchon k=24, 4,800 rows | 4,800 | **132** | 568 |
| one region, 3-D matern k=6, 4,800 rows | 4,800 | **119** | 581 |
| one region, 3-D matern k=12, 4,800 rows | 4,800 | **122** | 581 |
| one region, 3-D matern k=24, 4,800 rows | 4,800 | **136** | 582 |
| clusters, 16-D thin plate k=12, 4,800 rows | 4,800 | **122** |  |
| clusters, 16-D duchon k=12, 4,800 rows | 4,800 | **125** | 1574 |
| clusters, 16-D matern k=12, 4,800 rows | 4,800 | **125** | 1635 |
| clusters, 4-D thin plate k=6, 4,800 rows | 4,800 | **117** | 219 |
| clusters, 4-D thin plate k=12, 4,800 rows | 4,800 | **120** | 219 |
| clusters, 4-D thin plate k=24, 4,800 rows | 4,800 | **133** | 221 |
| clusters, 4-D duchon k=6, 4,800 rows | 4,800 | **117** | 629 |
| clusters, 4-D duchon k=12, 4,800 rows | 4,800 | **120** | 629 |
| clusters, 4-D duchon k=24, 4,800 rows | 4,800 | **132** | 661 |
| clusters, 4-D matern k=6, 4,800 rows | 4,800 | **120** | 629 |
| clusters, 4-D matern k=12, 4,800 rows | 4,800 | failed | **629** |
| clusters, 4-D matern k=24, 4,800 rows | 4,800 | **136** | 644 |
| by population, 16-D thin plate k=6, 768 rows | 768 | **114** |  |
| by population, 16-D thin plate k=12, 768 rows | 768 | **116** |  |
| by population, 16-D thin plate k=24, 768 rows | 768 | **120** |  |
| by population, 16-D duchon k=6, 768 rows | 768 | **115** | 342 |
| by population, 16-D duchon k=12, 768 rows | 768 | **116** | 342 |
| by population, 16-D duchon k=24, 768 rows | 768 | **121** | 359 |
| by population, 16-D matern k=6, 768 rows | 768 | **115** | 351 |
| by population, 16-D matern k=12, 768 rows | 768 | failed | **351** |
| by population, 16-D matern k=24, 768 rows | 768 | **124** | 353 |
| by population, 16-D duchon k=50, 768 rows | 768 | **125** | 392 |
| by population, 16-D duchon k=50, marginal slope, one range per axis, 768 rows | 768 | **142** |  |
| by latitude, 6-D thin plate k=6, 768 rows | 768 | **114** | 192 |
| by latitude, 6-D thin plate k=12, 768 rows | 768 | **115** | 192 |
| by latitude, 6-D thin plate k=24, 768 rows | 768 | **120** | 192 |
| by latitude, 6-D duchon k=6, 768 rows | 768 | **115** | 244 |
| by latitude, 6-D duchon k=12, 768 rows | 768 | **115** | 254 |
| by latitude, 6-D duchon k=24, 768 rows | 768 | **121** | 261 |
| by latitude, 6-D matern k=6, 768 rows | 768 | **115** | 270 |
| by latitude, 6-D matern k=12, 768 rows | 768 | **116** | 270 |
| by latitude, 6-D matern k=24, 768 rows | 768 | **122** | 270 |
| by longitude, 6-D thin plate k=6, 768 rows | 768 | **114** | 192 |
| by longitude, 6-D thin plate k=12, 768 rows | 768 | **115** | 192 |
| by longitude, 6-D thin plate k=24, 768 rows | 768 | **121** | 192 |
| by longitude, 6-D duchon k=6, 768 rows | 768 | **114** | 246 |
| by longitude, 6-D duchon k=12, 768 rows | 768 | **116** | 243 |
| by longitude, 6-D duchon k=24, 768 rows | 768 | **121** | 243 |
| by longitude, 6-D matern k=6, 768 rows | 768 | **115** | 270 |
| by longitude, 6-D matern k=12, 768 rows | 768 | **116** | 270 |
| by longitude, 6-D matern k=24, 768 rows | 768 | **121** | 270 |
| fractional, 1-D matern k=24, 409 rows | 409 | **115** | 190 |
| random walk, 1-D matern k=24, 409 rows | 409 | **115** | 190 |
| sine, 1-D matern k=24, 409 rows | 409 | **115** | 190 |
| cliff, 16-D matern k=16, 4,800 rows | 4,800 | **129** | 1635 |
| one region, 16-D thin plate k=12, flexible(probit), 4,800 rows | 4,800 | **143** |  |
| one region, 16-D thin plate k=24, flexible(probit), 4,800 rows | 4,800 | **152** |  |
| by latitude, 6-D thin plate k=24, flexible(probit), 768 rows | 768 | **123** |  |
| one region, 16-D thin plate k=6, flexible(probit), 4,800 rows | 4,800 | **148** |  |
| by population, 16-D thin plate k=24, flexible(probit), 768 rows | 768 | **120** |  |
| by population, 16-D thin plate k=6, flexible(probit), 768 rows | 768 | **122** |  |
| by latitude, 6-D duchon k=12, flexible(probit), 768 rows | 768 | **123** |  |
| by latitude, 6-D duchon k=24, flexible(probit), 768 rows | 768 | **123** |  |
| by latitude, 6-D duchon k=6, flexible(probit), 768 rows | 768 | **124** |  |
| by latitude, 6-D thin plate k=6, flexible(probit), 768 rows | 768 | **122** |  |
| by population, 16-D thin plate k=12, flexible(probit), 768 rows | 768 | **124** |  |
| one region, 3-D matern k=12, marginal slope, 4,800 rows | 4,800 | **190** |  |
| by longitude, 6-D matern k=12, marginal slope, 768 rows | 768 | **125** |  |
| by population, 16-D matern k=12, marginal slope, 768 rows | 768 | failed |  |
| by population, 16-D matern k=24, marginal slope, 768 rows | 768 | failed |  |
| five groups, 7-D default duchon k=9, marginal slope, pooled score law, 20,000 rows | 20,000 | **254** |  |

## Hard models: Error: RMSE to the true mean, as a share of its standard deviation (worst data set)

| model | rows | `gam` | `mgcv_gam` |
|---|--:|--:|--:|
| demand, 5 days | 48 | **0.088** | 0.096 |
| demand, 31 days | 360 | **0.054** | 0.055 |
| disease, 16-D thin plate k=24, 3,200 rows | 3,200 | **0.839** |  |
| disease, 16-D duchon k=24, 3,200 rows | 3,200 | **0.735** | 0.739 |
| disease, 16-D matern k=24, 3,200 rows | 3,200 | 0.739 | **0.721** |
| one region, 16-D thin plate k=6, 4,800 rows | 4,800 | **0.821** |  |
| one region, 16-D thin plate k=12, 4,800 rows | 4,800 | **0.803** |  |
| one region, 16-D thin plate k=24, 4,800 rows | 4,800 | **0.811** |  |
| one region, 16-D duchon k=6, 4,800 rows | 4,800 | **0.805** | 0.806 |
| one region, 16-D duchon k=12, 4,800 rows | 4,800 | 0.808 | **0.806** |
| one region, 16-D duchon k=6, 48 rows | 48 | 0.935 | **0.927** |
| one region, 16-D duchon k=6, 96 rows | 96 | 0.830 | **0.812** |
| one region, 16-D duchon k=6, 480 rows | 480 | 0.818 | **0.814** |
| one region, 16-D duchon k=4, 9 rows | 9 | 0.561 | **0.553** |
| one region, 16-D duchon k=4, 16 rows | 16 | 0.799 | **0.686** |
| one region, 16-D duchon k=4, 48 rows | 48 | 0.924 | **0.891** |
| one region, 16-D duchon k=24, 4,800 rows | 4,800 | 0.803 | **0.803** |
| one region, 16-D matern k=6, 4,800 rows | 4,800 | 0.818 | **0.804** |
| one region, 16-D matern k=12, 4,800 rows | 4,800 | **0.803** | 0.804 |
| one region, 16-D matern k=24, 4,800 rows | 4,800 | **0.799** | 0.805 |
| one region, 3-D thin plate k=6, 4,800 rows | 4,800 | 0.887 | **0.879** |
| one region, 3-D thin plate k=12, 4,800 rows | 4,800 | **0.858** | 0.860 |
| one region, 3-D thin plate k=24, 4,800 rows | 4,800 | 0.856 | **0.852** |
| one region, 3-D duchon k=6, 4,800 rows | 4,800 | 0.874 | **0.871** |
| one region, 3-D duchon k=12, 4,800 rows | 4,800 | **0.858** | 0.858 |
| one region, 3-D duchon k=24, 4,800 rows | 4,800 | **0.853** | 0.854 |
| one region, 3-D matern k=6, 4,800 rows | 4,800 | 0.875 | **0.863** |
| one region, 3-D matern k=12, 4,800 rows | 4,800 | **0.855** | 0.857 |
| one region, 3-D matern k=24, 4,800 rows | 4,800 | 0.854 | **0.853** |
| clusters, 16-D thin plate k=12, 4,800 rows | 4,800 | **0.309** |  |
| clusters, 16-D duchon k=12, 4,800 rows | 4,800 | 0.282 | **0.276** |
| clusters, 16-D matern k=12, 4,800 rows | 4,800 | 0.278 | **0.245** |
| clusters, 4-D thin plate k=6, 4,800 rows | 4,800 | 0.348 | **0.215** |
| clusters, 4-D thin plate k=12, 4,800 rows | 4,800 | 0.282 | **0.215** |
| clusters, 4-D thin plate k=24, 4,800 rows | 4,800 | 0.215 | **0.208** |
| clusters, 4-D duchon k=6, 4,800 rows | 4,800 | 0.332 | **0.297** |
| clusters, 4-D duchon k=12, 4,800 rows | 4,800 | 0.291 | **0.264** |
| clusters, 4-D duchon k=24, 4,800 rows | 4,800 | 0.251 | **0.195** |
| clusters, 4-D matern k=6, 4,800 rows | 4,800 | **0.281** | 0.346 |
| clusters, 4-D matern k=12, 4,800 rows | 4,800 | failed | **0.278** |
| clusters, 4-D matern k=24, 4,800 rows | 4,800 | 0.215 | **0.195** |
| by population, 16-D thin plate k=6, 768 rows | 768 | **1.001** |  |
| by population, 16-D thin plate k=12, 768 rows | 768 | **1.000** |  |
| by population, 16-D thin plate k=24, 768 rows | 768 | **0.859** |  |
| by population, 16-D duchon k=6, 768 rows | 768 | **1.004** | 1.005 |
| by population, 16-D duchon k=12, 768 rows | 768 | 0.999 | **0.948** |
| by population, 16-D duchon k=24, 768 rows | 768 | 0.828 | **0.821** |
| by population, 16-D matern k=6, 768 rows | 768 | 0.997 | **0.862** |
| by population, 16-D matern k=12, 768 rows | 768 | failed | **0.862** |
| by population, 16-D matern k=24, 768 rows | 768 | 0.858 | **0.792** |
| by population, 16-D duchon k=50, 768 rows | 768 | 0.873 | **0.818** |
| by population, 16-D duchon k=50, marginal slope, one range per axis, 768 rows | 768 | **0.849** |  |
| by latitude, 6-D thin plate k=6, 768 rows | 768 | **1.001** | 5.027 |
| by latitude, 6-D thin plate k=12, 768 rows | 768 | **1.032** | 5.027 |
| by latitude, 6-D thin plate k=24, 768 rows | 768 | **1.016** | 5.027 |
| by latitude, 6-D duchon k=6, 768 rows | 768 | **1.001** | 1.001 |
| by latitude, 6-D duchon k=12, 768 rows | 768 | **1.001** | 1.001 |
| by latitude, 6-D duchon k=24, 768 rows | 768 | **1.001** | 1.001 |
| by latitude, 6-D matern k=6, 768 rows | 768 | 1.001 | **1.001** |
| by latitude, 6-D matern k=12, 768 rows | 768 | **1.001** | 1.001 |
| by latitude, 6-D matern k=24, 768 rows | 768 | 1.001 | **1.001** |
| by longitude, 6-D thin plate k=6, 768 rows | 768 | **0.925** | 2.266 |
| by longitude, 6-D thin plate k=12, 768 rows | 768 | **0.938** | 2.266 |
| by longitude, 6-D thin plate k=24, 768 rows | 768 | **0.933** | 2.266 |
| by longitude, 6-D duchon k=6, 768 rows | 768 | **0.926** | 0.926 |
| by longitude, 6-D duchon k=12, 768 rows | 768 | **0.925** | 0.926 |
| by longitude, 6-D duchon k=24, 768 rows | 768 | 0.924 | **0.922** |
| by longitude, 6-D matern k=6, 768 rows | 768 | 0.928 | **0.927** |
| by longitude, 6-D matern k=12, 768 rows | 768 | 0.935 | **0.928** |
| by longitude, 6-D matern k=24, 768 rows | 768 | **0.922** | 0.923 |
| fractional, 1-D matern k=24, 409 rows | 409 | **0.091** | 0.091 |
| random walk, 1-D matern k=24, 409 rows | 409 | 0.232 | **0.232** |
| sine, 1-D matern k=24, 409 rows | 409 | 0.007 | **0.007** |
| cliff, 16-D matern k=16, 4,800 rows | 4,800 | 0.363 | **0.363** |
| one region, 16-D thin plate k=12, flexible(probit), 4,800 rows | 4,800 | **0.801** |  |
| one region, 16-D thin plate k=24, flexible(probit), 4,800 rows | 4,800 | **0.807** |  |
| by latitude, 6-D thin plate k=24, flexible(probit), 768 rows | 768 | **1.016** |  |
| one region, 16-D thin plate k=6, flexible(probit), 4,800 rows | 4,800 | **0.809** |  |
| by population, 16-D thin plate k=24, flexible(probit), 768 rows | 768 | **0.853** |  |
| by population, 16-D thin plate k=6, flexible(probit), 768 rows | 768 | **1.001** |  |
| by latitude, 6-D duchon k=12, flexible(probit), 768 rows | 768 | **1.001** |  |
| by latitude, 6-D duchon k=24, flexible(probit), 768 rows | 768 | **1.001** |  |
| by latitude, 6-D duchon k=6, flexible(probit), 768 rows | 768 | **1.001** |  |
| by latitude, 6-D thin plate k=6, flexible(probit), 768 rows | 768 | **1.001** |  |
| by population, 16-D thin plate k=12, flexible(probit), 768 rows | 768 | **0.999** |  |
| one region, 3-D matern k=12, marginal slope, 4,800 rows | 4,800 | **0.865** |  |
| by longitude, 6-D matern k=12, marginal slope, 768 rows | 768 | **0.935** |  |
| by population, 16-D matern k=12, marginal slope, 768 rows | 768 | failed |  |
| by population, 16-D matern k=24, marginal slope, 768 rows | 768 | failed |  |
| five groups, 7-D default duchon k=9, marginal slope, pooled score law, 20,000 rows | 20,000 | **0.050** |  |

## Hard models: Against the last known result

Log loss of a new observation, and the time of the fit. The old numbers (hard.tsv) are cross-validated on other draws of the same kind of data, so only clear differences mean something.

| model | gam | mgcv | gam then | mgcv then | gam, s | gam then, s | |
|---|--:|--:|--:|--:|--:|--:|---|
| demand, 5 days |  |  |  |  | 0.0221 |  | no score was ever published |
| demand, 31 days |  |  |  |  | 0.0233 |  | no score was ever published |
| disease, 16-D thin plate k=24, 3,200 rows | 0.6636 |  |  |  | 0.258 |  | hit the suite's time limit on 2026-12-14 |
| disease, 16-D duchon k=24, 3,200 rows | 0.6480 | 0.6487 | 0.6610 | 0.6477 | 0.148 | 2.01 |  |
| disease, 16-D matern k=24, 3,200 rows | 0.6489 | 0.6462 |  |  | 3.88 |  | no score was ever published |
| one region, 16-D thin plate k=6, 4,800 rows | 0.2530 |  |  |  | 0.119 |  | mgcv cannot fit it |
| one region, 16-D thin plate k=12, 4,800 rows | 0.2475 |  |  |  | 0.146 |  | mgcv cannot fit it |
| one region, 16-D thin plate k=24, 4,800 rows | 0.2499 |  |  |  | 0.706 |  | mgcv cannot fit it |
| one region, 16-D duchon k=6, 4,800 rows | 0.2476 | 0.2478 | 0.2491 | 0.2498 | 0.125 | 2.3 |  |
| one region, 16-D duchon k=12, 4,800 rows | 0.2484 | 0.2477 | 0.2486 | 0.2489 | 0.146 | 2.99 |  |
| one region, 16-D duchon k=6, 48 rows | 0.2393 | 0.2313 |  |  | 0.0157 |  | gam refused it on 2026-12-14: identified rank not certified constant |
| one region, 16-D duchon k=6, 96 rows | 0.2755 | 0.2692 |  |  | 0.0183 |  | no score was ever published |
| one region, 16-D duchon k=6, 480 rows | 0.2431 | 0.2411 | 0.2463 | 0.2464 | 0.0433 | 0.454 |  |
| one region, 16-D duchon k=4, 9 rows | 2.9447 | 4.1358 | 0.5057 | 0.6712 | 0.102 | 0.389 | gam refused it on 2026-12-14: identified rank not certified constant |
| one region, 16-D duchon k=4, 16 rows | 1.5675 | 0.3983 | 0.4800 | 0.4993 | 0.159 | 0.358 |  |
| one region, 16-D duchon k=4, 48 rows | 0.2359 | 0.2269 |  |  | 0.0137 |  | gam refused it on 2026-12-14: identified rank not certified constant |
| one region, 16-D duchon k=24, 4,800 rows | 0.2473 | 0.2474 | 0.2474 | 0.2484 | 0.735 | 28.3 |  |
| one region, 16-D matern k=6, 4,800 rows | 0.2520 | 0.2469 |  |  | 0.848 |  | mgcv uses 18 functions; no score was ever published |
| one region, 16-D matern k=12, 4,800 rows | 0.2477 | 0.2469 |  |  | 1.29 |  | mgcv uses 18 functions; no score was ever published |
| one region, 16-D matern k=24, 4,800 rows | 0.2461 | 0.2474 |  |  | 2.55 |  | no score was ever published |
| one region, 3-D thin plate k=6, 4,800 rows | 0.2734 | 0.2728 | 0.2668 | 0.2693 | 0.255 | 3.35 | mgcv uses 11 functions |
| one region, 3-D thin plate k=12, 4,800 rows | 0.2650 | 0.2670 | 0.2595 | 0.2674 | 0.494 | 1.82 |  |
| one region, 3-D thin plate k=24, 4,800 rows | 0.2640 | 0.2632 | 0.2578 | 0.2578 | 1.05 | 4.95 |  |
| one region, 3-D duchon k=6, 4,800 rows | 0.2701 | 0.2684 | 0.2628 | 0.2628 | 0.101 | 2.13 |  |
| one region, 3-D duchon k=12, 4,800 rows | 0.2644 | 0.2645 | 0.2578 | 0.2578 | 0.358 | 12.7 |  |
| one region, 3-D duchon k=24, 4,800 rows | 0.2630 | 0.2636 | 0.2578 | 0.2578 | 0.978 | 24.7 |  |
| one region, 3-D matern k=6, 4,800 rows | 0.2695 | 0.2661 |  |  | 0.974 |  | no score was ever published |
| one region, 3-D matern k=12, 4,800 rows | 0.2641 | 0.2642 |  |  | 1.26 |  | no score was ever published |
| one region, 3-D matern k=24, 4,800 rows | 0.2634 | 0.2632 |  |  | 2.21 |  | hit the suite's time limit on 2026-12-14 |
| clusters, 16-D thin plate k=12, 4,800 rows | 0.3399 |  |  |  | 0.147 |  | no score was ever published |
| clusters, 16-D duchon k=12, 4,800 rows | 0.3374 | 0.3373 | 0.3414 | 0.3414 | 0.154 | 32.2 |  |
| clusters, 16-D matern k=12, 4,800 rows | 0.3382 | 0.3363 |  |  | 1.62 |  | mgcv uses 18 functions; no score was ever published |
| clusters, 4-D thin plate k=6, 4,800 rows | 0.3429 | 0.3373 | 0.3332 | 0.3263 | 0.299 | 6.25 | mgcv uses 16 functions |
| clusters, 4-D thin plate k=12, 4,800 rows | 0.3387 | 0.3373 | 0.3270 | 0.3263 | 0.181 | 27.4 | mgcv uses 16 functions |
| clusters, 4-D thin plate k=24, 4,800 rows | 0.3362 | 0.3358 | 0.3255 | 0.3252 | 2.12 | 2.79 |  |
| clusters, 4-D duchon k=6, 4,800 rows | 0.3434 | 0.3399 | 0.3275 | 0.3275 | 0.106 | 2.48 |  |
| clusters, 4-D duchon k=12, 4,800 rows | 0.3390 | 0.3375 | 0.3251 | 0.3251 | 0.134 | 19.5 |  |
| clusters, 4-D duchon k=24, 4,800 rows | 0.3368 | 0.3344 | 0.3234 | 0.3234 | 0.843 | 10.7 |  |
| clusters, 4-D matern k=6, 4,800 rows | 0.3389 | 0.3431 |  |  | 1.7 |  | no score was ever published |
| clusters, 4-D matern k=12, 4,800 rows |  | 0.3378 |  |  |  |  | gam failed 1 of 1; no score was ever published |
| clusters, 4-D matern k=24, 4,800 rows | 0.3351 | 0.3344 |  |  | 4.71 |  | no score was ever published |
| by population, 16-D thin plate k=6, 768 rows | 0.5106 |  |  |  | 0.0628 |  | mgcv cannot fit it |
| by population, 16-D thin plate k=12, 768 rows | 0.5104 |  |  |  | 0.237 |  | mgcv cannot fit it |
| by population, 16-D thin plate k=24, 768 rows | 0.4929 |  |  |  | 0.193 |  | mgcv cannot fit it |
| by population, 16-D duchon k=6, 768 rows | 0.5111 | 0.5111 | 0.4419 | 0.4419 | 0.029 | 0.404 |  |
| by population, 16-D duchon k=12, 768 rows | 0.5104 | 0.5044 | 0.4414 | 0.4411 | 0.0333 | 0.454 |  |
| by population, 16-D duchon k=24, 768 rows | 0.4896 | 0.4885 | 0.4390 | 0.4354 | 0.534 | 0.948 |  |
| by population, 16-D matern k=6, 768 rows | 0.5107 | 0.4935 |  |  | 3.56 |  | mgcv uses 18 functions; no score was ever published |
| by population, 16-D matern k=12, 768 rows |  | 0.4935 |  |  |  |  | gam failed 1 of 1; mgcv uses 18 functions; no score was ever published |
| by population, 16-D matern k=24, 768 rows | 0.4928 | 0.4850 |  |  | 3.18 |  | no score was ever published |
| by population, 16-D duchon k=50, 768 rows | 0.4949 | 0.4881 | 0.5176 | 0.5187 | 1.93 | 2.03 |  |
| by population, 16-D duchon k=50, marginal slope, one range per axis, 768 rows | 0.4925 |  |  |  | 1.4 |  | no score was ever published |
| by latitude, 6-D thin plate k=6, 768 rows | 0.1702 | 0.4595 | 0.2043 | 0.2056 | 0.188 | 0.114 | mgcv uses 85 functions |
| by latitude, 6-D thin plate k=12, 768 rows | 0.1709 | 0.4595 |  |  | 0.0914 |  | mgcv uses 85 functions; no score was ever published |
| by latitude, 6-D thin plate k=24, 768 rows | 0.1706 | 0.4595 | 0.2047 | 0.2056 | 0.201 | 0.289 | mgcv uses 85 functions |
| by latitude, 6-D duchon k=6, 768 rows | 0.1702 | 0.1702 | 0.2048 | 0.2048 | 0.0263 | 0.0896 |  |
| by latitude, 6-D duchon k=12, 768 rows | 0.1702 | 0.1702 | 0.2047 | 0.2048 | 0.0319 | 0.144 |  |
| by latitude, 6-D duchon k=24, 768 rows | 0.1702 | 0.1702 | 0.2048 | 0.2048 | 0.0483 | 0.236 |  |
| by latitude, 6-D matern k=6, 768 rows | 0.1702 | 0.1702 |  |  | 0.584 |  | mgcv uses 8 functions; no score was ever published |
| by latitude, 6-D matern k=12, 768 rows | 0.1702 | 0.1702 |  |  | 1.17 |  | no score was ever published |
| by latitude, 6-D matern k=24, 768 rows | 0.1702 | 0.1702 |  |  | 1.21 |  | no score was ever published |
| by longitude, 6-D thin plate k=6, 768 rows | 0.2431 | 0.5863 | 0.2835 | 0.2840 | 0.232 | 0.75 | mgcv uses 85 functions |
| by longitude, 6-D thin plate k=12, 768 rows | 0.2449 | 0.5863 | 0.2901 | 0.2840 | 0.133 | 1.12 | mgcv uses 85 functions |
| by longitude, 6-D thin plate k=24, 768 rows | 0.2444 | 0.5863 | 0.2897 | 0.2840 | 0.243 | 6.83 | mgcv uses 85 functions |
| by longitude, 6-D duchon k=6, 768 rows | 0.2433 | 0.2433 | 0.2873 | 0.2873 | 0.0283 | 0.393 |  |
| by longitude, 6-D duchon k=12, 768 rows | 0.2432 | 0.2433 | 0.2869 | 0.2869 | 0.105 | 0.985 |  |
| by longitude, 6-D duchon k=24, 768 rows | 0.2431 | 0.2429 | 0.2866 | 0.2866 | 0.23 | 0.807 |  |
| by longitude, 6-D matern k=6, 768 rows | 0.2439 | 0.2435 |  |  | 0.254 |  | mgcv uses 8 functions; no score was ever published |
| by longitude, 6-D matern k=12, 768 rows | 0.2446 | 0.2436 |  |  | 1.12 |  | no score was ever published |
| by longitude, 6-D matern k=24, 768 rows | 0.2430 | 0.2431 |  |  | 2.8 |  | no score was ever published |
| fractional, 1-D matern k=24, 409 rows |  |  |  |  | 0.247 |  | no score was ever published |
| random walk, 1-D matern k=24, 409 rows |  |  |  |  | 0.0704 |  | no score was ever published |
| sine, 1-D matern k=24, 409 rows |  |  |  |  | 0.215 |  | no score was ever published |
| cliff, 16-D matern k=16, 4,800 rows | 0.2504 | 0.2443 |  |  | 1.75 |  | mgcv uses 18 functions; no score was ever published |
| one region, 16-D thin plate k=12, flexible(probit), 4,800 rows | 0.2467 |  |  |  | 2.59 |  | gam refused it in the old suite: the outer search ended at a point it could not certify |
| one region, 16-D thin plate k=24, flexible(probit), 4,800 rows | 0.2485 |  |  |  | 3.64 |  | gam refused it in the old suite: the outer search ended at a point it could not certify |
| by latitude, 6-D thin plate k=24, flexible(probit), 768 rows | 0.1705 |  |  |  | 0.394 |  | gam refused it in the old suite: two ways to compute the criterion disagreed |
| one region, 16-D thin plate k=6, flexible(probit), 4,800 rows | 0.2481 |  |  |  | 2.79 |  | gam refused it in the old suite: the search for the smoothing parameters gave no certified result |
| by population, 16-D thin plate k=24, flexible(probit), 768 rows | 0.4922 |  |  |  | 1.08 |  | gam refused it in the old suite: the search for the smoothing parameters gave no certified result |
| by population, 16-D thin plate k=6, flexible(probit), 768 rows | 0.5106 |  |  |  | 0.853 |  | gam refused it in the old suite: the search for the smoothing parameters gave no certified result |
| by latitude, 6-D duchon k=12, flexible(probit), 768 rows | 0.1702 |  |  |  | 1.04 |  | gam refused it in the old suite: a direction of the link curve was not identified |
| by latitude, 6-D duchon k=24, flexible(probit), 768 rows | 0.1702 |  |  |  | 1.2 |  | gam refused it in the old suite: a direction of the link curve was not identified |
| by latitude, 6-D duchon k=6, flexible(probit), 768 rows | 0.1702 |  |  |  | 0.956 |  | gam refused it in the old suite: a direction of the link curve was not identified |
| by latitude, 6-D thin plate k=6, flexible(probit), 768 rows | 0.1702 |  |  |  | 1.01 |  | gam refused it in the old suite: the link and the smooth did not settle |
| by population, 16-D thin plate k=12, flexible(probit), 768 rows | 0.5104 |  |  |  | 0.377 |  | gam refused it in the old suite: the link and the smooth did not settle |
| one region, 3-D matern k=12, marginal slope, 4,800 rows | 0.2672 |  |  |  | 18.5 |  | gam refused it in the old suite: the outer search ended at a point it could not certify |
| by longitude, 6-D matern k=12, marginal slope, 768 rows | 0.2444 |  |  |  | 3.78 |  | gam refused it in the old suite: the outer search ended at a point it could not certify |
| by population, 16-D matern k=12, marginal slope, 768 rows |  |  |  |  |  |  | gam failed 1 of 1; gam refused it in the old suite: the outer search ended at a point it could not certify |
| by population, 16-D matern k=24, marginal slope, 768 rows |  |  |  |  |  |  | gam failed 1 of 1; gam refused it in the old suite: the outer search ended at a point it could not certify |
| five groups, 7-D default duchon k=9, marginal slope, pooled score law, 20,000 rows | 0.5644 |  |  |  | 3.01 |  | new; the old suite had no model of this kind |

## Hard models: Fits that did not finish

- `gam`, clusters, 4-D matern k=12, 4,800 rows, 4,800 rows, seed 0: exit 1: variant: EstimationError::RemlOptimizationFailed / category: convergence / help: There is no model, because the fit stopped before it reached an optimum. Try fewer terms or a smaller k, and look for a separated outcome, extreme values, or two columns that carry the same information. If that does not help, please report this message at https://github.com/SauersML/gam/issues.
- `gam`, by population, 16-D matern k=12, 768 rows, 768 rows, seed 0: exit 1: variant: EstimationError::RemlOptimizationFailed / category: convergence / help: There is no model, because the fit stopped before it reached an optimum. Try fewer terms or a smaller k, and look for a separated outcome, extreme values, or two columns that carry the same information. If that does not help, please report this message at https://github.com/SauersML/gam/issues.
- `gam`, by population, 16-D matern k=12, marginal slope, 768 rows, 768 rows, seed 0: exit 1: variant: EstimationError::RemlDidNotConverge / category: convergence / help: There is no model, because the fit stopped before it reached an optimum. Try fewer terms or a smaller k, and look for a separated outcome, extreme values, or two columns that carry the same information. If that does not help, please report this message at https://github.com/SauersML/gam/issues.
- `gam`, by population, 16-D matern k=24, marginal slope, 768 rows, 768 rows, seed 0: exit 1: variant: EstimationError::RemlDidNotConverge / category: convergence / help: There is no model, because the fit stopped before it reached an optimum. Try fewer terms or a smaller k, and look for a separated outcome, extreme values, or two columns that carry the same information. If that does not help, please report this message at https://github.com/SauersML/gam/issues.
