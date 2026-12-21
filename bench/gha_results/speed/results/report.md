- `gam`: gamfit, defaults (smoothing chosen by REML/LAML), version 0.1.280
- `mgcv_gam`: mgcv `gam(method = "REML")`, version 1.9.4
- `mgcv_bam`: mgcv `bam(method = "fREML", discrete = TRUE)`, its mode for large data, version 1.9.4
- `pygam_grid`: pyGAM `gridsearch()`, its way of choosing the smoothing, version 0.12.0
- `pygam_fixed`: pyGAM `fit()`, which does not choose the smoothing (every penalty is 0.6), version 0.12.0
- Measured on AMD EPYC 9V74 80-Core Processor, Linux, 4 threads, 2026-12-21.

## Where gam is slower

gam fits slower than the fastest other tool that chooses the smoothing in 21 of 33 cases.

| model | rows | gam, s | fastest other, s | tool | times slower |
|---|--:|--:|--:|---|--:|
| Poisson, 4 smooths | 100,000 | 17.1 | 0.581 | `mgcv_bam` | 29.4 |
| gamma, 4 smooths | 100,000 | 18.1 | 0.711 | `mgcv_bam` | 25.4 |
| negative binomial, 4 smooths | 100,000 | 50.7 | 2.49 | `mgcv_bam` | 20.4 |
| logistic, 4 smooths | 100,000 | 9.89 | 0.541 | `mgcv_bam` | 18.3 |
| tensor product | 100,000 | 1.66 | 0.113 | `mgcv_bam` | 14.7 |
| smooth per group | 100,000 | 3.15 | 0.221 | `mgcv_bam` | 14.3 |
| logistic, 4 smooths | 10,000 | 2.45 | 0.218 | `mgcv_bam` | 11.3 |
| 20 smooths | 100,000 | 27.7 | 2.65 | `mgcv_bam` | 10.4 |
| Poisson, 4 smooths | 10,000 | 2.18 | 0.221 | `mgcv_bam` | 9.9 |
| negative binomial, 4 smooths | 10,000 | 2.98 | 0.341 | `mgcv_bam` | 8.7 |
| gamma, 4 smooths | 10,000 | 1.52 | 0.248 | `mgcv_bam` | 6.1 |
| 4 smooths | 100,000 | 1.21 | 0.277 | `mgcv_bam` | 4.4 |
| tensor product | 10,000 | 0.194 | 0.047 | `mgcv_bam` | 4.1 |
| tensor product | 1,000 | 0.126 | 0.037 | `mgcv_bam` | 3.4 |
| smooth per group | 10,000 | 0.296 | 0.142 | `mgcv_bam` | 2.1 |
| one smooth | 100,000 | 0.277 | 0.142 | `mgcv_bam` | 1.9 |
| 20 smooths | 10,000 | 3.41 | 1.87 | `mgcv_bam` | 1.8 |
| Poisson, 4 smooths | 1,000 | 0.31 | 0.196 | `mgcv_bam` | 1.6 |
| gamma, 4 smooths | 1,000 | 0.275 | 0.198 | `mgcv_bam` | 1.4 |
| negative binomial, 4 smooths | 1,000 | 0.285 | 0.241 | `mgcv_bam` | 1.2 |
| logistic, 4 smooths | 1,000 | 0.198 | 0.188 | `mgcv_bam` | 1.1 |

## Fit time, seconds

| model | rows | `gam` | `mgcv_gam` | `mgcv_bam` | `pygam_grid` | `pygam_fixed` |
|---|--:|--:|--:|--:|--:|--:|
| one smooth | 1,000 | 0.0143 | 0.158 | 0.103 | 0.0723 | **0.00815** |
| one smooth | 10,000 | 0.0457 | 0.284 | 0.136 | 0.361 | **0.0382** |
| one smooth | 100,000 | 0.277 | 5.22 | **0.142** | 2.88 | 0.257 |
| 4 smooths | 1,000 | 0.054 | 2.48 | 0.179 | 0.279 | **0.0263** |
| 4 smooths | 10,000 | 0.156 | 3.95 | 0.201 | 1.37 | **0.138** |
| 4 smooths | 100,000 | 1.21 | 53.4 | **0.277** | 13.8 | 1.3 |
| 20 smooths | 1,000 | 0.386 | 32.5 | 2.88 | 3.71 | **0.307** |
| 20 smooths | 10,000 | 3.41 | 49.8 | 1.87 | 10.1 | **1.15** |
| 20 smooths | 100,000 | 27.7 | over 300 s | **2.65** | 82.9 | 9.66 |
| logistic, 4 smooths | 1,000 | 0.198 | 2.14 | 0.188 | 0.379 | **0.0468** |
| logistic, 4 smooths | 10,000 | 2.45 | 3.11 | **0.218** | 1.76 | 0.234 |
| logistic, 4 smooths | 100,000 | 9.89 | 58.2 | **0.541** | 17.9 | 2.78 |
| Poisson, 4 smooths | 1,000 | 0.31 | 2.03 | 0.196 | 0.394 | **0.0604** |
| Poisson, 4 smooths | 10,000 | 2.18 | 3.62 | **0.221** | 1.78 | 0.31 |
| Poisson, 4 smooths | 100,000 | 17.1 | 67.4 | **0.581** | 17.4 | 3.72 |
| gamma, 4 smooths | 1,000 | 0.275 | 4.37 | 0.198 | 0.52 | **0.0531** |
| gamma, 4 smooths | 10,000 | 1.52 | 6.69 | 0.248 | 1.89 | **0.205** |
| gamma, 4 smooths | 100,000 | 18.1 | 114 | **0.711** | 17.7 | 2.25 |
| negative binomial, 4 smooths | 1,000 | 0.285 | 3.58 | **0.241** |  |  |
| negative binomial, 4 smooths | 10,000 | 2.98 | 4.86 | **0.341** |  |  |
| negative binomial, 4 smooths | 100,000 | 50.7 | 78 | **2.49** |  |  |
| tensor product | 1,000 | 0.126 | 0.062 | **0.037** | 1.74 | 0.0378 |
| tensor product | 10,000 | 0.194 | 1.51 | **0.047** | 2.67 | 0.166 |
| tensor product | 100,000 | 1.66 | 15.5 | **0.113** | 17.3 | 1.6 |
| 2-D surface | 1,000 | **0.0749** | 0.176 | 0.095 |  |  |
| 2-D surface | 10,000 | **0.0778** | 1.89 | 0.4 |  |  |
| 2-D surface | 100,000 | **0.533** | 24.4 | 0.997 |  |  |
| random intercept | 1,000 | 0.386 | 10.6 | 1.68 | 2.26 | **0.153** |
| random intercept | 10,000 | 0.489 | 65.3 | 1.91 | 5.24 | **0.406** |
| random intercept | 100,000 | **1.56** | over 300 s | 2.45 | 36.7 | 3.52 |
| smooth per group | 1,000 | 0.0449 | 2.4 | 0.146 | 1.64 | **0.0348** |
| smooth per group | 10,000 | 0.296 | 3.57 | **0.142** | 2.58 | 0.156 |
| smooth per group | 100,000 | 3.15 | 66.1 | **0.221** | 17.8 | 1.62 |

## Prediction time for as many new rows, seconds

| model | rows | `gam` | `mgcv_gam` | `mgcv_bam` | `pygam_grid` | `pygam_fixed` |
|---|--:|--:|--:|--:|--:|--:|
| one smooth | 1,000 | **0.000746** | 0.007 | 0.009 | 0.00117 | 0.00118 |
| one smooth | 10,000 | **0.0021** | 0.083 | 0.01 | 0.0115 | 0.0111 |
| one smooth | 100,000 | 0.0269 | 0.796 | **0.022** | 0.0875 | 0.0841 |
| 4 smooths | 1,000 | **0.000997** | 0.019 | 0.022 | 0.00383 | 0.00375 |
| 4 smooths | 10,000 | **0.00701** | 0.313 | 0.028 | 0.028 | 0.0293 |
| 4 smooths | 100,000 | **0.0527** | 3.12 | 0.082 | 0.28 | 0.265 |
| 20 smooths | 1,000 | **0.00325** | 0.084 | 0.092 | 0.0171 | 0.0171 |
| 20 smooths | 10,000 | **0.0364** | 1.55 | 0.126 | 0.118 | 0.123 |
| 20 smooths | 100,000 | 0.79 | over 300 s | **0.488** | 1.21 | 1.21 |
| logistic, 4 smooths | 1,000 | **0.00206** | 0.02 | 0.022 | 0.00383 | 0.00379 |
| logistic, 4 smooths | 10,000 | **0.0198** | 0.312 | 0.028 | 0.0251 | 0.029 |
| logistic, 4 smooths | 100,000 | 0.206 | 3.18 | **0.078** | 0.254 | 0.264 |
| Poisson, 4 smooths | 1,000 | **0.00149** | 0.02 | 0.022 | 0.00388 | 0.00379 |
| Poisson, 4 smooths | 10,000 | **0.0116** | 0.311 | 0.028 | 0.0254 | 0.0295 |
| Poisson, 4 smooths | 100,000 | 0.124 | 3.13 | **0.078** | 0.269 | 0.263 |
| gamma, 4 smooths | 1,000 | **0.00132** | 0.02 | 0.022 | 0.00387 | 0.00378 |
| gamma, 4 smooths | 10,000 | **0.0117** | 0.311 | 0.028 | 0.0248 | 0.0251 |
| gamma, 4 smooths | 100,000 | 0.123 | 3.1 | **0.077** | 0.269 | 0.262 |
| negative binomial, 4 smooths | 1,000 | **0.0017** | 0.02 | 0.022 |  |  |
| negative binomial, 4 smooths | 10,000 | **0.0108** | 0.311 | 0.028 |  |  |
| negative binomial, 4 smooths | 100,000 | 0.126 | 3.1 | **0.077** |  |  |
| tensor product | 1,000 | **0.00223** | 0.004 | 0.006 | 0.0031 | 0.00266 |
| tensor product | 10,000 | **0.00769** | 0.014 | 0.009 | 0.0212 | 0.017 |
| tensor product | 100,000 | 0.051 | 0.11 | **0.035** | 0.186 | 0.186 |
| 2-D surface | 1,000 | **0.00142** | 0.014 | 0.017 |  |  |
| 2-D surface | 10,000 | **0.00676** | 0.209 | 0.219 |  |  |
| 2-D surface | 100,000 | **0.0724** | 2.07 | 0.57 |  |  |
| random intercept | 1,000 | **0.00155** | 0.01 | 0.011 | 0.00296 | 0.00307 |
| random intercept | 10,000 | **0.00894** | 0.1 | 0.014 | 0.0422 | 0.0204 |
| random intercept | 100,000 | 0.0737 | over 300 s | **0.04** | 0.218 | 0.219 |
| smooth per group | 1,000 | **0.00189** | 0.021 | 0.022 | 0.00284 | 0.00271 |
| smooth per group | 10,000 | **0.0131** | 0.317 | 0.025 | 0.0202 | 0.0173 |
| smooth per group | 100,000 | 0.102 | 3.17 | **0.053** | 0.188 | 0.185 |

## Peak memory of the process, MB

| model | rows | `gam` | `mgcv_gam` | `mgcv_bam` | `pygam_grid` | `pygam_fixed` |
|---|--:|--:|--:|--:|--:|--:|
| one smooth | 1,000 | **114** | 166 | 166 | 152 | 152 |
| one smooth | 10,000 | **121** | 216 | 168 | 166 | 166 |
| one smooth | 100,000 | 217 | 384 | **203** | 315 | 310 |
| 4 smooths | 1,000 | **121** | 189 | 168 | 158 | 157 |
| 4 smooths | 10,000 | **149** | 249 | 178 | 214 | 208 |
| 4 smooths | 100,000 | 497 | 743 | **210** | 709 | 709 |
| 20 smooths | 1,000 | **158** | 232 | 201 | 224 | 199 |
| 20 smooths | 10,000 | 432 | 478 | **199** | 494 | 435 |
| 20 smooths | 100,000 | 2039 | over 300 s | **274** | 2845 | 2809 |
| logistic, 4 smooths | 1,000 | **122** | 190 | 175 | 159 | 157 |
| logistic, 4 smooths | 10,000 | 266 | 249 | **190** | 220 | 214 |
| logistic, 4 smooths | 100,000 | 1269 | 701 | **242** | 726 | 722 |
| Poisson, 4 smooths | 1,000 | **130** | 190 | 176 | 159 | 157 |
| Poisson, 4 smooths | 10,000 | 266 | 249 | **191** | 220 | 217 |
| Poisson, 4 smooths | 100,000 | 1292 | 682 | **250** | 722 | 722 |
| gamma, 4 smooths | 1,000 | **121** | 194 | 182 | 159 | 157 |
| gamma, 4 smooths | 10,000 | **186** | 249 | 190 | 219 | 220 |
| gamma, 4 smooths | 100,000 | 1279 | 753 | **254** | 722 | 722 |
| negative binomial, 4 smooths | 1,000 | **123** | 191 | 190 |  |  |
| negative binomial, 4 smooths | 10,000 | 200 | 249 | **195** |  |  |
| negative binomial, 4 smooths | 100,000 | 1558 | 762 | **298** |  |  |
| tensor product | 1,000 | **121** | 171 | 159 | 162 | 160 |
| tensor product | 10,000 | **151** | 201 | 167 | 229 | 220 |
| tensor product | 100,000 | 759 | 520 | **196** | 817 | 809 |
| 2-D surface | 1,000 | **116** | 177 | 166 |  |  |
| 2-D surface | 10,000 | **129** | 231 | 239 |  |  |
| 2-D surface | 100,000 | **251** | 558 | 283 |  |  |
| random intercept | 1,000 | **154** | 213 | 197 | 180 | 170 |
| random intercept | 10,000 | **179** | 477 | 199 | 299 | 278 |
| random intercept | 100,000 | 496 | over 300 s | **207** | 1412 | 1388 |
| smooth per group | 1,000 | **120** | 190 | 166 | 162 | 160 |
| smooth per group | 10,000 | **147** | 222 | 175 | 227 | 220 |
| smooth per group | 100,000 | 517 | 694 | **206** | 817 | 809 |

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
- Measured on AMD EPYC 9V74 80-Core Processor, Linux, 4 threads, 2026-12-21.

## Hard models: Where gam is slower

gam fits slower than the fastest other tool that chooses the smoothing in 12 of 65 cases.

| model | rows | gam, s | fastest other, s | tool | times slower |
|---|--:|--:|--:|---|--:|
| clusters, 4-D matern k=12, 4,800 rows | 4,800 | no fit | 2.17 | `mgcv_gam` |  |
| by population, 16-D matern k=12, 768 rows | 768 | no fit | 0.784 | `mgcv_gam` |  |
| by longitude, 6-D matern k=24, 768 rows | 768 | 2.42 | 0.522 | `mgcv_gam` | 4.6 |
| by population, 16-D matern k=6, 768 rows | 768 | 3.26 | 0.785 | `mgcv_gam` | 4.1 |
| by population, 16-D matern k=24, 768 rows | 768 | 2.94 | 0.82 | `mgcv_gam` | 3.6 |
| one region, 16-D duchon k=4, 16 rows | 16 | 0.157 | 0.056 | `mgcv_gam` | 2.8 |
| by latitude, 6-D matern k=24, 768 rows | 768 | 1.19 | 0.559 | `mgcv_gam` | 2.1 |
| by longitude, 6-D matern k=12, 768 rows | 768 | 1.1 | 0.53 | `mgcv_gam` | 2.1 |
| by latitude, 6-D matern k=12, 768 rows | 768 | 0.801 | 0.552 | `mgcv_gam` | 1.5 |
| clusters, 4-D matern k=24, 4,800 rows | 4,800 | 4.01 | 2.88 | `mgcv_gam` | 1.4 |
| fractional, 1-D matern k=24, 409 rows | 409 | 0.261 | 0.199 | `mgcv_gam` | 1.3 |
| clusters, 4-D thin plate k=24, 4,800 rows | 4,800 | 2.26 | 1.83 | `mgcv_gam` | 1.2 |

## Hard models: Fit time, seconds

| model | rows | `gam` | `mgcv_gam` |
|---|--:|--:|--:|
| demand, 5 days | 48 | **0.0223** | 2.4 |
| demand, 31 days | 360 | **0.0232** | 1.5 |
| disease, 16-D thin plate k=24, 3,200 rows | 3,200 | **0.199** |  |
| disease, 16-D duchon k=24, 3,200 rows | 3,200 | **0.149** | 3.92 |
| disease, 16-D matern k=24, 3,200 rows | 3,200 | **3.52** | 3.74 |
| one region, 16-D thin plate k=6, 4,800 rows | 4,800 | **0.129** |  |
| one region, 16-D thin plate k=12, 4,800 rows | 4,800 | **0.166** |  |
| one region, 16-D thin plate k=24, 4,800 rows | 4,800 | **0.74** |  |
| one region, 16-D duchon k=6, 4,800 rows | 4,800 | **0.123** | 4.18 |
| one region, 16-D duchon k=12, 4,800 rows | 4,800 | **0.144** | 4.19 |
| one region, 16-D duchon k=6, 48 rows | 48 | **0.0161** | 0.037 |
| one region, 16-D duchon k=6, 96 rows | 96 | **0.0194** | 0.133 |
| one region, 16-D duchon k=6, 480 rows | 480 | **0.0433** | 0.475 |
| one region, 16-D duchon k=4, 9 rows | 9 | **0.0988** | 0.613 |
| one region, 16-D duchon k=4, 16 rows | 16 | 0.157 | **0.056** |
| one region, 16-D duchon k=4, 48 rows | 48 | **0.0137** | 0.033 |
| one region, 16-D duchon k=24, 4,800 rows | 4,800 | **0.731** | 4.97 |
| one region, 16-D matern k=6, 4,800 rows | 4,800 | **0.772** | 4.87 |
| one region, 16-D matern k=12, 4,800 rows | 4,800 | **1.51** | 4.87 |
| one region, 16-D matern k=24, 4,800 rows | 4,800 | **2.47** | 4.77 |
| one region, 3-D thin plate k=6, 4,800 rows | 4,800 | **0.162** | 0.485 |
| one region, 3-D thin plate k=12, 4,800 rows | 4,800 | **0.438** | 0.498 |
| one region, 3-D thin plate k=24, 4,800 rows | 4,800 | **1.03** | 2.53 |
| one region, 3-D duchon k=6, 4,800 rows | 4,800 | **0.101** | 2.1 |
| one region, 3-D duchon k=12, 4,800 rows | 4,800 | **0.361** | 2.2 |
| one region, 3-D duchon k=24, 4,800 rows | 4,800 | **0.972** | 2.63 |
| one region, 3-D matern k=6, 4,800 rows | 4,800 | **0.902** | 2.04 |
| one region, 3-D matern k=12, 4,800 rows | 4,800 | **1.45** | 2.13 |
| one region, 3-D matern k=24, 4,800 rows | 4,800 | **2.13** | 2.42 |
| clusters, 16-D thin plate k=12, 4,800 rows | 4,800 | **0.146** |  |
| clusters, 16-D duchon k=12, 4,800 rows | 4,800 | **0.153** | 4.24 |
| clusters, 16-D matern k=12, 4,800 rows | 4,800 | **1.49** | 4.82 |
| clusters, 4-D thin plate k=6, 4,800 rows | 4,800 | **0.181** | 0.55 |
| clusters, 4-D thin plate k=12, 4,800 rows | 4,800 | **0.193** | 0.576 |
| clusters, 4-D thin plate k=24, 4,800 rows | 4,800 | 2.26 | **1.83** |
| clusters, 4-D duchon k=6, 4,800 rows | 4,800 | **0.106** | 2.32 |
| clusters, 4-D duchon k=12, 4,800 rows | 4,800 | **0.131** | 2.35 |
| clusters, 4-D duchon k=24, 4,800 rows | 4,800 | **0.844** | 3.09 |
| clusters, 4-D matern k=6, 4,800 rows | 4,800 | **1.57** | 2.13 |
| clusters, 4-D matern k=12, 4,800 rows | 4,800 | failed | **2.17** |
| clusters, 4-D matern k=24, 4,800 rows | 4,800 | 4.01 | **2.88** |
| by population, 16-D thin plate k=6, 768 rows | 768 | **0.155** |  |
| by population, 16-D thin plate k=12, 768 rows | 768 | **0.0376** |  |
| by population, 16-D thin plate k=24, 768 rows | 768 | **0.19** |  |
| by population, 16-D duchon k=6, 768 rows | 768 | **0.0288** | 0.77 |
| by population, 16-D duchon k=12, 768 rows | 768 | **0.0335** | 0.801 |
| by population, 16-D duchon k=24, 768 rows | 768 | **0.565** | 0.831 |
| by population, 16-D matern k=6, 768 rows | 768 | 3.26 | **0.785** |
| by population, 16-D matern k=12, 768 rows | 768 | failed | **0.784** |
| by population, 16-D matern k=24, 768 rows | 768 | 2.94 | **0.82** |
| by population, 16-D duchon k=50, 768 rows | 768 | **1.97** | 2.42 |
| by population, 16-D duchon k=50, marginal slope, one range per axis, 768 rows | 768 | **1.4** |  |
| by latitude, 6-D thin plate k=6, 768 rows | 768 | **0.0407** | 0.711 |
| by latitude, 6-D thin plate k=12, 768 rows | 768 | **0.122** | 0.734 |
| by latitude, 6-D thin plate k=24, 768 rows | 768 | **0.202** | 0.72 |
| by latitude, 6-D duchon k=6, 768 rows | 768 | **0.0262** | 0.54 |
| by latitude, 6-D duchon k=12, 768 rows | 768 | **0.032** | 0.551 |
| by latitude, 6-D duchon k=24, 768 rows | 768 | **0.0486** | 0.559 |
| by latitude, 6-D matern k=6, 768 rows | 768 | **0.437** | 0.532 |
| by latitude, 6-D matern k=12, 768 rows | 768 | 0.801 | **0.552** |
| by latitude, 6-D matern k=24, 768 rows | 768 | 1.19 | **0.559** |
| by longitude, 6-D thin plate k=6, 768 rows | 768 | **0.0338** | 1.4 |
| by longitude, 6-D thin plate k=12, 768 rows | 768 | **0.147** | 1.42 |
| by longitude, 6-D thin plate k=24, 768 rows | 768 | **0.236** | 1.41 |
| by longitude, 6-D duchon k=6, 768 rows | 768 | **0.0283** | 0.536 |
| by longitude, 6-D duchon k=12, 768 rows | 768 | **0.103** | 0.509 |
| by longitude, 6-D duchon k=24, 768 rows | 768 | **0.216** | 0.51 |
| by longitude, 6-D matern k=6, 768 rows | 768 | **0.419** | 0.549 |
| by longitude, 6-D matern k=12, 768 rows | 768 | 1.1 | **0.53** |
| by longitude, 6-D matern k=24, 768 rows | 768 | 2.42 | **0.522** |
| fractional, 1-D matern k=24, 409 rows | 409 | 0.261 | **0.199** |
| random walk, 1-D matern k=24, 409 rows | 409 | **0.0713** | 0.167 |
| sine, 1-D matern k=24, 409 rows | 409 | **0.0747** | 0.188 |
| cliff, 16-D matern k=16, 4,800 rows | 4,800 | **1.43** | 5.04 |
| one region, 16-D thin plate k=12, flexible(probit), 4,800 rows | 4,800 | **2.52** |  |
| one region, 16-D thin plate k=24, flexible(probit), 4,800 rows | 4,800 | **3.56** |  |
| by latitude, 6-D thin plate k=24, flexible(probit), 768 rows | 768 | **0.404** |  |
| one region, 16-D thin plate k=6, flexible(probit), 4,800 rows | 4,800 | **2.95** |  |
| by population, 16-D thin plate k=24, flexible(probit), 768 rows | 768 | **0.909** |  |
| by population, 16-D thin plate k=6, flexible(probit), 768 rows | 768 | **0.758** |  |
| by latitude, 6-D duchon k=12, flexible(probit), 768 rows | 768 | **1.05** |  |
| by latitude, 6-D duchon k=24, flexible(probit), 768 rows | 768 | **1.19** |  |
| by latitude, 6-D duchon k=6, flexible(probit), 768 rows | 768 | **0.96** |  |
| by latitude, 6-D thin plate k=6, flexible(probit), 768 rows | 768 | **1.1** |  |
| by population, 16-D thin plate k=12, flexible(probit), 768 rows | 768 | **0.442** |  |
| one region, 3-D matern k=12, marginal slope, 4,800 rows | 4,800 | **18.3** |  |
| by longitude, 6-D matern k=12, marginal slope, 768 rows | 768 | **3.78** |  |
| by population, 16-D matern k=12, marginal slope, 768 rows | 768 | failed |  |
| by population, 16-D matern k=24, marginal slope, 768 rows | 768 | failed |  |
| five groups, 7-D default duchon k=9, marginal slope, pooled score law, 20,000 rows | 20,000 | **3.06** |  |

## Hard models: Prediction time for as many new rows, seconds

| model | rows | `gam` | `mgcv_gam` |
|---|--:|--:|--:|
| demand, 5 days | 48 | **0.000734** | 0.004 |
| demand, 31 days | 360 | **0.000775** | 0.006 |
| disease, 16-D thin plate k=24, 3,200 rows | 3,200 | **0.0104** |  |
| disease, 16-D duchon k=24, 3,200 rows | 3,200 | **0.0113** | 1.51 |
| disease, 16-D matern k=24, 3,200 rows | 3,200 | **0.00601** | 1.55 |
| one region, 16-D thin plate k=6, 4,800 rows | 4,800 | **0.00786** |  |
| one region, 16-D thin plate k=12, 4,800 rows | 4,800 | **0.0084** |  |
| one region, 16-D thin plate k=24, 4,800 rows | 4,800 | **0.0127** |  |
| one region, 16-D duchon k=6, 4,800 rows | 4,800 | **0.015** | 2.37 |
| one region, 16-D duchon k=12, 4,800 rows | 4,800 | **0.0154** | 2.31 |
| one region, 16-D duchon k=6, 48 rows | 48 | **0.00124** | 0.006 |
| one region, 16-D duchon k=6, 96 rows | 96 | **0.00128** | 0.007 |
| one region, 16-D duchon k=6, 480 rows | 480 | **0.00221** | 0.055 |
| one region, 16-D duchon k=4, 9 rows | 9 | **0.00111** | 0.006 |
| one region, 16-D duchon k=4, 16 rows | 16 | **0.00106** | 0.005 |
| one region, 16-D duchon k=4, 48 rows | 48 | **0.00112** | 0.006 |
| one region, 16-D duchon k=24, 4,800 rows | 4,800 | **0.0173** | 2.29 |
| one region, 16-D matern k=6, 4,800 rows | 4,800 | **0.00762** | 2.31 |
| one region, 16-D matern k=12, 4,800 rows | 4,800 | **0.00799** | 2.33 |
| one region, 16-D matern k=24, 4,800 rows | 4,800 | **0.0098** | 2.32 |
| one region, 3-D thin plate k=6, 4,800 rows | 4,800 | **0.00843** | 0.048 |
| one region, 3-D thin plate k=12, 4,800 rows | 4,800 | **0.00704** | 0.045 |
| one region, 3-D thin plate k=24, 4,800 rows | 4,800 | **0.0086** | 0.057 |
| one region, 3-D duchon k=6, 4,800 rows | 4,800 | **0.00828** | 0.763 |
| one region, 3-D duchon k=12, 4,800 rows | 4,800 | **0.00895** | 0.687 |
| one region, 3-D duchon k=24, 4,800 rows | 4,800 | **0.0089** | 0.687 |
| one region, 3-D matern k=6, 4,800 rows | 4,800 | **0.00632** | 0.736 |
| one region, 3-D matern k=12, 4,800 rows | 4,800 | **0.00681** | 0.729 |
| one region, 3-D matern k=24, 4,800 rows | 4,800 | **0.00745** | 0.756 |
| clusters, 16-D thin plate k=12, 4,800 rows | 4,800 | **0.0119** |  |
| clusters, 16-D duchon k=12, 4,800 rows | 4,800 | **0.0152** | 2.32 |
| clusters, 16-D matern k=12, 4,800 rows | 4,800 | **0.00784** | 2.31 |
| clusters, 4-D thin plate k=6, 4,800 rows | 4,800 | **0.00618** | 0.097 |
| clusters, 4-D thin plate k=12, 4,800 rows | 4,800 | **0.00712** | 0.096 |
| clusters, 4-D thin plate k=24, 4,800 rows | 4,800 | **0.00935** | 0.103 |
| clusters, 4-D duchon k=6, 4,800 rows | 4,800 | **0.00828** | 0.833 |
| clusters, 4-D duchon k=12, 4,800 rows | 4,800 | **0.00898** | 0.747 |
| clusters, 4-D duchon k=24, 4,800 rows | 4,800 | **0.0102** | 0.898 |
| clusters, 4-D matern k=6, 4,800 rows | 4,800 | **0.00674** | 0.88 |
| clusters, 4-D matern k=12, 4,800 rows | 4,800 | failed | **0.857** |
| clusters, 4-D matern k=24, 4,800 rows | 4,800 | **0.00742** | 0.916 |
| by population, 16-D thin plate k=6, 768 rows | 768 | **0.00238** |  |
| by population, 16-D thin plate k=12, 768 rows | 768 | **0.00246** |  |
| by population, 16-D thin plate k=24, 768 rows | 768 | **0.00346** |  |
| by population, 16-D duchon k=6, 768 rows | 768 | **0.00304** | 0.139 |
| by population, 16-D duchon k=12, 768 rows | 768 | **0.0039** | 0.145 |
| by population, 16-D duchon k=24, 768 rows | 768 | **0.00409** | 0.133 |
| by population, 16-D matern k=6, 768 rows | 768 | **0.00225** | 0.131 |
| by population, 16-D matern k=12, 768 rows | 768 | failed | **0.132** |
| by population, 16-D matern k=24, 768 rows | 768 | **0.00294** | 0.133 |
| by population, 16-D duchon k=50, 768 rows | 768 | **0.00463** | 0.131 |
| by population, 16-D duchon k=50, marginal slope, one range per axis, 768 rows | 768 | **0.133** |  |
| by latitude, 6-D thin plate k=6, 768 rows | 768 | **0.00179** | 0.016 |
| by latitude, 6-D thin plate k=12, 768 rows | 768 | **0.00188** | 0.015 |
| by latitude, 6-D thin plate k=24, 768 rows | 768 | **0.0026** | 0.015 |
| by latitude, 6-D duchon k=6, 768 rows | 768 | **0.00196** | 0.045 |
| by latitude, 6-D duchon k=12, 768 rows | 768 | **0.00246** | 0.047 |
| by latitude, 6-D duchon k=24, 768 rows | 768 | **0.00246** | 0.084 |
| by latitude, 6-D matern k=6, 768 rows | 768 | **0.00144** | 0.067 |
| by latitude, 6-D matern k=12, 768 rows | 768 | **0.00161** | 0.047 |
| by latitude, 6-D matern k=24, 768 rows | 768 | **0.00177** | 0.048 |
| by longitude, 6-D thin plate k=6, 768 rows | 768 | **0.00176** | 0.016 |
| by longitude, 6-D thin plate k=12, 768 rows | 768 | **0.00226** | 0.016 |
| by longitude, 6-D thin plate k=24, 768 rows | 768 | **0.00279** | 0.015 |
| by longitude, 6-D duchon k=6, 768 rows | 768 | **0.00206** | 0.047 |
| by longitude, 6-D duchon k=12, 768 rows | 768 | **0.00215** | 0.047 |
| by longitude, 6-D duchon k=24, 768 rows | 768 | **0.00277** | 0.05 |
| by longitude, 6-D matern k=6, 768 rows | 768 | **0.00181** | 0.074 |
| by longitude, 6-D matern k=12, 768 rows | 768 | **0.00198** | 0.069 |
| by longitude, 6-D matern k=24, 768 rows | 768 | **0.00216** | 0.053 |
| fractional, 1-D matern k=24, 409 rows | 409 | **0.000631** | 0.011 |
| random walk, 1-D matern k=24, 409 rows | 409 | **0.000692** | 0.011 |
| sine, 1-D matern k=24, 409 rows | 409 | **0.000673** | 0.01 |
| cliff, 16-D matern k=16, 4,800 rows | 4,800 | **0.00736** | 2.32 |
| one region, 16-D thin plate k=12, flexible(probit), 4,800 rows | 4,800 | **0.572** |  |
| one region, 16-D thin plate k=24, flexible(probit), 4,800 rows | 4,800 | **0.565** |  |
| by latitude, 6-D thin plate k=24, flexible(probit), 768 rows | 768 | **0.0441** |  |
| one region, 16-D thin plate k=6, flexible(probit), 4,800 rows | 4,800 | **0.323** |  |
| by population, 16-D thin plate k=24, flexible(probit), 768 rows | 768 | **0.00477** |  |
| by population, 16-D thin plate k=6, flexible(probit), 768 rows | 768 | **0.0449** |  |
| by latitude, 6-D duchon k=12, flexible(probit), 768 rows | 768 | **0.106** |  |
| by latitude, 6-D duchon k=24, flexible(probit), 768 rows | 768 | **0.104** |  |
| by latitude, 6-D duchon k=6, flexible(probit), 768 rows | 768 | **0.0786** |  |
| by latitude, 6-D thin plate k=6, flexible(probit), 768 rows | 768 | **0.195** |  |
| by population, 16-D thin plate k=12, flexible(probit), 768 rows | 768 | **0.0446** |  |
| one region, 3-D matern k=12, marginal slope, 4,800 rows | 4,800 | **1.47** |  |
| by longitude, 6-D matern k=12, marginal slope, 768 rows | 768 | **1.03** |  |
| by population, 16-D matern k=12, marginal slope, 768 rows | 768 | failed |  |
| by population, 16-D matern k=24, marginal slope, 768 rows | 768 | failed |  |
| five groups, 7-D default duchon k=9, marginal slope, pooled score law, 20,000 rows | 20,000 | **0.696** |  |

## Hard models: Peak memory of the process, MB

| model | rows | `gam` | `mgcv_gam` |
|---|--:|--:|--:|
| demand, 5 days | 48 | **114** | 163 |
| demand, 31 days | 360 | **115** | 171 |
| disease, 16-D thin plate k=24, 3,200 rows | 3,200 | **125** |  |
| disease, 16-D duchon k=24, 3,200 rows | 3,200 | **125** | 1640 |
| disease, 16-D matern k=24, 3,200 rows | 3,200 | **129** | 1500 |
| one region, 16-D thin plate k=6, 4,800 rows | 4,800 | **122** |  |
| one region, 16-D thin plate k=12, 4,800 rows | 4,800 | **121** |  |
| one region, 16-D thin plate k=24, 4,800 rows | 4,800 | **133** |  |
| one region, 16-D duchon k=6, 4,800 rows | 4,800 | **124** | 1574 |
| one region, 16-D duchon k=12, 4,800 rows | 4,800 | **124** | 1574 |
| one region, 16-D duchon k=6, 48 rows | 48 | **113** | 154 |
| one region, 16-D duchon k=6, 96 rows | 96 | **113** | 159 |
| one region, 16-D duchon k=6, 480 rows | 480 | **114** | 225 |
| one region, 16-D duchon k=4, 9 rows | 9 | **113** | 220 |
| one region, 16-D duchon k=4, 16 rows | 16 | **113** | 153 |
| one region, 16-D duchon k=4, 48 rows | 48 | **113** | 154 |
| one region, 16-D duchon k=24, 4,800 rows | 4,800 | **135** | 1574 |
| one region, 16-D matern k=6, 4,800 rows | 4,800 | **124** | 1635 |
| one region, 16-D matern k=12, 4,800 rows | 4,800 | **125** | 1635 |
| one region, 16-D matern k=24, 4,800 rows | 4,800 | **140** | 1635 |
| one region, 3-D thin plate k=6, 4,800 rows | 4,800 | **117** | 216 |
| one region, 3-D thin plate k=12, 4,800 rows | 4,800 | **122** | 216 |
| one region, 3-D thin plate k=24, 4,800 rows | 4,800 | **131** | 220 |
| one region, 3-D duchon k=6, 4,800 rows | 4,800 | **118** | 551 |
| one region, 3-D duchon k=12, 4,800 rows | 4,800 | **120** | 582 |
| one region, 3-D duchon k=24, 4,800 rows | 4,800 | **133** | 568 |
| one region, 3-D matern k=6, 4,800 rows | 4,800 | **119** | 581 |
| one region, 3-D matern k=12, 4,800 rows | 4,800 | **123** | 582 |
| one region, 3-D matern k=24, 4,800 rows | 4,800 | **137** | 582 |
| clusters, 16-D thin plate k=12, 4,800 rows | 4,800 | **121** |  |
| clusters, 16-D duchon k=12, 4,800 rows | 4,800 | **124** | 1574 |
| clusters, 16-D matern k=12, 4,800 rows | 4,800 | **125** | 1635 |
| clusters, 4-D thin plate k=6, 4,800 rows | 4,800 | **116** | 219 |
| clusters, 4-D thin plate k=12, 4,800 rows | 4,800 | **118** | 219 |
| clusters, 4-D thin plate k=24, 4,800 rows | 4,800 | **132** | 221 |
| clusters, 4-D duchon k=6, 4,800 rows | 4,800 | **117** | 629 |
| clusters, 4-D duchon k=12, 4,800 rows | 4,800 | **119** | 629 |
| clusters, 4-D duchon k=24, 4,800 rows | 4,800 | **132** | 661 |
| clusters, 4-D matern k=6, 4,800 rows | 4,800 | **120** | 629 |
| clusters, 4-D matern k=12, 4,800 rows | 4,800 | failed | **629** |
| clusters, 4-D matern k=24, 4,800 rows | 4,800 | **137** | 644 |
| by population, 16-D thin plate k=6, 768 rows | 768 | **115** |  |
| by population, 16-D thin plate k=12, 768 rows | 768 | **115** |  |
| by population, 16-D thin plate k=24, 768 rows | 768 | **121** |  |
| by population, 16-D duchon k=6, 768 rows | 768 | **114** | 342 |
| by population, 16-D duchon k=12, 768 rows | 768 | **117** | 342 |
| by population, 16-D duchon k=24, 768 rows | 768 | **121** | 358 |
| by population, 16-D matern k=6, 768 rows | 768 | **116** | 350 |
| by population, 16-D matern k=12, 768 rows | 768 | failed | **351** |
| by population, 16-D matern k=24, 768 rows | 768 | **122** | 353 |
| by population, 16-D duchon k=50, 768 rows | 768 | **124** | 392 |
| by population, 16-D duchon k=50, marginal slope, one range per axis, 768 rows | 768 | **139** |  |
| by latitude, 6-D thin plate k=6, 768 rows | 768 | **114** | 191 |
| by latitude, 6-D thin plate k=12, 768 rows | 768 | **115** | 192 |
| by latitude, 6-D thin plate k=24, 768 rows | 768 | **120** | 191 |
| by latitude, 6-D duchon k=6, 768 rows | 768 | **114** | 244 |
| by latitude, 6-D duchon k=12, 768 rows | 768 | **116** | 254 |
| by latitude, 6-D duchon k=24, 768 rows | 768 | **121** | 262 |
| by latitude, 6-D matern k=6, 768 rows | 768 | **115** | 270 |
| by latitude, 6-D matern k=12, 768 rows | 768 | **116** | 270 |
| by latitude, 6-D matern k=24, 768 rows | 768 | **121** | 270 |
| by longitude, 6-D thin plate k=6, 768 rows | 768 | **114** | 192 |
| by longitude, 6-D thin plate k=12, 768 rows | 768 | **115** | 192 |
| by longitude, 6-D thin plate k=24, 768 rows | 768 | **120** | 192 |
| by longitude, 6-D duchon k=6, 768 rows | 768 | **114** | 246 |
| by longitude, 6-D duchon k=12, 768 rows | 768 | **115** | 242 |
| by longitude, 6-D duchon k=24, 768 rows | 768 | **120** | 243 |
| by longitude, 6-D matern k=6, 768 rows | 768 | **115** | 270 |
| by longitude, 6-D matern k=12, 768 rows | 768 | **116** | 270 |
| by longitude, 6-D matern k=24, 768 rows | 768 | **122** | 270 |
| fractional, 1-D matern k=24, 409 rows | 409 | **115** | 190 |
| random walk, 1-D matern k=24, 409 rows | 409 | **115** | 189 |
| sine, 1-D matern k=24, 409 rows | 409 | **115** | 190 |
| cliff, 16-D matern k=16, 4,800 rows | 4,800 | **130** | 1635 |
| one region, 16-D thin plate k=12, flexible(probit), 4,800 rows | 4,800 | **135** |  |
| one region, 16-D thin plate k=24, flexible(probit), 4,800 rows | 4,800 | **151** |  |
| by latitude, 6-D thin plate k=24, flexible(probit), 768 rows | 768 | **123** |  |
| one region, 16-D thin plate k=6, flexible(probit), 4,800 rows | 4,800 | **135** |  |
| by population, 16-D thin plate k=24, flexible(probit), 768 rows | 768 | **122** |  |
| by population, 16-D thin plate k=6, flexible(probit), 768 rows | 768 | **124** |  |
| by latitude, 6-D duchon k=12, flexible(probit), 768 rows | 768 | **124** |  |
| by latitude, 6-D duchon k=24, flexible(probit), 768 rows | 768 | **125** |  |
| by latitude, 6-D duchon k=6, flexible(probit), 768 rows | 768 | **122** |  |
| by latitude, 6-D thin plate k=6, flexible(probit), 768 rows | 768 | **124** |  |
| by population, 16-D thin plate k=12, flexible(probit), 768 rows | 768 | **123** |  |
| one region, 3-D matern k=12, marginal slope, 4,800 rows | 4,800 | **192** |  |
| by longitude, 6-D matern k=12, marginal slope, 768 rows | 768 | **126** |  |
| by population, 16-D matern k=12, marginal slope, 768 rows | 768 | failed |  |
| by population, 16-D matern k=24, marginal slope, 768 rows | 768 | failed |  |
| five groups, 7-D default duchon k=9, marginal slope, pooled score law, 20,000 rows | 20,000 | **257** |  |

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
| demand, 5 days |  |  |  |  | 0.0223 |  | no score was ever published |
| demand, 31 days |  |  |  |  | 0.0232 |  | no score was ever published |
| disease, 16-D thin plate k=24, 3,200 rows | 0.6636 |  |  |  | 0.199 |  | hit the suite's time limit on 2026-12-14 |
| disease, 16-D duchon k=24, 3,200 rows | 0.6480 | 0.6487 | 0.6610 | 0.6477 | 0.149 | 2.01 |  |
| disease, 16-D matern k=24, 3,200 rows | 0.6489 | 0.6462 |  |  | 3.52 |  | no score was ever published |
| one region, 16-D thin plate k=6, 4,800 rows | 0.2530 |  |  |  | 0.129 |  | mgcv cannot fit it |
| one region, 16-D thin plate k=12, 4,800 rows | 0.2475 |  |  |  | 0.166 |  | mgcv cannot fit it |
| one region, 16-D thin plate k=24, 4,800 rows | 0.2499 |  |  |  | 0.74 |  | mgcv cannot fit it |
| one region, 16-D duchon k=6, 4,800 rows | 0.2476 | 0.2478 | 0.2491 | 0.2498 | 0.123 | 2.3 |  |
| one region, 16-D duchon k=12, 4,800 rows | 0.2484 | 0.2477 | 0.2486 | 0.2489 | 0.144 | 2.99 |  |
| one region, 16-D duchon k=6, 48 rows | 0.2393 | 0.2313 |  |  | 0.0161 |  | gam refused it on 2026-12-14: identified rank not certified constant |
| one region, 16-D duchon k=6, 96 rows | 0.2755 | 0.2692 |  |  | 0.0194 |  | no score was ever published |
| one region, 16-D duchon k=6, 480 rows | 0.2431 | 0.2411 | 0.2463 | 0.2464 | 0.0433 | 0.454 |  |
| one region, 16-D duchon k=4, 9 rows | 2.9447 | 4.1358 | 0.5057 | 0.6712 | 0.0988 | 0.389 | gam refused it on 2026-12-14: identified rank not certified constant |
| one region, 16-D duchon k=4, 16 rows | 1.5675 | 0.3983 | 0.4800 | 0.4993 | 0.157 | 0.358 |  |
| one region, 16-D duchon k=4, 48 rows | 0.2359 | 0.2269 |  |  | 0.0137 |  | gam refused it on 2026-12-14: identified rank not certified constant |
| one region, 16-D duchon k=24, 4,800 rows | 0.2473 | 0.2474 | 0.2474 | 0.2484 | 0.731 | 28.3 |  |
| one region, 16-D matern k=6, 4,800 rows | 0.2520 | 0.2469 |  |  | 0.772 |  | mgcv uses 18 functions; no score was ever published |
| one region, 16-D matern k=12, 4,800 rows | 0.2477 | 0.2469 |  |  | 1.51 |  | mgcv uses 18 functions; no score was ever published |
| one region, 16-D matern k=24, 4,800 rows | 0.2461 | 0.2474 |  |  | 2.47 |  | no score was ever published |
| one region, 3-D thin plate k=6, 4,800 rows | 0.2734 | 0.2728 | 0.2668 | 0.2693 | 0.162 | 3.35 | mgcv uses 11 functions |
| one region, 3-D thin plate k=12, 4,800 rows | 0.2650 | 0.2670 | 0.2595 | 0.2674 | 0.438 | 1.82 |  |
| one region, 3-D thin plate k=24, 4,800 rows | 0.2640 | 0.2632 | 0.2578 | 0.2578 | 1.03 | 4.95 |  |
| one region, 3-D duchon k=6, 4,800 rows | 0.2701 | 0.2684 | 0.2628 | 0.2628 | 0.101 | 2.13 |  |
| one region, 3-D duchon k=12, 4,800 rows | 0.2644 | 0.2645 | 0.2578 | 0.2578 | 0.361 | 12.7 |  |
| one region, 3-D duchon k=24, 4,800 rows | 0.2630 | 0.2636 | 0.2578 | 0.2578 | 0.972 | 24.7 |  |
| one region, 3-D matern k=6, 4,800 rows | 0.2695 | 0.2661 |  |  | 0.902 |  | no score was ever published |
| one region, 3-D matern k=12, 4,800 rows | 0.2641 | 0.2642 |  |  | 1.45 |  | no score was ever published |
| one region, 3-D matern k=24, 4,800 rows | 0.2634 | 0.2632 |  |  | 2.13 |  | hit the suite's time limit on 2026-12-14 |
| clusters, 16-D thin plate k=12, 4,800 rows | 0.3399 |  |  |  | 0.146 |  | no score was ever published |
| clusters, 16-D duchon k=12, 4,800 rows | 0.3374 | 0.3373 | 0.3414 | 0.3414 | 0.153 | 32.2 |  |
| clusters, 16-D matern k=12, 4,800 rows | 0.3382 | 0.3363 |  |  | 1.49 |  | mgcv uses 18 functions; no score was ever published |
| clusters, 4-D thin plate k=6, 4,800 rows | 0.3429 | 0.3373 | 0.3332 | 0.3263 | 0.181 | 6.25 | mgcv uses 16 functions |
| clusters, 4-D thin plate k=12, 4,800 rows | 0.3387 | 0.3373 | 0.3270 | 0.3263 | 0.193 | 27.4 | mgcv uses 16 functions |
| clusters, 4-D thin plate k=24, 4,800 rows | 0.3362 | 0.3358 | 0.3255 | 0.3252 | 2.26 | 2.79 |  |
| clusters, 4-D duchon k=6, 4,800 rows | 0.3434 | 0.3399 | 0.3275 | 0.3275 | 0.106 | 2.48 |  |
| clusters, 4-D duchon k=12, 4,800 rows | 0.3390 | 0.3375 | 0.3251 | 0.3251 | 0.131 | 19.5 |  |
| clusters, 4-D duchon k=24, 4,800 rows | 0.3368 | 0.3344 | 0.3234 | 0.3234 | 0.844 | 10.7 |  |
| clusters, 4-D matern k=6, 4,800 rows | 0.3389 | 0.3431 |  |  | 1.57 |  | no score was ever published |
| clusters, 4-D matern k=12, 4,800 rows |  | 0.3378 |  |  |  |  | gam failed 1 of 1; no score was ever published |
| clusters, 4-D matern k=24, 4,800 rows | 0.3351 | 0.3344 |  |  | 4.01 |  | no score was ever published |
| by population, 16-D thin plate k=6, 768 rows | 0.5106 |  |  |  | 0.155 |  | mgcv cannot fit it |
| by population, 16-D thin plate k=12, 768 rows | 0.5104 |  |  |  | 0.0376 |  | mgcv cannot fit it |
| by population, 16-D thin plate k=24, 768 rows | 0.4929 |  |  |  | 0.19 |  | mgcv cannot fit it |
| by population, 16-D duchon k=6, 768 rows | 0.5111 | 0.5111 | 0.4419 | 0.4419 | 0.0288 | 0.404 |  |
| by population, 16-D duchon k=12, 768 rows | 0.5104 | 0.5044 | 0.4414 | 0.4411 | 0.0335 | 0.454 |  |
| by population, 16-D duchon k=24, 768 rows | 0.4896 | 0.4885 | 0.4390 | 0.4354 | 0.565 | 0.948 |  |
| by population, 16-D matern k=6, 768 rows | 0.5107 | 0.4935 |  |  | 3.26 |  | mgcv uses 18 functions; no score was ever published |
| by population, 16-D matern k=12, 768 rows |  | 0.4935 |  |  |  |  | gam failed 1 of 1; mgcv uses 18 functions; no score was ever published |
| by population, 16-D matern k=24, 768 rows | 0.4928 | 0.4850 |  |  | 2.94 |  | no score was ever published |
| by population, 16-D duchon k=50, 768 rows | 0.4949 | 0.4881 | 0.5176 | 0.5187 | 1.97 | 2.03 |  |
| by population, 16-D duchon k=50, marginal slope, one range per axis, 768 rows | 0.4925 |  |  |  | 1.4 |  | no score was ever published |
| by latitude, 6-D thin plate k=6, 768 rows | 0.1702 | 0.4595 | 0.2043 | 0.2056 | 0.0407 | 0.114 | mgcv uses 85 functions |
| by latitude, 6-D thin plate k=12, 768 rows | 0.1709 | 0.4595 |  |  | 0.122 |  | mgcv uses 85 functions; no score was ever published |
| by latitude, 6-D thin plate k=24, 768 rows | 0.1706 | 0.4595 | 0.2047 | 0.2056 | 0.202 | 0.289 | mgcv uses 85 functions |
| by latitude, 6-D duchon k=6, 768 rows | 0.1702 | 0.1702 | 0.2048 | 0.2048 | 0.0262 | 0.0896 |  |
| by latitude, 6-D duchon k=12, 768 rows | 0.1702 | 0.1702 | 0.2047 | 0.2048 | 0.032 | 0.144 |  |
| by latitude, 6-D duchon k=24, 768 rows | 0.1702 | 0.1702 | 0.2048 | 0.2048 | 0.0486 | 0.236 |  |
| by latitude, 6-D matern k=6, 768 rows | 0.1702 | 0.1702 |  |  | 0.437 |  | mgcv uses 8 functions; no score was ever published |
| by latitude, 6-D matern k=12, 768 rows | 0.1702 | 0.1702 |  |  | 0.801 |  | no score was ever published |
| by latitude, 6-D matern k=24, 768 rows | 0.1702 | 0.1702 |  |  | 1.19 |  | no score was ever published |
| by longitude, 6-D thin plate k=6, 768 rows | 0.2431 | 0.5863 | 0.2835 | 0.2840 | 0.0338 | 0.75 | mgcv uses 85 functions |
| by longitude, 6-D thin plate k=12, 768 rows | 0.2449 | 0.5863 | 0.2901 | 0.2840 | 0.147 | 1.12 | mgcv uses 85 functions |
| by longitude, 6-D thin plate k=24, 768 rows | 0.2444 | 0.5863 | 0.2897 | 0.2840 | 0.236 | 6.83 | mgcv uses 85 functions |
| by longitude, 6-D duchon k=6, 768 rows | 0.2433 | 0.2433 | 0.2873 | 0.2873 | 0.0283 | 0.393 |  |
| by longitude, 6-D duchon k=12, 768 rows | 0.2432 | 0.2433 | 0.2869 | 0.2869 | 0.103 | 0.985 |  |
| by longitude, 6-D duchon k=24, 768 rows | 0.2431 | 0.2429 | 0.2866 | 0.2866 | 0.216 | 0.807 |  |
| by longitude, 6-D matern k=6, 768 rows | 0.2439 | 0.2435 |  |  | 0.419 |  | mgcv uses 8 functions; no score was ever published |
| by longitude, 6-D matern k=12, 768 rows | 0.2446 | 0.2436 |  |  | 1.1 |  | no score was ever published |
| by longitude, 6-D matern k=24, 768 rows | 0.2430 | 0.2431 |  |  | 2.42 |  | no score was ever published |
| fractional, 1-D matern k=24, 409 rows |  |  |  |  | 0.261 |  | no score was ever published |
| random walk, 1-D matern k=24, 409 rows |  |  |  |  | 0.0713 |  | no score was ever published |
| sine, 1-D matern k=24, 409 rows |  |  |  |  | 0.0747 |  | no score was ever published |
| cliff, 16-D matern k=16, 4,800 rows | 0.2504 | 0.2443 |  |  | 1.43 |  | mgcv uses 18 functions; no score was ever published |
| one region, 16-D thin plate k=12, flexible(probit), 4,800 rows | 0.2467 |  |  |  | 2.52 |  | gam refused it in the old suite: the outer search ended at a point it could not certify |
| one region, 16-D thin plate k=24, flexible(probit), 4,800 rows | 0.2485 |  |  |  | 3.56 |  | gam refused it in the old suite: the outer search ended at a point it could not certify |
| by latitude, 6-D thin plate k=24, flexible(probit), 768 rows | 0.1705 |  |  |  | 0.404 |  | gam refused it in the old suite: two ways to compute the criterion disagreed |
| one region, 16-D thin plate k=6, flexible(probit), 4,800 rows | 0.2481 |  |  |  | 2.95 |  | gam refused it in the old suite: the search for the smoothing parameters gave no certified result |
| by population, 16-D thin plate k=24, flexible(probit), 768 rows | 0.4922 |  |  |  | 0.909 |  | gam refused it in the old suite: the search for the smoothing parameters gave no certified result |
| by population, 16-D thin plate k=6, flexible(probit), 768 rows | 0.5106 |  |  |  | 0.758 |  | gam refused it in the old suite: the search for the smoothing parameters gave no certified result |
| by latitude, 6-D duchon k=12, flexible(probit), 768 rows | 0.1702 |  |  |  | 1.05 |  | gam refused it in the old suite: a direction of the link curve was not identified |
| by latitude, 6-D duchon k=24, flexible(probit), 768 rows | 0.1702 |  |  |  | 1.19 |  | gam refused it in the old suite: a direction of the link curve was not identified |
| by latitude, 6-D duchon k=6, flexible(probit), 768 rows | 0.1702 |  |  |  | 0.96 |  | gam refused it in the old suite: a direction of the link curve was not identified |
| by latitude, 6-D thin plate k=6, flexible(probit), 768 rows | 0.1702 |  |  |  | 1.1 |  | gam refused it in the old suite: the link and the smooth did not settle |
| by population, 16-D thin plate k=12, flexible(probit), 768 rows | 0.5104 |  |  |  | 0.442 |  | gam refused it in the old suite: the link and the smooth did not settle |
| one region, 3-D matern k=12, marginal slope, 4,800 rows | 0.2672 |  |  |  | 18.3 |  | gam refused it in the old suite: the outer search ended at a point it could not certify |
| by longitude, 6-D matern k=12, marginal slope, 768 rows | 0.2444 |  |  |  | 3.78 |  | gam refused it in the old suite: the outer search ended at a point it could not certify |
| by population, 16-D matern k=12, marginal slope, 768 rows |  |  |  |  |  |  | gam failed 1 of 1; gam refused it in the old suite: the outer search ended at a point it could not certify |
| by population, 16-D matern k=24, marginal slope, 768 rows |  |  |  |  |  |  | gam failed 1 of 1; gam refused it in the old suite: the outer search ended at a point it could not certify |
| five groups, 7-D default duchon k=9, marginal slope, pooled score law, 20,000 rows | 0.5644 |  |  |  | 3.06 |  | new; the old suite had no model of this kind |

## Hard models: Fits that did not finish

- `gam`, clusters, 4-D matern k=12, 4,800 rows, 4,800 rows, seed 0: exit 1: variant: EstimationError::RemlOptimizationFailed / category: convergence / help: There is no model, because the fit stopped before it reached an optimum. Try fewer terms or a smaller k, and look for a separated outcome, extreme values, or two columns that carry the same information. If that does not help, please report this message at https://github.com/SauersML/gam/issues.
- `gam`, by population, 16-D matern k=12, 768 rows, 768 rows, seed 0: exit 1: variant: EstimationError::RemlOptimizationFailed / category: convergence / help: There is no model, because the fit stopped before it reached an optimum. Try fewer terms or a smaller k, and look for a separated outcome, extreme values, or two columns that carry the same information. If that does not help, please report this message at https://github.com/SauersML/gam/issues.
- `gam`, by population, 16-D matern k=12, marginal slope, 768 rows, 768 rows, seed 0: exit 1: variant: EstimationError::RemlDidNotConverge / category: convergence / help: There is no model, because the fit stopped before it reached an optimum. Try fewer terms or a smaller k, and look for a separated outcome, extreme values, or two columns that carry the same information. If that does not help, please report this message at https://github.com/SauersML/gam/issues.
- `gam`, by population, 16-D matern k=24, marginal slope, 768 rows, 768 rows, seed 0: exit 1: variant: EstimationError::RemlDidNotConverge / category: convergence / help: There is no model, because the fit stopped before it reached an optimum. Try fewer terms or a smaller k, and look for a separated outcome, extreme values, or two columns that carry the same information. If that does not help, please report this message at https://github.com/SauersML/gam/issues.
