## Quality suite: 25 cases fail

Started to fail since the engine of 0cae00b54088ff6080e884442f57f5cdfed6d21c: test_one_distant_point_leaves_the_rest_resolved[at_1e6].

Stopped failing since the engine of 0cae00b54088ff6080e884442f57f5cdfed6d21c: test_error_matches_reported_uncertainty[te(x,z)], test_recovers_linear_predictor[beta-tensor].

Got worse, also among the failing: test_one_distant_point_leaves_the_rest_resolved[at_1e6] standardized_error (+1.64), test_draws_follow_a_known_posterior largest_variance_error (+0.34), test_smooth_intervals[poisson_95] mean_lean_beyond_mgcv (+0.31), test_one_distant_point_leaves_the_rest_resolved[at_1e6] error_share_of_signal (+0.25).

175 cases, 25 failed, 920 s. Engine built from 29fc751702132f141a4b1e09328334b978ad8b90.
gam is ahead in 87 of 144 comparisons (sign test p = 0.015).

| case | tool | metric | gam | tool's | log ratio | se | splits won |
|---|---|---|---|---|---|---|---|
| test_recovers_function[duchon_1d_eight_waves_k20] **fails** | mgcv | rmse_to_truth | 0.1922 | 0.08306 | +0.890 | 0.116 | 0/8 |
| test_recovers_function[duchon_1d_eight_waves_k50] **fails** | mgcv | rmse_to_truth | 0.07291 | 0.03479 | +0.678 | 0.146 | 0/8 |
| test_recovers_function[duchon_1d_k30] **fails** | mgcv | rmse_to_truth | 0.03945 | 0.01999 | +0.643 | 0.108 | 1/8 |
| test_recovers_mean[monotone] **fails** | scam | rmse_to_truth | 0.02786 | 0.02363 | +0.166 | 0.014 | 0/8 |
| test_predicts_held_out_rows[zenith_cylinder] **fails** | mgcv | held_out_rmse | 2.524 | 0.771 | +0.154 | 0.621 | 4/5 |
| test_recovers_mean_and_noise[tensor] **fails** | mgcv | log_sigma_rmse_to_truth | 0.1972 | 0.1625 | +0.126 | 0.199 | 4/8 |
| test_recovers_dispersion[beta] **fails** | gamlss | log_sd_rmse_to_truth | 0.03717 | 0.03419 | +0.103 | 0.051 | 2/8 |
| test_predictive_distribution[gagurine] **fails** | gamlss | held_out_nll | 2.876 | 2.78 | +0.096 | 0.044 | 1/5 |
| test_recovers_mean[convex] **fails** | scam | rmse_to_truth | 0.02104 | 0.01922 | +0.096 | 0.026 | 0/8 |
| test_transformation_normalizes_a_skewed_sample[wine_prices] | scipy_yeojohnson | ks_distance | 0.3652 | 0.3385 | +0.089 | 0.057 | 1/3 |
| test_recovers_function[matern_nu2.5] | mgcv | rmse_to_truth | 0.02176 | 0.02035 | +0.074 | 0.039 | 2/8 |
| test_recovers_linear_predictor[student_t-additive] | mgcv | eta_rmse_to_truth | 0.06012 | 0.05665 | +0.067 | 0.050 | 2/8 |
| test_recovers_mean_and_noise[thin_plate] | mgcv | log_sigma_rmse_to_truth | 0.09578 | 0.09267 | +0.058 | 0.056 | 4/8 |
| test_recovers_function[duchon_2d_default_n1500] | mgcv | rmse_to_truth | 0.01918 | 0.01813 | +0.056 | 0.025 | 1/4 |
| test_recovers_probability_by_age | mgcv | probability_rmse_to_truth | 0.05088 | 0.04811 | +0.053 | 0.031 | 9/25 |
| test_recovers_linear_predictor[student_t-tensor] | mgcv | eta_rmse_to_truth | 0.08047 | 0.07712 | +0.049 | 0.035 | 2/8 |
| test_recovers_class_probabilities[smooth_by_group] | mgcv | probability_rmse_to_truth | 0.05023 | 0.04748 | +0.049 | 0.045 | 1/5 |
| test_recovers_linear_predictor[binomial_logit-additive] | mgcv | eta_rmse_to_truth | 0.2138 | 0.2031 | +0.045 | 0.063 | 5/8 |
| test_recovers_survival_curves[weibull_linear] | survreg | survival_rmse_to_truth | 0.03012 | 0.02903 | +0.044 | 0.054 | 3/6 |
| test_recovers_function[duchon_2d_power0] | mgcv | rmse_to_truth | 0.03592 | 0.03454 | +0.043 | 0.015 | 1/8 |
| test_recovers_function[duchon_2d_default_n400] **fails** | mgcv | rmse_to_truth | 0.03605 | 0.03454 | +0.042 | 0.005 | 0/8 |
| test_recovers_function[matern_nu3.5] | mgcv | rmse_to_truth | 0.02128 | 0.02044 | +0.041 | 0.047 | 2/8 |
| test_marginal_slope_ranks_patients | coxph | held_out_concordance | 0.6664 | 0.6776 | +0.038 | 0.024 | 1/5 |
| test_recovers_function[duchon_2d_k49] | mgcv | rmse_to_truth | 0.03589 | 0.03454 | +0.036 | 0.010 | 1/8 |
| test_recovers_mean[random_slope] | lme4 | rmse_to_truth | 0.09492 | 0.09206 | +0.031 | 0.010 | 1/8 |
| test_recovers_linear_predictor[tweedie-tensor] | mgcv | eta_rmse_to_truth | 0.1915 | 0.1862 | +0.030 | 0.059 | 3/8 |
| test_recovers_function[pspline_1d] | mgcv | rmse_to_truth | 0.02972 | 0.02894 | +0.027 | 0.012 | 2/8 |
| test_recovers_mean_and_noise[thin_plate] | mgcv | mu_rmse_to_truth | 0.03009 | 0.02943 | +0.025 | 0.015 | 3/8 |
| test_predicts_held_out_rows[visits_poisson] | mgcv | held_out_deviance | 3.184 | 3.102 | +0.024 | 0.015 | 1/5 |
| test_recovers_mean_and_noise[additive] | mgcv | log_sigma_rmse_to_truth | 0.146 | 0.146 | +0.023 | 0.052 | 5/8 |
| test_predicts_held_out_rows[visits_poisson_by] | mgcv | held_out_deviance | 3.209 | 3.145 | +0.022 | 0.017 | 3/5 |
| test_recovers_function[tensor_2d] | mgcv | rmse_to_truth | 0.03332 | 0.03234 | +0.020 | 0.075 | 5/8 |
| test_predicts_held_out_rows[city_temperature] | mgcv | held_out_rmse | 2.681 | 2.634 | +0.018 | 0.006 | 0/5 |
| test_recovers_linear_predictor[beta-tensor] | mgcv | eta_rmse_to_truth | 0.09599 | 0.09451 | +0.017 | 0.061 | 6/8 |
| test_predicts_held_out_rows[sleepstudy_forecast] | lme4 | held_out_rmse | 46.32 | 45.69 | +0.013 | 0.002 | 0/4 |
| test_predictive_distribution[nottem] | constant_noise | held_out_nll | 2.282 | 2.272 | +0.010 | 0.012 | 2/5 |
| test_predicts_held_out_patients[veteran_lognormal] | survreg | held_out_concordance | 0.7122 | 0.7152 | +0.010 | 0.008 | 0/5 |
| test_predicts_held_out_rows[crabs_gamma] | mgcv | held_out_deviance | 0.002645 | 0.00262 | +0.010 | 0.011 | 2/5 |
| test_recovers_function[matern_nu1.5] | mgcv | rmse_to_truth | 0.02359 | 0.02344 | +0.007 | 0.008 | 3/8 |
| test_recovers_function[duchon_1d_eight_waves_default] | mgcv | rmse_to_truth | 0.6935 | 0.6897 | +0.005 | 0.003 | 2/8 |
| test_recovers_class_probabilities[linear] | mgcv | probability_rmse_to_truth | 0.02277 | 0.02246 | +0.004 | 0.042 | 2/5 |
| test_predictive_distribution[nottem] | gamlss | held_out_nll | 2.282 | 2.278 | +0.004 | 0.025 | 2/5 |
| test_predictive_distribution[gagurine] | gamlss | held_out_crps | 2.212 | 2.207 | +0.003 | 0.004 | 2/5 |
| test_predicts_held_out_patients[veteran_weibull] | survreg | held_out_concordance | 0.7159 | 0.716 | +0.002 | 0.008 | 1/5 |
| test_predictive_distribution[nottem] | gamlss | held_out_crps | 1.307 | 1.304 | +0.002 | 0.015 | 1/5 |
| test_predicts_held_out_rows[nottem_cyclic] | mgcv | held_out_rmse | 2.315 | 2.311 | +0.002 | 0.002 | 2/5 |
| test_predictive_distribution[gagurine] | mgcv | held_out_crps | 2.212 | 2.209 | +0.002 | 0.001 | 1/5 |
| test_classifies_prostate | mgcv | held_out_auc | 0.7042 | 0.7046 | +0.001 | 0.004 | 1/5 |
| test_classifies_prostate | sklearn | held_out_auc | 0.7042 | 0.7046 | +0.001 | 0.004 | 1/5 |
| test_predicts_held_out_rows[visits_tweedie] | mgcv | held_out_deviance | 3.093 | 3.089 | +0.001 | 0.002 | 2/5 |
| test_classifies_prostate | pygam | held_out_auc | 0.7042 | 0.7045 | +0.001 | 0.004 | 1/5 |
| test_recovers_mean_and_noise[smooth] | gamlss | mu_rmse_to_truth | 0.05564 | 0.0557 | +0.001 | 0.046 | 4/8 |
| test_predicts_held_out_rows[quakes_thin_plate] | mgcv | held_out_rmse | 0.3802 | 0.3799 | +0.001 | 0.000 | 0/5 |
| test_predicts_held_out_rows[lidar_pspline] | mgcv | held_out_rmse | 0.08229 | 0.08225 | +0.001 | 0.001 | 2/5 |
| test_classifies_prostate | mgcv | held_out_log_loss | 0.6153 | 0.6151 | +0.000 | 0.001 | 3/5 |
| test_classifies_prostate | sklearn | held_out_log_loss | 0.6153 | 0.6152 | +0.000 | 0.001 | 3/5 |
| test_predicts_held_out_rows[visits_negbin] | mgcv | held_out_deviance | 3.092 | 3.091 | +0.000 | 0.002 | 2/5 |
| test_classifies_prostate | pygam | held_out_log_loss | 0.6153 | 0.6153 | -0.000 | 0.001 | 3/5 |
| test_recovers_function[smooth_plus_linear] | mgcv | rmse_to_truth | 0.02297 | 0.02297 | -0.000 | 0.000 | 4/8 |
| test_predicts_held_out_rows[sleepstudy_factor_smooth] | mgcv | held_out_rmse | 28.07 | 28.1 | -0.001 | 0.003 | 2/5 |
| test_predictive_distribution[lidar] | gamlss | held_out_nll | -1.454 | -1.453 | -0.001 | 0.003 | 4/5 |
| test_recovers_function[thin_plate_linear_truth] | mgcv | rmse_to_truth | 0.03466 | 0.03476 | -0.002 | 0.002 | 6/8 |
| test_predictive_distribution[lidar] | mgcv | held_out_crps | 0.03877 | 0.03888 | -0.003 | 0.003 | 3/5 |
| test_predictive_distribution[lidar] | gamlss | held_out_crps | 0.03877 | 0.03888 | -0.003 | 0.002 | 4/5 |
| test_predicts_held_out_patients[veteran_lognormal] | survreg | held_out_brier | 0.1596 | 0.1602 | -0.003 | 0.006 | 3/5 |
| test_predicts_held_out_patients[veteran_weibull] | survreg | held_out_brier | 0.1531 | 0.1538 | -0.004 | 0.007 | 3/5 |
| test_predictive_distribution[lidar] | mgcv | held_out_nll | -1.454 | -1.449 | -0.005 | 0.004 | 4/5 |
| test_counts_against_boosted_gam[visits] | ebm | deviance | 3.086 | 3.103 | -0.006 | 0.003 | 4/5 |
| test_classifies_prostate | ebm | held_out_log_loss | 0.6153 | 0.6218 | -0.007 | 0.003 | 5/5 |
| test_recovers_survival_curves[loglogistic_linear] | survreg | survival_rmse_to_truth | 0.03184 | 0.03214 | -0.010 | 0.004 | 5/6 |
| test_recovers_linear_predictor[poisson-additive] | mgcv | eta_rmse_to_truth | 0.1135 | 0.115 | -0.012 | 0.051 | 6/8 |
| test_smooth_intervals[gaussian_90_wiggly] | mgcv | interval_score | 0.2408 | 0.2438 | -0.015 | 0.005 | 28/40 |
| test_recovers_linear_predictor[binomial_probit-additive] | mgcv | eta_rmse_to_truth | 0.1419 | 0.1426 | -0.016 | 0.027 | 5/8 |
| test_recovers_function[thin_plate_1d] | mgcv | rmse_to_truth | 0.0299 | 0.03035 | -0.017 | 0.010 | 7/8 |
| test_predicts_held_out_rows[quakes_matern] | mgcv | held_out_rmse | 0.3807 | 0.3872 | -0.018 | 0.006 | 5/5 |
| test_smooth_intervals[gaussian_95] | mgcv | interval_score | 0.271 | 0.2742 | -0.019 | 0.013 | 32/40 |
| test_classifies_prostate | ebm | held_out_auc | 0.7042 | 0.6976 | -0.021 | 0.015 | 3/5 |
| test_continuation_ratio | mgcv | eta_rmse_to_truth | 0.2147 | 0.2203 | -0.022 | 0.027 | 5/8 |
| test_recovers_class_probabilities[tensor] | mgcv | probability_rmse_to_truth | 0.04964 | 0.05065 | -0.023 | 0.044 | 3/5 |
| test_recovers_mean[random_intercept] | mgcv | rmse_to_truth | 0.05948 | 0.06092 | -0.023 | 0.013 | 6/8 |
| test_recovers_mean_and_noise[by_group] | mgcv | mu_rmse_to_truth | 0.04371 | 0.04462 | -0.024 | 0.023 | 7/8 |
| test_gaussian_process_against_exact | sklearn_gp | rmse_to_truth | 0.1332 | 0.1367 | -0.025 | 0.020 | 6/8 |
| test_recovers_mean[sphere] | mgcv | rmse_to_truth | 0.05449 | 0.05595 | -0.030 | 0.018 | 7/8 |
| test_smooth_intervals[poisson_95] | mgcv | interval_score | 0.4401 | 0.4545 | -0.032 | 0.012 | 28/40 |
| test_recovers_dispersion[gamma] | gamlss | log_sd_rmse_to_truth | 0.07344 | 0.07512 | -0.032 | 0.017 | 6/8 |
| test_recovers_linear_predictor[poisson-tensor] | mgcv | eta_rmse_to_truth | 0.1155 | 0.1197 | -0.032 | 0.021 | 7/8 |
| test_predictive_distribution[gagurine] | mgcv | held_out_nll | 2.876 | 2.911 | -0.035 | 0.050 | 2/5 |
| test_recovers_class_probabilities[smooth] | mgcv | probability_rmse_to_truth | 0.05284 | 0.05445 | -0.036 | 0.031 | 3/5 |
| test_recovers_mean[factor_smooth_sz] | mgcv | rmse_to_truth | 0.06257 | 0.06486 | -0.036 | 0.009 | 8/8 |
| test_recovers_mean_and_noise[by_group] | mgcv | log_sigma_rmse_to_truth | 0.1816 | 0.1886 | -0.036 | 0.016 | 7/8 |
| test_recovers_linear_predictor[gamma-tensor] | mgcv | eta_rmse_to_truth | 0.1012 | 0.1045 | -0.037 | 0.038 | 4/8 |
| test_recovers_function[duchon_1d_noisy] | mgcv | rmse_to_truth | 0.02641 | 0.02724 | -0.037 | 0.012 | 8/8 |
| test_default_smooth_recovers_curve[gamma] | mgcv | eta_rmse_to_truth | 0.038 | 0.03927 | -0.037 | 0.018 | 5/8 |
| test_exposure_offset | mgcv | eta_rmse_to_truth | 0.1383 | 0.1438 | -0.038 | 0.014 | 7/8 |
| test_recovers_linear_predictor[binomial_probit-tensor] | mgcv | eta_rmse_to_truth | 0.1504 | 0.1557 | -0.038 | 0.028 | 5/8 |
| test_recovers_dispersion[negbin] | gamlss | log_mu_rmse_to_truth | 0.07035 | 0.07265 | -0.039 | 0.018 | 5/8 |
| test_recovers_mean_and_noise[additive] | mgcv | mu_rmse_to_truth | 0.05947 | 0.06232 | -0.039 | 0.034 | 5/8 |
| test_smooth_intervals[binomial_95] | mgcv | interval_score | 1.04 | 1.081 | -0.039 | 0.008 | 33/40 |
| test_recovers_linear_predictor[binomial_logit-tensor] | mgcv | eta_rmse_to_truth | 0.2092 | 0.2181 | -0.040 | 0.034 | 6/8 |
| test_posterior_draws | mgcv_gam.mh | posterior_mean_rmse | 0.05618 | 0.05901 | -0.046 | 0.033 | 3/4 |
| test_predicts_held_out_rows[bike_torus] | mgcv | held_out_rmse | 0.2157 | 0.2261 | -0.047 | 0.007 | 5/5 |
| test_recovers_mean[kriging] | fields | rmse_to_truth | 0.07858 | 0.08265 | -0.051 | 0.017 | 7/8 |
| test_recovers_mean_and_noise[cyclic] | gamlss | log_sigma_rmse_to_truth | 0.134 | 0.1399 | -0.053 | 0.043 | 7/8 |
| test_recovers_dispersion[gamma] | gamlss | log_mu_rmse_to_truth | 0.06036 | 0.06361 | -0.054 | 0.028 | 5/8 |
| test_recovers_function[smooth_plus_tensor] | mgcv | rmse_to_truth | 0.03349 | 0.03545 | -0.057 | 0.034 | 3/4 |
| test_recovers_linear_predictor[binomial_cloglog-tensor] | mgcv | eta_rmse_to_truth | 0.1593 | 0.1672 | -0.057 | 0.028 | 6/8 |
| test_recovers_linear_predictor[binomial_cloglog-additive] | mgcv | eta_rmse_to_truth | 0.1391 | 0.1474 | -0.058 | 0.023 | 6/8 |
| test_default_smooth_recovers_curve[tweedie] | mgcv | eta_rmse_to_truth | 0.08939 | 0.09441 | -0.058 | 0.025 | 7/8 |
| test_recovers_function[thin_plate_2d] | mgcv | rmse_to_truth | 0.02153 | 0.02283 | -0.061 | 0.032 | 5/8 |
| test_counts_against_boosted_gam[simulated] | ebm | deviance | 0.03364 | 0.03471 | -0.063 | 0.079 | 15/25 |
| test_recovers_mean[smooth_by_factor] | mgcv | rmse_to_truth | 0.03967 | 0.04206 | -0.065 | 0.022 | 7/8 |
| test_recovers_linear_predictor[negbin-additive] | mgcv | eta_rmse_to_truth | 0.1141 | 0.122 | -0.067 | 0.028 | 7/8 |
| test_recovers_mean_and_noise[tensor] | mgcv | mu_rmse_to_truth | 0.06891 | 0.07322 | -0.079 | 0.064 | 5/8 |
| test_recovers_linear_predictor[beta-additive] | mgcv | eta_rmse_to_truth | 0.07061 | 0.07656 | -0.079 | 0.015 | 8/8 |
| test_recovers_dispersion[beta] | gamlss | log_mu_rmse_to_truth | 0.02131 | 0.02338 | -0.082 | 0.038 | 5/8 |
| test_recovers_mean[factor_smooth_fs] | mgcv | rmse_to_truth | 0.06393 | 0.06954 | -0.086 | 0.018 | 8/8 |
| test_posterior_draws | mgcv_gam.mh | interval_score | 0.2372 | 0.2697 | -0.090 | 0.068 | 3/4 |
| test_recovers_linear_predictor[tweedie-additive] | mgcv | eta_rmse_to_truth | 0.1236 | 0.134 | -0.091 | 0.032 | 7/8 |
| test_recovers_dispersion[negbin] | gamlss | log_sd_rmse_to_truth | 0.07852 | 0.08524 | -0.094 | 0.052 | 5/8 |
| test_recovers_linear_predictor[gamma-additive] | mgcv | eta_rmse_to_truth | 0.08057 | 0.08884 | -0.095 | 0.024 | 8/8 |
| test_recovers_function[concurvity] | mgcv | rmse_to_truth | 0.08948 | 0.1025 | -0.105 | 0.060 | 7/8 |
| test_recovers_mean_and_noise[smooth] | gamlss | log_sigma_rmse_to_truth | 0.1269 | 0.1361 | -0.106 | 0.062 | 5/8 |
| test_transformation_normalizes_a_skewed_sample[skewed] | scipy_yeojohnson | ks_distance | 0.06205 | 0.06945 | -0.110 | 0.028 | 6/6 |
| test_recovers_function[duchon_1d_default_n1500] | mgcv | rmse_to_truth | 0.008014 | 0.008959 | -0.111 | 0.046 | 6/8 |
| test_recovers_function[isolated_points] | mgcv | rmse_to_truth | 0.0317 | 0.03395 | -0.123 | 0.058 | 5/8 |
| test_recovers_mean_and_noise[smooth_boosted] | gamboostLSS | mu_rmse_to_truth | 0.1514 | 0.169 | -0.124 | 0.079 | 3/3 |
| test_recovers_function[concurvity_default_basis] | mgcv | rmse_to_truth | 0.08776 | 0.1031 | -0.135 | 0.042 | 7/8 |
| test_recovers_function[tensor_3d] | mgcv | rmse_to_truth | 0.04914 | 0.0572 | -0.150 | 0.061 | 4/4 |
| test_group_effects_are_pooled[weibull] | survreg_fixed_effects | survival_rmse_to_truth | 0.06968 | 0.08231 | -0.164 | 0.083 | 5/6 |
| test_recovers_survival_curves[lognormal_smooth] | survreg | survival_rmse_to_truth | 0.03692 | 0.04359 | -0.173 | 0.068 | 6/6 |
| test_recovers_mean[smooth_by_group_with_intercepts] | mgcv | rmse_to_truth | 0.04717 | 0.05551 | -0.178 | 0.039 | 8/8 |
| test_competing_risks | aalen_johansen | cif_rmse_to_truth | 0.01747 | 0.02007 | -0.179 | 0.075 | 5/6 |
| test_recovers_mean_and_noise[cyclic] | gamlss | mu_rmse_to_truth | 0.03411 | 0.04151 | -0.185 | 0.083 | 7/8 |
| test_recovers_survival_curves[weibull_smooth_by_group] | survreg | survival_rmse_to_truth | 0.05217 | 0.0655 | -0.209 | 0.094 | 4/6 |
| test_recovers_function[duchon_1d_default_n400] | mgcv | rmse_to_truth | 0.0154 | 0.01932 | -0.223 | 0.050 | 8/8 |
| test_predictive_distribution[gagurine] | constant_noise | held_out_nll | 2.876 | 3.134 | -0.258 | 0.189 | 3/5 |
| test_recovers_function[tensor_interaction] | mgcv | rmse_to_truth | 0.04912 | 0.08783 | -0.271 | 0.266 | 6/8 |
| test_predictive_distribution[lidar] | constant_noise | held_out_nll | -1.454 | -1.11 | -0.345 | 0.049 | 5/5 |
| test_recovers_function[torus] | mgcv | rmse_to_truth | 0.05722 | 0.09162 | -0.440 | 0.094 | 8/8 |
| test_recovers_function[cylinder_frequency_4] | mgcv | rmse_to_truth | 0.05302 | 0.08376 | -0.446 | 0.098 | 4/4 |
| test_recovers_function[cylinder] | mgcv | rmse_to_truth | 0.0268 | 0.04539 | -0.519 | 0.106 | 8/8 |
| test_recovers_mean_and_noise[smooth_boosted] | gamboostLSS | log_sigma_rmse_to_truth | 0.05949 | 0.1023 | -0.596 | 0.161 | 3/3 |
| test_recovers_function[cyclic_1d] | mgcv | rmse_to_truth | 0.01801 | 0.03069 | -0.619 | 0.114 | 8/8 |
| test_recovers_function[cylinder_frequency_8] | mgcv | rmse_to_truth | 0.06443 | 0.1455 | -0.822 | 0.153 | 2/2 |

### tests/quality/quality_categorical.py::test_classifies_penguins: failed

```
ver provenance: origin=Solver, plan=solver=Arc, search_hessian_source=Analytic, claimed_converged=false, termination=trust_region_reject_floor(radius=1.000000e-12 at floor 1.000000e-12 after 41 consecutive rejections) [made no stationarity claim], stop_reason=RejectFloor after 182 outer iteration(s); final objective -7.431576e0, projected gradient norm 2.751e0 against stationarity bound 2.298e-7 (rung=coordinate-band derived_standard=true). A fit is only minted from a converged optimization; the best iterate is carried as a checkpoint — resume by seeding the outer search at rho_checkpoint = [0.8846938482898737, 0.9975423651861639, -0.8116366753906228, -11.649213462038833, -11.70364855473688, 2.043439683564327, 0.02695137368026206, 0.07042468631759823, -0.07027716616939958, -9.488963851060259, -0.05036978126256071, -9.449650448474582, 0.16078537559980335, 4.865092139537205, 1.4535467119205716, 0.11143747377669601, 6.112807688906576, 6.513153851056433, 0.9471347068655478, 5.401527932269104, 4.0140259872792825, 0.43761196133903424, -11.471254583231023, -14.729379391776739].; last_evaluated_rho=[0.8846938482898737, 0.9975423651861639, -0.8116366753906228, -11.649213462038833, -11.70364855473688, 2.043439683564327, 0.02695137368026206, 0.07042468631759823, -0.07027716616939958, -9.488963851060259, -0.05036978126256071, -9.449650448474582, 0.16078537559980335, 4.865092139537205, 1.4535467119205716, 0.11143747377669601, 6.112807688906576, 6.513153851056433, 0.9471347068655478, 5.401527932269104, 4.0140259872792825, 0.43761196133903424, -11.471254583231023, -14.729379391776739]; no fit was assembled.
E   variant: EstimationError::RemlDidNotConverge
E   category: convergence
E   help: There is no model, because the fit stopped before it reached an optimum. Try fewer terms or a smaller k, and look for a separated outcome, extreme values, or two columns that carry the same information. If that does not help, please report this message at https://github.com/SauersML/gam/issues.
```

### tests/quality/quality_families.py::test_recovers_linear_predictor[negbin-tensor]: failed

```
../gam/gam/tests/quality/quality_families.py:158: in test_recovers_linear_predictor
    gam = [rmse(predict(fit(s, f"y ~ {terms}", **family.options), grid)["eta"], target) for s in splits]
                        ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
../gam/gam/tests/quality/quality_harness.py:95: in fit
    return gamfit.fit(split.train, formula, **options)
           ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/gamfit/_api.py:343: in fit
    rust_module().fit_table(
E   gamfit._rust.ConvergenceError: Negative-binomial (theta, rho) optimization did not certify a joint optimum within 200 round(s): projected rho-gradient 8.595e-5 against 3.356e-3, theta-score Newton residual 7.711e-9 against the score's own rounding band 2.756e-12 plus a root displacement of none, because the judged rho curvature is not positive definite. A fit is only minted when both analytic partials are stationary at one identical point; resume from theta=3.696553e0 and rho=[6.2199189125337515, -4.2994225028010336, 17.457783523015877, 18.12019736236005, 11.708191922567678, -2.3950008226960025, 10.04807137028164].
E   variant: EstimationError::NegativeBinomialAlternationDidNotConverge
E   category: convergence
E   help: There is no model, because the fit stopped before it reached an optimum. Try fewer terms or a smaller k, and look for a separated outcome, extreme values, or two columns that carry the same information. If that does not help, please report this message at https://github.com/SauersML/gam/issues.
```

### tests/quality/quality_location_scale.py::test_predictive_distribution[gagurine]: failed

```
../gam/gam/tests/quality/conftest.py:48: in pytest_pyfunc_call
    measured.finish()
../gam/gam/tests/quality/quality_harness.py:292: in finish
    assert not self.failures, "\n".join(self.failures)
           ^^^^^^^^^^^^^^^^^
E   AssertionError: held_out_nll: gam 2.87642 against gamlss 2.78037, log ratio +0.0960 over 5 splits (above the ceiling 0.0198)
```

### tests/quality/quality_location_scale.py::test_recovers_dispersion[beta]: failed

```
../gam/gam/tests/quality/conftest.py:48: in pytest_pyfunc_call
    measured.finish()
../gam/gam/tests/quality/quality_harness.py:292: in finish
    assert not self.failures, "\n".join(self.failures)
           ^^^^^^^^^^^^^^^^^
E   AssertionError: log_sd_rmse_to_truth: gam 0.0371744 against gamlss 0.0341882, log ratio +0.1028 over 8 splits (above the ceiling 0.0953)
```

### tests/quality/quality_location_scale.py::test_recovers_mean_and_noise[tensor]: failed

```
../gam/gam/tests/quality/conftest.py:48: in pytest_pyfunc_call
    measured.finish()
../gam/gam/tests/quality/quality_harness.py:292: in finish
    assert not self.failures, "\n".join(self.failures)
           ^^^^^^^^^^^^^^^^^
E   AssertionError: log_sigma_rmse_to_truth: gam 0.197231 against mgcv 0.162547, log ratio +0.1263 over 8 splits (above the ceiling 0.0953)
```

### tests/quality/quality_mgcv_smooths.py::test_predicts_held_out_rows[zenith_cylinder]: failed

```
../gam/gam/tests/quality/conftest.py:48: in pytest_pyfunc_call
    measured.finish()
../gam/gam/tests/quality/quality_harness.py:292: in finish
    assert not self.failures, "\n".join(self.failures)
           ^^^^^^^^^^^^^^^^^
E   AssertionError: held_out_r2 = 0.956611, required at least 0.97
E   held_out_rmse: gam 2.52405 against mgcv 0.770978, log ratio +0.1543 over 5 splits (above the ceiling 0.0953)
```

### tests/quality/quality_mgcv_smooths.py::test_recovers_function[duchon_1d_eight_waves_k20]: failed

```
../gam/gam/tests/quality/conftest.py:48: in pytest_pyfunc_call
    measured.finish()
../gam/gam/tests/quality/quality_harness.py:292: in finish
    assert not self.failures, "\n".join(self.failures)
           ^^^^^^^^^^^^^^^^^
E   AssertionError: rmse_to_truth: gam 0.192168 against mgcv 0.0830574, log ratio +0.8901 over 8 splits (above the ceiling 0.0953)
```

### tests/quality/quality_mgcv_smooths.py::test_recovers_function[duchon_1d_eight_waves_k50]: failed

```
../gam/gam/tests/quality/conftest.py:48: in pytest_pyfunc_call
    measured.finish()
../gam/gam/tests/quality/quality_harness.py:292: in finish
    assert not self.failures, "\n".join(self.failures)
           ^^^^^^^^^^^^^^^^^
E   AssertionError: rmse_to_truth: gam 0.0729119 against mgcv 0.0347949, log ratio +0.6776 over 8 splits (above the ceiling 0.0953)
```

### tests/quality/quality_mgcv_smooths.py::test_recovers_function[duchon_1d_k30]: failed

```
../gam/gam/tests/quality/conftest.py:48: in pytest_pyfunc_call
    measured.finish()
../gam/gam/tests/quality/quality_harness.py:292: in finish
    assert not self.failures, "\n".join(self.failures)
           ^^^^^^^^^^^^^^^^^
E   AssertionError: rmse_to_truth: gam 0.0394518 against mgcv 0.0199941, log ratio +0.6435 over 8 splits (above the ceiling 0.0953)
```

### tests/quality/quality_mgcv_smooths.py::test_recovers_function[duchon_2d_default_n400]: failed

```
../gam/gam/tests/quality/conftest.py:48: in pytest_pyfunc_call
    measured.finish()
../gam/gam/tests/quality/quality_harness.py:292: in finish
    assert not self.failures, "\n".join(self.failures)
           ^^^^^^^^^^^^^^^^^
E   AssertionError: rmse_to_truth: gam 0.0360477 against mgcv 0.0345362, log ratio +0.0423 over 8 splits (a resolved loss)
```

### tests/quality/quality_recovery.py::test_one_distant_point_leaves_the_rest_resolved[at_100]: failed

```
"s(x)", replicates(simulate, 6, seed=41), np.sin(6 * grid.x.to_numpy()))
../gam/gam/tests/quality/quality_recovery.py:82: in judge
    fits = [predict(fit(s, f"y ~ {terms}"), s.test, interval=0.95) for s in splits]
                    ^^^^^^^^^^^^^^^^^^^^^^
../gam/gam/tests/quality/quality_harness.py:95: in fit
    return gamfit.fit(split.train, formula, **options)
           ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
/opt/hostedtoolcache/Python/3.12.16/x64/lib/python3.12/site-packages/gamfit/_api.py:343: in fit
    rust_module().fit_table(
E   gamfit._rust.ConvergenceError: Outer smoothing-parameter optimization did not certify a stationary optimum (standard REML): gradient |g|=3.582e0 |Pg|=3.582e0 bound=2.222e0 (rung=curvature-resolvability derived_standard=true) hessian_psd=yes curvature_source=terminal-analytic railed=[] → NOT STATIONARY (|Pg|=3.582e0 > bound=2.222e0); |Pg| carriers: [#0 theta=-2.3382e1 Pg=3.571e0, #1 theta=-8.1653e-1 Pg=-2.903e-1]; solver provenance: origin=Solver, plan=solver=Arc, search_hessian_source=Analytic, claimed_converged=false, termination=trust_region_reject_floor(radius=1.000000e-12 at floor 1.000000e-12 after 10 consecutive rejections) [made no stationarity claim], stop_reason=RejectFloor after 102 outer iteration(s); final objective -1.650000e1, projected gradient norm 3.582e0 against stationarity bound 2.222e0 (rung=curvature-resolvability derived_standard=true). A fit is only minted from a converged optimization; the best iterate is carried as a checkpoint — resume by seeding the outer search at rho_checkpoint = [-23.38230664668153, -0.8165292508593776].
E   variant: EstimationError::RemlDidNotConverge
E   category: convergence
E   help: There is no model, because the fit stopped before it reached an optimum. Try fewer terms or a smaller k, and look for a separated outcome, extreme values, or two columns that carry the same information. If that does not help, please report this message at https://github.com/SauersML/gam/issues.
```

### tests/quality/quality_recovery.py::test_one_distant_point_leaves_the_rest_resolved[at_1e6]: failed

```
../gam/gam/tests/quality/conftest.py:48: in pytest_pyfunc_call
    measured.finish()
../gam/gam/tests/quality/quality_harness.py:292: in finish
    assert not self.failures, "\n".join(self.failures)
           ^^^^^^^^^^^^^^^^^
E   AssertionError: standardized_error = 3.28105, required at most 1.4
```

### tests/quality/quality_survival.py::test_group_effects_are_pooled[transformation]: failed

```
worker 'gw1' crashed while running 'tests/quality/quality_survival.py::test_group_effects_are_pooled[transformation]'
(a case over --timeout ends its worker the same way)
```

### tests/quality/quality_survival.py::test_interval_censoring: failed

```
worker 'gw3' crashed while running 'tests/quality/quality_survival.py::test_interval_censoring'
(a case over --timeout ends its worker the same way)
```

### tests/quality/quality_survival.py::test_learned_frailty: failed

```
worker 'gw6' crashed while running 'tests/quality/quality_survival.py::test_learned_frailty'
(a case over --timeout ends its worker the same way)
```

### tests/quality/quality_survival.py::test_noise_covariate_stays_flat: failed

```
worker 'gw8' crashed while running 'tests/quality/quality_survival.py::test_noise_covariate_stays_flat'
(a case over --timeout ends its worker the same way)
```

### tests/quality/quality_survival.py::test_predicts_held_out_patients[cirrhosis_flexible]: failed

```
worker 'gw9' crashed while running 'tests/quality/quality_survival.py::test_predicts_held_out_patients[cirrhosis_flexible]'
(a case over --timeout ends its worker the same way)
```

### tests/quality/quality_survival.py::test_predicts_held_out_patients[heart_flexible]: failed

```
worker 'gw10' crashed while running 'tests/quality/quality_survival.py::test_predicts_held_out_patients[heart_flexible]'
(a case over --timeout ends its worker the same way)
```

### tests/quality/quality_survival.py::test_predicts_held_out_patients[veteran_flexible]: failed

```
worker 'gw4' crashed while running 'tests/quality/quality_survival.py::test_predicts_held_out_patients[veteran_flexible]'
(a case over --timeout ends its worker the same way)
```

### tests/quality/quality_survival.py::test_recovers_survival_curves[flexible_baseline]: failed

```
worker 'gw0' crashed while running 'tests/quality/quality_survival.py::test_recovers_survival_curves[flexible_baseline]'
(a case over --timeout ends its worker the same way)
```

### tests/quality/quality_survival.py::test_recovers_survival_curves[flexible_baseline_smooth]: failed

```
worker 'gw5' crashed while running 'tests/quality/quality_survival.py::test_recovers_survival_curves[flexible_baseline_smooth]'
(a case over --timeout ends its worker the same way)
```

### tests/quality/quality_survival.py::test_recovers_varying_scale: failed

```
worker 'gw2' crashed while running 'tests/quality/quality_survival.py::test_recovers_varying_scale'
(a case over --timeout ends its worker the same way)
```

### tests/quality/quality_terms.py::test_recovers_mean[convex]: failed

```
../gam/gam/tests/quality/conftest.py:48: in pytest_pyfunc_call
    measured.finish()
../gam/gam/tests/quality/quality_harness.py:292: in finish
    assert not self.failures, "\n".join(self.failures)
           ^^^^^^^^^^^^^^^^^
E   AssertionError: rmse_to_truth: gam 0.0210356 against scam 0.0192211, log ratio +0.0956 over 8 splits (above the ceiling 0.0953)
```

### tests/quality/quality_terms.py::test_recovers_mean[monotone]: failed

```
../gam/gam/tests/quality/conftest.py:48: in pytest_pyfunc_call
    measured.finish()
../gam/gam/tests/quality/quality_harness.py:292: in finish
    assert not self.failures, "\n".join(self.failures)
           ^^^^^^^^^^^^^^^^^
E   AssertionError: rmse_to_truth: gam 0.0278567 against scam 0.0236301, log ratio +0.1664 over 8 splits (above the ceiling 0.0953)
```

### tests/quality/quality_terms.py::test_transformation_is_calibrated: failed

```
worker 'gw7' crashed while running 'tests/quality/quality_terms.py::test_transformation_is_calibrated'
(a case over --timeout ends its worker the same way)
```
