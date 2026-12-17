//! gam#2695: the criterion of a survival fit with a link warp has more than one optimum, and the start
//! decides which one is published.

use super::*;
use crate::fit_orchestration::{FitConfig, FitRequest, materialize};

/// 240 log-logistic spells on a quantile grid, with every fifth one censored.
fn spells() -> gam_data::EncodedDataset {
    let mut csv = String::from("entry,exit,event,x\n");
    for i in 0..240 {
        let u = (i as f64 + 0.5) / 240.0;
        let x = 2.0 * u - 1.0;
        let exit = (u / (1.0 - u)).powf(1.0 / 1.6) * (0.4 * x).exp() * 10.0 + 1.0;
        csv.push_str(&format!("0,{exit:.6},{},{x:.6}\n", i32::from(i % 5 != 0)));
    }
    let folder = tempfile::tempdir().expect("a folder for the table");
    let path = folder.path().join("spells.csv");
    std::fs::write(&path, csv).expect("the table is written");
    gam_data::load_csvwith_inferred_schema(&path).expect("the table is read")
}

/// The start a warp gets when it brings none must not lead to a less likely fit than other starts do.
/// Zero is the start it had before.
#[test]
fn a_link_warp_without_strengths_starts_towards_the_likeliest_fit_2695() {
    let data = spells();
    let config = FitConfig {
        survival_likelihood: Some("location-scale".to_string()),
        time_degree: 3,
        time_num_internal_knots: 6,
        ..FitConfig::default()
    };
    for (degree, knots) in [(2, 3), (4, 4)] {
        let formula = format!(
            "Surv(entry, exit, event) ~ 1 + x + linkwiggle(degree={degree}, internal_knots={knots})"
        );
        let model = materialize(&formula, &data, &config).expect("the formula is accepted");
        let request = match model.request {
            FitRequest::SurvivalLocationScale(request) => Some(request),
            _ => None,
        }
        .expect("a survival location-scale request");
        let warp = request.wiggle.expect("the formula asks for a warp");
        let mut pilot_spec = request.spec.clone();
        pilot_spec.linkwiggle_block = None;
        let pilot =
            fit_survival_location_scale_terms(request.data, pilot_spec, &request.kappa_options)
                .expect("the pilot fits");
        let criterion = |start: Option<f64>| {
            let basis = select_survival_link_wiggle_basis_from_pilot(
                &pilot,
                request.spec.age_exit.view(),
                &WiggleBlockConfig {
                    degree: warp.degree,
                    num_internal_knots: warp.num_internal_knots,
                    penalty_order: 2,
                    double_penalty: warp.double_penalty,
                },
                &warp.penalty_orders,
            )
            .expect("the warp has a basis");
            let mut spec = request.spec.clone();
            let mut block = linkwiggle_block_input_from_selected_basis(basis);
            assert!(block.initial_log_lambdas.is_none(), "a selected basis brings no strengths");
            block.initial_log_lambdas =
                start.map(|start| Array1::from_elem(block.penalties.len(), start));
            spec.linkwiggle_block = Some(block);
            fit_survival_location_scale_terms(request.data, spec, &request.kappa_options)
                .map(|fit| fit.fit.reml_score().expect("a penalized fit has a criterion"))
        };
        let chosen = criterion(None).expect("the fit from the chosen start certifies");
        let others = [0.0, 2.0, 4.0].map(|start| criterion(Some(start)).ok());
        println!("degree {degree}: chosen {chosen:.6}, from 0, 2 and 4: {others:?}");
        let likeliest = others.into_iter().flatten().fold(f64::INFINITY, f64::min);
        assert!(likeliest.is_finite(), "degree {degree}: no other start certified");
        // Two certified searches of one optimum agree within `1/(2n)`.
        assert!(
            chosen <= likeliest + 0.5 / 240.0,
            "degree {degree}: the chosen start ends at {chosen}, another one at {likeliest}"
        );
    }
}
