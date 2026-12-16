//! The unified certificate ledger (task #16): every certificate states a claim,
//! evidence, and a conservative verdict on the shared ladder, and the ledger
//! rolls them up so it can never read stronger than its weakest member.

use gam::inference::certificates::{Certificate, CertificateLedger, Verdict};

use gam::inference::row_measure::CoresetCertificate;
use gam::solver::rho_optimizer::{OuterCriterionCertificate, OuterStationarityCertificate};

fn clean_criterion() -> OuterCriterionCertificate {
    OuterCriterionCertificate {
        stationarity: OuterStationarityCertificate::AnalyticGradient {
            grad_norm: 1e-9,
            projected_grad_norm: 1e-9,
            bound: 1e-6,
            rung: gam::solver::rho_optimizer::CertifiedRung {
                label: "solver-band".to_string(),
                derived_standard: false,
            },
        },
        curvature: gam::solver::rho_optimizer::CurvatureEvidence::Measured { psd: true },
        lambdas_railed: Vec::new(),
        railed_facts: Vec::new(),
        newton_polish: None,
        curvature_floor: None,
        criterion_error: None,
        value_band: None,
    }
}

#[test]
fn every_certificate_states_claim_evidence_and_conservative_verdict() {
    // Each certificate exposes a stable claim id, non-empty evidence, and a
    // verdict drawn from the conservative ladder.
    let crit = clean_criterion();
    assert_eq!(crit.claim().id, "outer-optimality");
    assert!(!crit.evidence().is_empty());
    assert_eq!(crit.verdict(), Verdict::Certified);

    let coreset = CoresetCertificate::new(0.1, 0.0, 4, 32).expect("coreset");
    assert_eq!(coreset.claim().id, "coreset-budget");
    // A budget alone certifies nothing — it is Insufficient until raced.
    assert_eq!(coreset.verdict(), Verdict::Insufficient);
}

#[test]
fn all_certified_ledger_rolls_up_certified() {
    let mut ledger = CertificateLedger::new();
    ledger.record(&clean_criterion());
    assert_eq!(ledger.overall(), Verdict::Certified);
    assert!(ledger.overall().is_certified());
}
