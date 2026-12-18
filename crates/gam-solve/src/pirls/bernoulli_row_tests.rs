//! One yes/no row: the derivatives of each side's log-probability, the information made of them,
//! and what is left of a side whose probability rounds to zero.

use super::*;
use crate::mixture_link::{
    BernoulliSide, bernoulli_log_jet6_for_inverse_link, inverse_link_complement_for_inverse_link,
    inverse_link_jet_for_inverse_link,
};
use BernoulliSide::{Failure, Success};
use StandardLink::{CLogLog, Cauchit, LogLog, Logit, Probit};
use gam_problem::{
    BetaLogisticState, GlmLikelihoodSpec, InverseLink, LatentCLogLogState, LikelihoodSpec,
    LinkComponent, MixtureLinkState, ResponseFamily, StandardLink,
};
use ndarray::array;

/// `(link, η, the first six derivatives of log μ)` from `mpmath` at 400 digits.
///
/// A failure is a success of the mirrored link at `−η`, so one table serves both sides.
const LOG_MEAN: [(StandardLink, f64, [f64; 6]); 39] = [
    (Logit, -40.0, [1.0, -4.248354255291589e-18, -4.2483542552915889e-18, -4.2483542552915889e-18, -4.2483542552915887e-18, -4.248354255291588e-18]),
    (Logit, -5.0, [9.9330714907571514e-1, -6.6480566707901549e-3, -6.5590677663225629e-3, -6.38287672580193e-3, -6.0358071157057782e-3, -0.005357415571893806]),
    (Logit, -4.0, [9.8201379003790844e-1, -1.7662706213291116e-2, -1.702733592838913e-2, -1.5790879068628921e-2, -1.3418349943211285e-2, -0.008964801148744777]),
    (Logit, -0.75, [6.7917869917539297e-1, -2.1789499376181403e-1, -7.8084283078144409e-2, 6.6974376076951819e-2, 1.2608580941235155e-1, -0.03498033584698035]),
    (Logit, 0.0, [5.0e-1, -2.5e-1, 0.0, 1.25e-1, 0.0, -0.25]),
    (Logit, 0.75, [3.2082130082460703e-1, -2.1789499376181403e-1, 7.8084283078144409e-2, 6.6974376076951819e-2, -1.2608580941235155e-1, -0.03498033584698035]),
    (Logit, 4.0, [1.7986209962091558e-2, -1.7662706213291116e-2, 1.702733592838913e-2, -1.5790879068628921e-2, 1.3418349943211285e-2, -0.008964801148744777]),
    (Logit, 5.0, [6.6928509242848556e-3, -6.6480566707901549e-3, 6.5590677663225629e-3, -6.38287672580193e-3, 6.0358071157057782e-3, -0.005357415571893806]),
    (Logit, 40.0, [4.248354255291589e-18, -4.248354255291589e-18, 4.2483542552915889e-18, -4.2483542552915889e-18, 4.2483542552915887e-18, -4.248354255291588e-18]),
    (Probit, -30.0, [3.0033259667433677e+1, -9.9889622848810991e-1, 7.3099930157844385e-5, 7.2459372109803421e-6, 9.555654977815648e-7, 1.5717585784191678e-07]),
    (Probit, -9.0, [9.1085231050028688, -9.8848520934528287e-1, 2.3907474397987586e-3, 7.2877087271227609e-4, 2.8995377143551576e-4, 0.00014113898856078907]),
    (Probit, -8.5, [8.6145953201651729, -9.8719230880772791e-1, 2.7945420853499121e-3, 8.9321786174527929e-4, 3.718074652091409e-4, 0.00018891594054654175]),
    (Probit, -3.0, [3.2830986549304365, -9.2944081321473188e-1, 3.1470672830842488e-2, 1.8930547102077378e-2, 1.3578681847727706e-2, 0.010669718169548384]),
    (Probit, -2.0, [2.3732155328228409, -8.8572089958591874e-1, 5.9355861291565813e-2, 3.9421993865946813e-2, 2.9098988655348834e-2, 0.020590019459645698]),
    (Probit, -0.5, [1.1410777703680645, -7.3151959284412105e-1, 1.6260392517612297e-1, 1.0301187006051434e-1, 4.2292792319855707e-2, -0.04321842334595217]),
    (Probit, 0.5, [5.0916043383703349e-1, -5.138245643036329e-1, 2.7099012446870783e-1, 8.8167801929197554e-2, -1.113890911178517e-1, -0.261738452303671]),
    (Probit, 2.0, [5.5247862678989959e-2, -1.1354805168857645e-1, 1.8439481503247759e-1, -1.8785468561160969e-1, -3.1091902195183747e-2, 0.44238511384330603]),
    (Probit, 3.0, [4.4378390421256638e-3, -1.3333211541740806e-2, 3.5680136876570471e-2, -8.1046222015181884e-2, 1.3967198046926724e-1, -0.11235402127059256]),
    (Probit, 8.5, [8.1662356316695501e-17, -6.9413002869191177e-16, 5.8184428875645546e-15, -4.8068504486914893e-14, 3.9112695947608296e-13, -3.132305137599046e-12]),
    (Probit, 9.0, [1.0279773571668915e-18, -9.2517962145020233e-18, 8.2238188573351318e-17, -7.2164010473115782e-16, 6.2480463768603664e-15, -5.3345856972818664e-14]),
    (Probit, 30.0, [1.4736461348785475e-196, -4.4209384046356426e-195, 1.3248078752558142e-193, -3.9655817489581714e-192, 1.185700101061684e-190, -3.5412379761892193e-189]),
    (Cauchit, -1000.0, [9.9999933333391111e-4, 9.9999800000288889e-7, 1.9999920000173333e-9, 5.9999600001213331e-12, 2.3999760000970664e-14, 1.1999832000873598e-16]),
    (Cauchit, -7.0, [1.4094725261064796e-1, 1.9599102712491621e-2, 5.3752438978273513e-3, 2.1790984973197073e-3, 1.1593117753743213e-3, 0.0007574673663994793]),
    (Cauchit, -5.0, [1.9484500305269503e-1, 3.6975810574893353e-2, 1.3647509902799769e-2, 7.3251021926623434e-3, 5.0546731421167184e-3, 0.00416476618047164]),
    (Cauchit, -0.2, [7.001149880506487e-1, -2.2088600108906432e-1, -1.0184726253347992, 2.4716263265262138e-1, 1.0687445609603159e+1, 12.985875282840674]),
    (Cauchit, 0.2, [5.4379757581798629e-1, -5.0486871724166711e-1, -2.2204809555841153e-1, 2.754321883530863, -2.4852611667184961, -43.3957112935767]),
    (Cauchit, 5.0, [1.306350670045737e-2, -5.1950808613349599e-3, 3.0614262454619924e-3, -2.3762318727302966e-3, 2.2770346757359458e-3, -0.0025850323276816662]),
    (Cauchit, 7.0, [6.6673431820092537e-3, -1.9113095560692763e-3, 8.1667936736328796e-4, -4.6235547257726236e-4, 3.2513946223025641e-4, -0.0002726326076296795]),
    (Cauchit, 1000.0, [3.1841092118452029e-7, -6.3692259106256461e-10, 1.9110694464058054e-12, -7.6454821863032887e-15, 3.8233421470248636e-17, -2.2943652324367733e-19]),
    (CLogLog, -30.0, [9.9999999999995321e-1, -4.6788114844199414e-14, -4.6788114844197954e-14, -4.6788114844195035e-14, -4.6788114844189198e-14, -4.6788114844177524e-14]),
    (CLogLog, -5.0, [9.9663480982507476e-1, -3.3614068560331543e-3, -3.3538402354252077e-3, -3.3387070629140639e-3, -3.3084409927100313e-3, -0.00324790995157053]),
    (CLogLog, -2.0, [9.338581959051936e-1, -6.4616897599770872e-2, -6.1569876071870879e-2, -5.5486990753101406e-2, -4.3365802424947808e-2, -0.019301463423097655]),
    (CLogLog, -0.75, [7.8234212025904077e-1, -1.9926932328323009e-1, -1.6289984062778239e-1, -9.1777041256881869e-2, 4.4089355395718755e-2, 0.29081279748772637]),
    (CLogLog, 0.4, [4.3301550407510199e-1, -4.0047014613513395e-1, -1.0220255051208411e-1, 3.6690292637226551e-1, 8.5993975354403667e-1, 0.4142552199078557]),
    (CLogLog, 1.25, [1.0976889901732219e-1, -2.8541141580760343e-1, 3.9029979946257947e-1, 3.886510786687301e-1, -1.866242365825666, -4.967485054119641]),
    (CLogLog, 3.0, [3.8005425112356633e-8, -7.2535394570773867e-7, 1.3080410198943996e-5, -2.2127176632050637e-4, 3.4778533648589075e-3, -0.05011810169109117]),
    (CLogLog, 3.679931643574629, [2.4051422563565906e-16, -9.2943557520704403e-15, 3.496332774270322e-13, -1.2783727780206083e-11, 4.535239367531583e-10, -1.5580359664461384e-08]),
    (CLogLog, 5.259300664374346, [5.6088690242878139e-82, -1.0732398640298857e-79, 2.0428230353402749e-77, -3.8677001533693986e-75, 7.2834644767827949e-73, -1.3641458853839987e-70]),
    (CLogLog, 6.654659400973018, [5.089738001893451e-335, -3.9465494539041362e-332, 3.0561769148352035e-329, -2.3636153302233611e-326, 1.825622620999198e-323, -1.408e-320]),
];

/// The link with `μ*(−η) = 1 − μ(η)`.
fn mirrored(link: StandardLink) -> StandardLink {
    match link {
        CLogLog => LogLog,
        LogLog => CLogLog,
        symmetric => symmetric,
    }
}

fn mixture() -> InverseLink {
    InverseLink::Mixture(MixtureLinkState {
        components: vec![LinkComponent::CLogLog, LinkComponent::Probit],
        rho: array![0.4],
        pi: array![0.6, 0.4],
    })
}

const BETA_LOGISTIC: BetaLogisticState = BetaLogisticState { epsilon: 0.35, log_delta: 0.6 };

fn latent_cloglog() -> InverseLink {
    InverseLink::LatentCLogLog(LatentCLogLogState::new(0.8).expect("a latent deviation"))
}

fn log_jet(link: &InverseLink, eta: f64, side: BernoulliSide) -> [f64; 6] {
    bernoulli_log_jet6_for_inverse_link(link, eta, side).expect("a log-probability's derivatives")
}

/// The variance `μ(1−μ)` divides nothing here. On a cloglog row at `η = 6.65` it underflows
/// together with `μ′`, and a quotient by it is `0/0` (#2273, #3317).
#[test]
fn log_probabilities_have_the_derivatives_of_a_400_digit_reference() {
    let mut off = Vec::new();
    for (link, eta, want) in LOG_MEAN {
        // A side below one half without a series of its own sums density ratios of size `ρ^m`,
        // so its error is absolute. Everywhere else it is relative.
        let sums_ratios = match link {
            Logit => false,
            CLogLog => (0.01..std::f64::consts::LN_2).contains(&eta.exp()),
            _ => eta < 0.0,
        };
        let rho = if sums_ratios { 1.0 + want[0].abs() } else { 0.0 };
        let success = log_jet(&InverseLink::Standard(link), eta, Success);
        let failure = log_jet(&InverseLink::Standard(mirrored(link)), -eta, Failure);
        for (k, want) in want.into_iter().enumerate() {
            let order = k as i32 + 1;
            let allowed =
                1e-12 * want.abs() + 64.0 * f64::EPSILON * rho.powi(order) + f64::MIN_POSITIVE;
            let reflected = (-1.0_f64).powi(order) * failure[k];
            for (side, got) in [(Success, success[k]), (Failure, reflected)] {
                if !((got - want).abs() <= allowed) {
                    off.push(format!("{link:?} {eta} {side:?} order {order}: {got:e}, not {want:e}"));
                }
            }
        }
    }
    assert!(off.is_empty(), "{off:#?}");

    // The other side of the last two has a closed form: log(1 − μ) = −e^η for cloglog.
    for eta in [-30.0_f64, 1.25, 5.26, 6.65] {
        let closed = eta.exp();
        assert_eq!(log_jet(&InverseLink::Standard(CLogLog), eta, Failure), [-closed; 6]);
        let alternating = [closed, -closed, closed, -closed, closed, -closed];
        assert_eq!(log_jet(&InverseLink::Standard(LogLog), -eta, Success), alternating);
    }
}

/// The information is `−(w/φ)·[y·(log μ)″ + (1−y)·(log(1−μ))″]`, and so are its derivatives.
#[test]
fn a_response_between_the_sides_mixes_their_information() {
    let saturated = 6.654659400973018;
    for (link, eta) in
        [(Logit, 0.75), (Probit, -2.0), (Cauchit, 7.0), (CLogLog, saturated), (LogLog, -saturated)]
    {
        let link = InverseLink::Standard(link);
        let [_, success @ ..] = log_jet(&link, eta, Success);
        let [_, failure @ ..] = log_jet(&link, eta, Failure);
        for y in [0.0, 0.25, 1.0] {
            let got = bernoulli_observed_information_jet(&link, eta, y, 2.0, 3.0)
                .expect("the row's information");
            for k in 0..5 {
                let (yes, no) = (1.5 * y * success[k], 1.5 * (1.0 - y) * failure[k]);
                assert!(
                    (got[k] + yes + no).abs() <= 4.0 * f64::EPSILON * (yes.abs() + no.abs()),
                    "{link:?} y={y} derivative {k}: {:e}, not {:e}",
                    got[k],
                    -(yes + no)
                );
            }
        }
    }
}

/// `(order, derivative of log P, difference quotient of the derivative below it)`.
fn against_quotients(
    link: &InverseLink,
    eta: f64,
    side: BernoulliSide,
    step: f64,
) -> [(i32, f64, f64); 6] {
    let [before, here, after] = [eta - step, eta, eta + step].map(|at| -> [f64; 7] {
        let mu = inverse_link_jet_for_inverse_link(link, at).expect("a mean").mu;
        let probability = match side {
            Success => mu,
            Failure => inverse_link_complement_for_inverse_link(link, at, mu),
        };
        let jet = log_jet(link, at, side);
        std::array::from_fn(|k| if k == 0 { probability.ln() } else { jet[k - 1] })
    });
    std::array::from_fn(|k| (k as i32 + 1, here[k + 1], (after[k] - before[k]) / (2.0 * step)))
}

#[test]
fn flexible_links_have_the_derivatives_of_their_own_probability() {
    for link in [mixture(), InverseLink::BetaLogistic(BETA_LOGISTIC), latent_cloglog()] {
        for eta in [-2.5, -0.7, 0.3, 1.8] {
            for side in [Success, Failure] {
                let size = 1.0 + log_jet(&link, eta, side)[0].abs();
                for (order, got, quotient) in against_quotients(&link, eta, side, 1e-4) {
                    assert!(
                        (got - quotient).abs() <= 1e-5 * size.powi(order),
                        "{link:?} {eta} {side:?} order {order}: {got:e} against {quotient:e}"
                    );
                }
            }
        }
    }
}

/// Far on the wrong side of a probit link, terms of size `|η|^m` cancel down to a derivative that
/// goes to zero. The reference above allows an error of their size there; this does not.
#[test]
fn a_probit_row_on_the_wrong_side_keeps_its_digits() {
    let probit = InverseLink::Standard(Probit);
    for (eta, side) in [(-15.0, Success), (-38.0, Success), (15.0, Failure), (38.0, Failure)] {
        let step = 1e-5 * f64::abs(eta);
        for (order, got, quotient) in &against_quotients(&probit, eta, side, step)[2..] {
            assert!(
                (got - quotient).abs() <= 1e-5 * quotient.abs(),
                "{eta} {side:?} order {order}: {got:e} against {quotient:e}"
            );
        }
    }
}

/// Far out, a side of the beta-logistic link behaves as `C·e^{−b·x}`. Its probability underflows
/// there, and the logarithm is still a line.
#[test]
fn a_beta_logistic_link_has_information_where_its_tail_underflows() {
    let far = 763.9829375030872;
    let link = InverseLink::BetaLogistic(BETA_LOGISTIC);
    let BetaLogisticState { epsilon, log_delta } = BETA_LOGISTIC;
    let (a, b) = ((log_delta - epsilon).exp(), (log_delta + epsilon).exp());
    let trigamma = gam_math::special::trigamma;
    let scale = ((trigamma(a) + trigamma(b)) / (2.0 * trigamma(1.0))).sqrt();
    for (eta, side, slope) in [(far, Failure, -b * scale), (-far, Success, a * scale)] {
        let [first, bends @ ..] = log_jet(&link, eta, side);
        assert!((first / slope - 1.0).abs() < 1e-11, "{side:?}: slope {first}, not {slope}");
        assert!(bends.iter().all(|bend| bend.abs() < 1e-9), "{side:?}: {bends:?}");
    }
    for y in [0.0, 0.4, 1.0] {
        let information =
            bernoulli_observed_information_jet(&link, far, y, 1.0, 2.0).expect("information");
        assert!(information.iter().all(|value| value.is_finite()), "y={y}: {information:?}");
    }
}

/// A binomial cloglog fit with a latent effect has this link. It isn't the canonical one, so the
/// information depends on the response and the Laplace term needs the observed one (#3802).
#[test]
fn a_latent_cloglog_fit_takes_the_observed_information() {
    let link = latent_cloglog();
    let likelihood =
        GlmLikelihoodSpec::canonical(LikelihoodSpec::new(ResponseFamily::Binomial, link.clone()));
    assert!(supports_observed_hessian_curvature_for_likelihood(&likelihood, &link));
    let [no, yes] = [0.0, 1.0].map(|y| {
        bernoulli_observed_information_jet(&link, -0.4, y, 1.0, 1.0).expect("information")[0]
    });
    assert!((yes - no).abs() > 1e-3 * no.abs(), "y = 0 gives {no}, y = 1 gives {yes}");
}

/// `1 − μ` is off by up to half a unit in the last place of one. A complement has to agree with it
/// to that, and still be there where the subtraction gives zero (#2273).
#[test]
fn composite_links_keep_a_complement_where_the_subtraction_gives_zero() {
    for link in [mixture(), InverseLink::BetaLogistic(BETA_LOGISTIC)] {
        let mut kept = false;
        for eta in [-1.5, -0.25, 0.0, 0.8, 2.0, 8.0, 12.0, 30.0] {
            let mu = inverse_link_jet_for_inverse_link(&link, eta).expect("a mean").mu;
            let complement = inverse_link_complement_for_inverse_link(&link, eta, mu);
            assert!(
                complement >= 0.0 && (complement - (1.0 - mu)).abs() <= 4.0 * f64::EPSILON,
                "{link:?} {eta}: {complement:e} against {:e}",
                1.0 - mu
            );
            kept |= mu == 1.0 && complement > 0.0;
        }
        assert!(kept, "{link:?}: no point had a mean of one and a complement");
    }
}

/// A variance made of `μ` alone is zero once `μ` rounds to one, and the Pearson residual it
/// divides is refused (#2273).
#[test]
fn a_saturated_row_keeps_its_variance() {
    for (link, eta) in [(CLogLog, 3.62), (CLogLog, 5.62), (Probit, 8.29), (Probit, 10.29)] {
        let link = InverseLink::Standard(link);
        let likelihood = GlmLikelihoodSpec::canonical(LikelihoodSpec::new(
            ResponseFamily::Binomial,
            link.clone(),
        ));
        let residual = glm_residuals(
            array![0.0].view(),
            array![eta].view(),
            array![1.0].view(),
            &likelihood,
            &link,
            ResidualKind::Pearson,
        )
        .expect("a Pearson residual");
        assert!(residual[0] < -1.0e6, "{link:?} {eta}: {}", residual[0]);
    }
}
