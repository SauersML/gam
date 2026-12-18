//! What a cohort may hold, the nodes it is expanded into, and the formulas read on them.

use super::*;
use crate::cohort::design_rows;
use crate::family::covariate_specs_from_formulas;
use crate::formula::covariate_spec_from_formula;
use gam_terms::FitNotes;

/// Quadrature nodes integrate the exposure of every mark still at risk, events get nodes of their
/// own at the left limit of the covariates, and no event time enters a design row.
#[test]
fn node_expansion_integrates_exposure_and_places_events() {
    let events = vec![Event { time: 2.5, mark: 1 }, Event { time: 2.5, mark: 0 }, Event { time: 4.0, mark: 2 }];
    // A covariate change at the instant of the event: the event node sees the left limit, the
    // quadrature after it the new row.
    let segments = [(0.0, 0), (2.5, 2), (3.0, 1)].map(|(start, row)| CovariateSegment { start, row }).to_vec();
    let history = SubjectHistory { entry: 1.0, segments, ..person(0, 0, 4.0, events) };
    let kinds = [MarkKind::Recurrent, MarkKind::Once, MarkKind::Terminal];
    let cohort = cohort_of(&kinds, array![[1.0], [2.0], [3.0]], vec![history]);
    let nodes = expand_nodes(&cohort, 5, 0).expect("nodes");
    let s = &nodes.subjects[0];
    assert_near("the weights", s.weights.iter().sum(), 3.0, 1e-12);
    // The once-only mark leaves the risk set after 2.5.
    for (mark, exposure) in [(0, 3.0), (1, 1.5), (2, 3.0)] {
        assert_near(format_args!("the exposure of mark {mark}"), s.exposures.column(mark).sum(), exposure, 1e-12);
    }
    let at_event = s.times.iter().position(|&t| t == 2.5).expect("an event node");
    assert_eq!(s.counts.row(at_event).to_vec(), [1.0, 1.0, 0.0]);
    assert_eq!((s.weights[at_event], s.covariate_rows[at_event]), (0.0, 0));
    assert_eq!((s.times[s.len() - 1], s.counts[[s.len() - 1, 2]]), (4.0, 1.0));
    assert!(s.gaps.iter().all(|&gap| gap > 0.0));
    for (n, &t) in s.times.iter().enumerate().filter(|(n, _)| *n != at_event) {
        let row = if t >= 3.0 { 1 } else if t > 2.5 { 2 } else { 0 };
        assert_eq!(s.covariate_rows[n], row, "node at {t}");
        assert_eq!(nodes.node_data.row(n).to_vec(), [cohort.covariates[[row, 0]], t]);
    }
    // A refinement halves every cell: twice the quadrature nodes, the same weight and events.
    let refined = &expand_nodes(&cohort, 5, 1).expect("refined nodes").subjects[0];
    let quadrature_nodes = |s: &SubjectNodes| s.weights.iter().filter(|w| **w > 0.0).count();
    assert_eq!(quadrature_nodes(refined), 2 * quadrature_nodes(s));
    assert_near("the refined weights", refined.weights.iter().sum(), 3.0, 1e-12);
    assert_eq!(refined.counts.sum(), s.counts.sum());
    // Entry, exit, the changes of the covariate and three cells of five nodes. The same person
    // without events has the same rows, so no basis can be shaped by where the events fell.
    let rows = design_rows(&cohort, 5).expect("design rows");
    let times = rows.column(1).to_vec();
    let ends = [1.0, 2.5, 3.0, 4.0];
    assert!([1.0, 3.0, 4.0].iter().all(|t| times.contains(t)));
    assert_eq!(times.iter().filter(|t| !ends.contains(t)).count(), 15);
    let mut event_free = cohort.clone();
    event_free.subjects[0].events.clear();
    assert_eq!(rows, design_rows(&event_free, 5).expect("design rows"), "an event time entered a basis");
}

#[test]
fn validation_rejects_ill_formed_cohorts() {
    let base = EventHistoryCohort {
        mark_names: vec!["relapse".to_string(), "death".to_string()],
        mark_kinds: vec![MarkKind::Recurrent, MarkKind::Terminal],
        covariate_names: vec!["x".to_string(), "arm".to_string()],
        covariate_levels: vec![Vec::new(), vec!["control".to_string(), "treated".to_string()]],
        covariates: array![[0.3, 0.0], [-0.1, 1.0]],
        subjects: vec![person(0, 0, 5.0, vec![Event { time: 2.0, mark: 0 }])],
    };
    base.clone().validate().expect("the base cohort is valid");
    let event = |c: &mut EventHistoryCohort, time: f64, mark: usize| c.subjects[0].events.push(Event { time, mark });
    let segment = |c: &mut EventHistoryCohort, start: f64| c.subjects[0].segments.push(CovariateSegment { start, row: 1 });
    let cases: [(&str, &dyn Fn(&mut EventHistoryCohort)); 11] = [
        ("duplicate subject identifier", &|c| c.subjects.push(c.subjects[0].clone())),
        ("two covariate segments starting at", &|c| segment(c, 0.0)),
        ("outside (entry, exit)", &|c| segment(c, 7.0)),
        ("must end follow-up", &|c| event(c, 3.0, 1)),
        // One mark firing twice breaks that mark's own rule, two different terminal marks firing
        // once each the rule about the end of follow-up.
        ("can fire at most once", &|c| {
            event(c, 3.0, 1);
            event(c, 5.0, 1);
        }),
        ("terminal events", &|c| {
            c.mark_kinds[0] = MarkKind::Terminal;
            event(c, 3.0, 1);
        }),
        ("can fire at most once", &|c| {
            c.mark_kinds[0] = MarkKind::Once;
            event(c, 3.0, 0);
        }),
        ("categorical covariate", &|c| c.covariates[[0, 1]] = 2.0),
        ("categorical covariate", &|c| c.covariates[[0, 1]] = 0.5),
        ("duplicate mark name", &|c| c.mark_names[1] = "relapse".to_string()),
        ("mark kinds", &|c| c.mark_kinds.truncate(1)),
    ];
    for (needle, spoil) in cases {
        let mut cohort = base.clone();
        spoil(&mut cohort);
        let error = cohort.validate().err().unwrap_or_else(|| panic!("no error about {needle:?}")).to_string();
        assert!(error.contains(needle), "{error} lacks {needle:?}");
    }
    let mut died = base;
    event(&mut died, 5.0, 1);
    died.validate().expect("a terminal event at exit ends follow-up");
    assert!(died.subjects[0].terminal_event(&died.mark_kinds).is_some());
}

/// A formula reads the covariates and `time` by name. The log-intensity's solver reads no
/// inequality, so a constrained term is refused, not fitted free.
#[test]
fn a_formula_resolves_against_the_node_columns() {
    let cohort = competing_risks(7);
    let rows = design_rows(&cohort, 3).expect("rows");
    let mut notes = FitNotes::default();
    let spec = covariate_spec_from_formula("x + s(time)", rows.view(), &cohort, &mut notes).expect("spec");
    assert_eq!((spec.linear_terms.len(), spec.smooth_terms.len()), (1, 1));
    assert_eq!(spec.linear_terms[0].feature_cols, [0]);
    assert!(notes.advisories.is_empty(), "a formula the data supports is built as written: {notes:?}");
    let constrained = "does not support constrained terms";
    for (formula, reason) in [
        ("nope", "nope"),
        ("nonnegative(x)", constrained),
        ("bounded(x, min=0, max=1)", constrained),
        ("s(time, shape=convex)", constrained),
    ] {
        let error = covariate_spec_from_formula(formula, rows.view(), &cohort, &mut FitNotes::default())
            .err()
            .unwrap_or_else(|| panic!("{formula} was accepted"));
        assert!(error.to_string().contains(reason), "{formula}: {error}");
    }
}

/// A formula the term builder cannot build as written — here a cubic regression smooth asking for
/// k=10 on a covariate with five distinct values, which caps it to k=5 — reaches the fit's notes
/// (#4002), and with one formula per mark the note names the mark it belongs to.
#[test]
fn a_basis_built_differently_from_its_formula_is_recorded_per_mark_4002() {
    let cohort = competing_risks(7);
    let mut rows = design_rows(&cohort, 3).expect("rows");
    rows.column_mut(0).iter_mut().enumerate().for_each(|(i, x)| *x = (i % 5) as f64);
    let formula = r#"s(x, bs="cr", k=10)"#;
    let (_, shared) = covariate_specs_from_formulas(&cohort, &[formula], rows.view()).expect("one shared formula");
    assert_eq!(shared.advisories.len(), 1, "{shared:?}");
    let note = &shared.advisories[0];
    assert!(note.contains("cubic regression spline reduced from k=10 to k=5") && !note.starts_with("mark"), "{note}");
    let (specs, per_mark) =
        covariate_specs_from_formulas(&cohort, &[formula, "1", "x"], rows.view()).expect("one formula per mark");
    assert_eq!(specs.len(), 3);
    assert_eq!(per_mark.advisories, [format!("mark {:?}: {note}", cohort.mark_names[0])]);
}
