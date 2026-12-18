/// Select the span containing `value`: span `i` is `(b_i, b_{i+1}]`, except the
/// first, which is closed `[b_0, b_1]`. An interior breakpoint therefore belongs
/// to the span on its LEFT. The anchored deviation runtimes evaluate a C² cubic
/// basis, so value, first and second derivative agree on both sides of a
/// breakpoint and only the span-local third derivative depends on this choice.
/// Values outside the band select the nearest end span.
///
/// The caller must supply finite, strictly increasing breakpoints. Runtime
/// construction validates that invariant once; lookup remains logarithmic.
pub fn span_index_for_breakpoints(
    breakpoints: &[f64],
    value: f64,
    label: &str,
) -> Result<usize, String> {
    if !value.is_finite() {
        return Err(format!("{label} requires finite value, got {value}"));
    }
    if breakpoints.len() < 2 {
        return Err(format!("{label} requires at least two breakpoints"));
    }
    let last_idx = breakpoints.len() - 1;
    if value <= breakpoints[0] {
        return Ok(0);
    }
    if value >= breakpoints[last_idx] {
        return Ok(last_idx - 1);
    }
    // `breakpoints[0] < value < breakpoints[last_idx]`, so the first breakpoint
    // at or above `value` has an index in `1..=last_idx`.
    Ok(breakpoints.partition_point(|point| *point < value) - 1)
}

#[cfg(test)]
mod tests {
    use super::span_index_for_breakpoints;

    #[test]
    fn binary_span_search_agrees_with_interval_membership_at_adjacent_floats() {
        let breakpoints = [-f64::MAX, -1.0, -f64::MIN_POSITIVE, 0.0,
            f64::MIN_POSITIVE, 1.0, f64::MAX];
        for point in breakpoints {
            for value in [point.next_down(), point, point.next_up()] {
                if !value.is_finite() { continue; }
                let expected = breakpoints.windows(2).enumerate()
                    .find(|(index, endpoints)| value <= endpoints[1] &&
                        (*index == 0 || value > endpoints[0]))
                    .map(|(index, _)| index).expect("finite value inside endpoint extremes");
                assert_eq!(span_index_for_breakpoints(&breakpoints, value, "oracle").unwrap(), expected,
                    "point={point:e}, value={value:e}");
            }
        }
        assert_eq!(span_index_for_breakpoints(&breakpoints, -0.0, "signed zero").unwrap(), 2);
    }

    #[test]
    fn a_value_outside_the_band_selects_the_nearest_end_span() {
        for (value, span) in [(-5.0, 0), (99.0, 1)] {
            assert_eq!(span_index_for_breakpoints(&[0.0, 1.0, 2.0], value, "t").unwrap(), span);
        }
    }

    #[test]
    fn a_non_finite_value_or_a_missing_span_is_refused_by_name() {
        for (breakpoints, value) in [
            (&[0.0, 1.0, 2.0][..], f64::NAN),
            (&[0.0, 1.0, 2.0], f64::INFINITY),
            (&[0.0, 1.0, 2.0], f64::NEG_INFINITY),
            (&[], 0.5),
            (&[1.0], 0.5),
        ] {
            let error = span_index_for_breakpoints(breakpoints, value, "my_var").unwrap_err();
            assert!(error.contains("my_var"), "{error}");
        }
    }
}
