//! The workspace's one owner of compensated scalar summation.

/// Kahan–Babuška (Neumaier) compensated sum.
#[derive(Debug, Default, Clone, Copy)]
pub struct CompensatedSum {
    sum: f64,
    correction: f64,
}

impl CompensatedSum {
    pub fn new() -> Self {
        Self::default()
    }

    /// Add `value` and move the exact rounding error of that addition into the correction. Unlike plain Kahan, the
    /// error is taken from whichever operand is smaller in magnitude, so an addend larger than the running sum does not
    /// lose the running sum's low-order bits.
    #[inline]
    pub fn add(&mut self, value: f64) {
        let combined = self.sum + value;
        if self.sum.abs() >= value.abs() {
            self.correction += (self.sum - combined) + value;
        } else {
            self.correction += (value - combined) + self.sum;
        }
        self.sum = combined;
    }

    /// The compensated total: the running sum with its accumulated rounding error folded back in.
    #[inline]
    pub fn value(self) -> f64 {
        self.sum + self.correction
    }
}

#[cfg(test)]
mod tests {
    use super::CompensatedSum;

    #[test]
    fn compensated_sum_keeps_the_running_sum_under_a_larger_addend() {
        // Plain Kahan returns 0 here: adding 1e100 to 1 rounds the running sum's 1 away and its compensation
        // term never sees it. Neumaier takes the error from the smaller operand and recovers the exact 2.
        let mut sum = CompensatedSum::new();
        for value in [1.0, 1e100, 1.0, -1e100] {
            sum.add(value);
        }
        assert_eq!(sum.value(), 2.0);
    }

    #[test]
    fn compensated_total_retains_final_cancellation_error() {
        let tiny = 2.0_f64.powi(-60);
        let mut total = CompensatedSum::default();
        for value in [1.0, tiny, -1.0] {
            total.add(value);
        }
        assert_eq!(total.value(), tiny);
    }

    #[test]
    fn copied_accumulator_keeps_compensation_and_reset_clears_it() {
        let mut total = CompensatedSum::default();
        total.add(2.0_f64.powi(60));
        total.add(1.0);
        let mut copied = total;
        copied.add(-2.0_f64.powi(60));
        assert_eq!(copied.value(), 1.0);
        total = CompensatedSum::default();
        total.add(3.0);
        assert_eq!(total.value(), 3.0);
        assert_eq!(copied.value(), 1.0);
    }
}
