//! How sensitive the eye is to a contrast, from the table in [`csf_lut`](super::csf_lut).

use super::csf_lut::{FREQUENCY, LOG_SENSITIVITY, LUMINANCE};

/// Corrects the sensitivity of the table, in dB.
const CORRECTION: f64 = -0.2797423303127289;

/// The sensitivity of each channel at one spatial frequency.
#[derive(Debug, Clone)]
pub(super) struct Sensitivity {
    /// `log10` of the sensitivity of each channel at each luminance of the table.
    log: [[f64; LUMINANCE.len()]; 3],
}

impl Sensitivity {
    /// For patterns of `frequency` cycles per degree.
    ///
    /// Outside the table, the nearest two columns are extended in a straight line, as the
    /// original does.
    pub(super) fn at(frequency: f64) -> Self {
        let above = FREQUENCY
            .binary_search_by(|f| f.total_cmp(&frequency))
            .unwrap_or_else(|above| above);
        let left = above.clamp(1, FREQUENCY.len() - 1) - 1;
        let [from, to] = [FREQUENCY[left], FREQUENCY[left + 1]].map(f64::log10);
        let share = (frequency.log10() - from) / (to - from);
        Self {
            log: LOG_SENSITIVITY
                .each_ref()
                .map(|channel| channel.map(|row| row[left] + share * (row[left + 1] - row[left]))),
        }
    }

    /// The sensitivity of each channel on a background of `luminance` cd/m². Outside the
    /// table it is that of the nearest luminance.
    pub(super) fn of(&self, luminance: f64) -> [f64; 3] {
        let last = LUMINANCE.len() - 1;
        let [from, to] = [LUMINANCE[0], LUMINANCE[last]].map(f64::log10);
        let position = (luminance.log10() - from) / (to - from) * last as f64;
        let position = position.clamp(0.0, last as f64);
        let below = position as usize;
        let share = position.fract();
        self.log.each_ref().map(|log| {
            let value = log[below] * (1.0 - share) + log[(below + 1).min(last)] * share;
            10_f64.powf(value + CORRECTION / 20.0)
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every value of the table counts, by its place. The sum is that of the values in
    /// `csf_lut_weber_fixed_size.json`, computed in Python.
    #[test]
    fn the_table_is_that_of_the_original() {
        let values = LOG_SENSITIVITY.iter().flatten().flatten();
        let sum: f64 = (1..).zip(values).map(|(i, v)| f64::from(i) * v).sum();
        assert!((sum - 6151648.409964282).abs() < 1e-6, "{sum}");
    }
}
