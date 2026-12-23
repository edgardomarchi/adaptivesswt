use num_complex::Complex64;
use std::f64::consts::PI;

/// Instantaneous frequency in Hz at one CWT sample, from the phase advance to
/// the next sample of the same scale. Returns 0 (discarded sample) when
/// `|current| <= threshold`.
pub fn inst_freq(current: Complex64, next: Complex64, threshold: f64, ts: f64) -> f64 {
    if current.norm() <= threshold {
        return 0.0;
    }
    let phase_advance = (next * current.conj()).arg();
    phase_advance / (2.0 * PI * ts)
}

/// Instantaneous frequencies in Hz of one row of the CWT (one scale), written
/// to `freqs`. The last sample has no successor, so it is discarded (0).
///
/// # Panics
///
/// If `row` and `freqs` do not have the same length.
pub fn remap_row(row: &[Complex64], threshold: f64, ts: f64, freqs: &mut [f64]) {
    let n = row.len();
    assert_eq!(
        n,
        freqs.len(),
        "'row' and 'freqs' must have the same length"
    );
    for (pair, freq) in row.windows(2).zip(freqs.iter_mut()) {
        *freq = inst_freq(pair[0], pair[1], threshold, ts);
    }
    if let Some(last) = freqs.last_mut() {
        *last = 0.0;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Two consecutive samples of a tone of `freq` Hz sampled every `ts` s.
    fn tone_pair(freq: f64, ts: f64) -> (Complex64, Complex64) {
        let start = Complex64::from_polar(2.0, 0.7);
        let step = Complex64::from_polar(1.0, 2.0 * PI * freq * ts);
        (start, start * step)
    }

    #[test]
    fn recovers_the_frequency_of_a_tone() {
        let ts = 1e-3;
        for freq in [1.0, 27.3, 40.0, 499.0, -27.3] {
            let (current, next) = tone_pair(freq, ts);
            let err = (inst_freq(current, next, 0.1, ts) - freq).abs();
            assert!(err < 1e-10, "freq = {freq}, error = {err:e}");
        }
    }

    #[test]
    fn frequencies_above_nyquist_alias() {
        // fs = 1000 Hz: 600 Hz advances more than half a turn per sample.
        let (current, next) = tone_pair(600.0, 1e-3);
        let err = (inst_freq(current, next, 0.1, 1e-3) + 400.0).abs();
        assert!(err < 1e-10, "error = {err:e}");
    }

    #[test]
    fn discards_samples_at_or_below_the_threshold() {
        let current = Complex64::new(3.0, 4.0); // |current| = 5 exactly
        let next = Complex64::new(-4.0, 3.0); // a quarter turn later
        assert_eq!(inst_freq(current, next, 5.0, 1e-3), 0.0);
        assert!(inst_freq(current, next, 4.9, 1e-3) > 0.0);
    }

    /// `n` samples of a tone of `freq` Hz sampled every `ts` s.
    fn tone(freq: f64, ts: f64, n: usize) -> Vec<Complex64> {
        (0..n)
            .map(|t| Complex64::from_polar(2.0, 2.0 * PI * freq * ts * t as f64))
            .collect()
    }

    #[test]
    fn remaps_every_sample_of_a_row() {
        let (ts, n) = (1e-3, 100);
        let row = tone(40.0, ts, n);
        let mut freqs = vec![0.0; n];
        remap_row(&row, 0.1, ts, &mut freqs);
        for (t, freq) in freqs[..n - 1].iter().enumerate() {
            assert!((freq - 40.0).abs() < 1e-9, "t = {t}, freq = {freq}");
        }
    }

    #[test]
    fn last_sample_is_discarded() {
        // The buffer starts with garbage: every position must be written.
        let mut freqs = vec![f64::NAN; 8];
        remap_row(&tone(40.0, 1e-3, 8), 0.1, 1e-3, &mut freqs);
        assert_eq!(freqs[7], 0.0);
        assert!(freqs.iter().all(|f| f.is_finite()));
    }

    #[test]
    fn remaps_short_rows() {
        remap_row(&[], 0.1, 1e-3, &mut []);
        let mut freqs = [f64::NAN];
        remap_row(&tone(40.0, 1e-3, 1), 0.1, 1e-3, &mut freqs);
        assert_eq!(freqs, [0.0]);
    }

    #[test]
    #[should_panic(expected = "same length")]
    fn rejects_buffers_of_another_length() {
        remap_row(&tone(40.0, 1e-3, 8), 0.1, 1e-3, &mut [0.0; 7]);
    }
}
