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

/// Index of the frequency bin that contains `freq`, or `None` if it is outside
/// the grid. Bin `i` is `(borders[i], borders[i + 1]]`: it does not include its
/// lower border. `borders` must be sorted in increasing order.
pub fn find_bin(freq: f64, borders: &[f64]) -> Option<usize> {
    let num_lower_borders = borders.partition_point(|&b| b < freq);
    if num_lower_borders == 0 || num_lower_borders == borders.len() {
        None
    } else {
        Some(num_lower_borders - 1)
    }
}

/// Adds one row of the CWT (one scale), multiplied by `weight`, to `sst`: each
/// sample goes to the bin that contains its frequency, at the same time. `sst`
/// is row-major, with one row per bin.
///
/// # Panics
///
/// If `freqs` or `sst` do not have the expected length.
pub fn scatter_row(
    row: &[Complex64],
    freqs: &[f64],
    weight: f64,
    borders: &[f64],
    sst: &mut [Complex64],
) {
    let num_bins = borders.len() - 1;
    let num_samples = row.len();
    assert_eq!(
        num_samples,
        freqs.len(),
        "'row' and 'freqs' must have the same length"
    );
    assert_eq!(
        sst.len(),
        num_bins * num_samples,
        "'sst' must have 'bins * samples' elements"
    );
    for (t, (&sample, &freq)) in row.iter().zip(freqs.iter()).enumerate() {
        if let Some(bin) = find_bin(freq, borders) {
            let idx = bin * num_samples + t;
            sst[idx] += sample * weight
        }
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

    #[test]
    fn finds_the_bin_of_a_frequency() {
        // Three bins: (10, 20], (20, 40] and (40, 50].
        let borders = [10.0, 20.0, 40.0, 50.0];
        assert_eq!(find_bin(15.0, &borders), Some(0));
        assert_eq!(find_bin(30.0, &borders), Some(1));
        assert_eq!(find_bin(45.0, &borders), Some(2));
    }

    #[test]
    fn bins_include_only_their_upper_border() {
        let borders = [10.0, 20.0, 40.0, 50.0];
        assert_eq!(find_bin(10.0, &borders), None);
        assert_eq!(find_bin(20.0, &borders), Some(0));
        assert_eq!(find_bin(40.0, &borders), Some(1));
        assert_eq!(find_bin(50.0, &borders), Some(2));
    }

    #[test]
    fn frequencies_outside_the_grid_have_no_bin() {
        let borders = [10.0, 20.0, 40.0, 50.0];
        for freq in [-30.0, 0.0, 9.9, 50.1] {
            assert_eq!(find_bin(freq, &borders), None, "freq = {freq}");
        }
    }

    #[test]
    fn discarded_samples_have_no_bin() {
        // The lowest border saturates at 0 when the first bin is wide.
        assert_eq!(find_bin(0.0, &[0.0, 5.0, 10.0]), None);
        assert_eq!(find_bin(1.0, &[0.0, 5.0, 10.0]), Some(0));
    }

    #[test]
    fn scatters_each_sample_into_its_bin() {
        // Two bins, (10, 20] and (20, 40], and three samples.
        let borders = [10.0, 20.0, 40.0];
        let row = [1.0, 2.0, 3.0].map(|re| Complex64::new(re, 1.0));
        let freqs = [30.0, 15.0, 0.0]; // bin 1, bin 0, discarded
        let mut sst = [Complex64::ZERO; 6];
        scatter_row(&row, &freqs, 10.0, &borders, &mut sst);
        let zero = Complex64::ZERO;
        let expected = [
            [zero, Complex64::new(20.0, 10.0), zero], // bin 0
            [Complex64::new(10.0, 10.0), zero, zero], // bin 1
        ];
        assert_eq!(sst, expected.concat()[..]);
    }

    #[test]
    fn scattering_accumulates_over_rows() {
        // Two scales whose samples fall into the same bin at the same time.
        let borders = [10.0, 20.0];
        let mut sst = [Complex64::ZERO];
        scatter_row(
            &[Complex64::new(1.0, 0.0)],
            &[12.0],
            2.0,
            &borders,
            &mut sst,
        );
        scatter_row(
            &[Complex64::new(0.0, 1.0)],
            &[18.0],
            3.0,
            &borders,
            &mut sst,
        );
        assert_eq!(sst, [Complex64::new(2.0, 3.0)]);
    }

    #[test]
    #[should_panic(expected = "bins * samples")]
    fn scattering_rejects_a_matrix_of_another_size() {
        let row = [Complex64::ONE; 3];
        let mut sst = [Complex64::ZERO; 5]; // 2 bins * 3 samples = 6
        scatter_row(&row, &[15.0; 3], 1.0, &[10.0, 20.0, 40.0], &mut sst);
    }
}
