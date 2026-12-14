use std::f64::consts::PI;

/// Fourier transform of the complex Morlet mother wavelet `cmorB-C`:
/// `psi_hat(f) = exp(-pi^2 * B * (f - C)^2)`, with `B = time_spread` and
/// `C = center_freq`. `B = 2 * sigma_t^2`, where `sigma_t` is the standard
/// deviation of the Gaussian envelope in time (PyWavelets calls it
/// "bandwidth", but a larger `B` gives a narrower band). Real-valued, with a
/// peak of 1 at `f = C`.
pub fn morlet_psi_hat(f: f64, time_spread: f64, center_freq: f64) -> f64 {
    let arg = -(PI * PI) * time_spread * ((f - center_freq) * (f - center_freq));
    arg.exp()
}

/// Sample frequencies of an `n`-point DFT, in cycles per sample. Same values
/// as `numpy.fft.fftfreq(n)`
pub fn fftfreq(n: usize) -> Vec<f64> {
    let val = 1.0 / n as f64;
    let half = (n / 2) as isize;
    let positive = (0..n.div_ceil(2) as isize).map(|k| k as f64);
    let negative = (-half..0).map(|k| k as f64);
    positive.chain(negative).map(|k| k * val).collect()
}

/// Frequency response of the Morlet wavelet dilated by `scale` (in samples)
/// at the normalized DFT frequencies `nu`: `morlet_psi_hat(scale * nu[k], ..)`.
pub fn morlet_filter(nu: &[f64], scale: f64, time_spread: f64, center_freq: f64) -> Vec<f64> {
    nu.iter()
        .map(|&f| morlet_psi_hat(f * scale, time_spread, center_freq))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn peak_is_one_at_center_frequency() {
        assert_eq!(morlet_psi_hat(1.0, 1.5, 1.0), 1.0);
    }

    #[test]
    fn symmetric_around_center() {
        let (b, c, df) = (1.5, 1.0, 0.123);
        assert_eq!(morlet_psi_hat(c + df, b, c), morlet_psi_hat(c - df, b, c));
    }

    #[test]
    fn decays_to_exp_minus_one() {
        // At |f - C| = 1 / (pi * sqrt(B)) the exponent is exactly -1.
        let (b, c) = (30.0_f64, 1.0);
        let f = c + 1.0 / (PI * b.sqrt());
        let err = (morlet_psi_hat(f, b, c) - (-1.0_f64).exp()).abs();
        assert!(err < (40.0 * f64::EPSILON), "error = {err:e}");
    }

    #[test]
    fn fftfreq_matches_numpy() {
        let v8 = 1.0 / 8.0;
        assert_eq!(
            fftfreq(8),
            vec![
                0.0,
                v8,
                2.0 * v8,
                3.0 * v8,
                -4.0 * v8,
                -3.0 * v8,
                -2.0 * v8,
                -v8
            ]
        );
        let v7 = 1.0 / 7.0;
        assert_eq!(
            fftfreq(7),
            vec![0.0, v7, 2.0 * v7, 3.0 * v7, -3.0 * v7, -2.0 * v7, -v7]
        );
    }

    #[test]
    fn filter_peaks_at_the_wavelet_center() {
        // scale * nu = 8 * (8 / 64) = 1 = C exactly at bin 8.
        let nu = fftfreq(64);
        let h = morlet_filter(&nu, 8.0, 1.5, 1.0);
        assert_eq!(h.len(), nu.len());
        assert_eq!(h[8], 1.0);
        let leak = morlet_psi_hat(0.0, 1.5, 1.0); // exp(-pi^2 B C^2) ~ 3.7e-7
        assert!(h[32..].iter().all(|&x| x < leak)); // negative bins
    }
}
