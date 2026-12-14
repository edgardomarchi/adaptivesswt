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
}
