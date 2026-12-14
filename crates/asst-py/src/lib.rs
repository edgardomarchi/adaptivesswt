/// Native core of adaptivesswt, implemented in Rust.
#[pyo3::pymodule]
mod _core {
    use pyo3::prelude::*;

    /// Fourier transform of the cmorB-C mother wavelet at frequency `f`.
    #[pyfunction]
    fn morlet_psi_hat(f: f64, wbw: f64, wcf: f64) -> f64 {
        fdcwt::morlet_psi_hat(f, wbw, wcf)
    }
}
