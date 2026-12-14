/// Native core of adaptivesswt, implemented in Rust.
#[pyo3::pymodule]
mod _core {
    use numpy::{IntoPyArray, PyArray1, PyReadonlyArray1};
    use pyo3::{PyResult, prelude::*, pyfunction};

    /// Fourier transform of the cmorB-C mother wavelet at frequency `f`.
    #[pyfunction]
    fn morlet_psi_hat(f: f64, wbw: f64, wcf: f64) -> f64 {
        fdcwt::morlet_psi_hat(f, wbw, wcf)
    }

    /// Frequency response of the cmorB-C wavelet dilated by `scale` at `nu`.
    #[pyfunction]
    fn morlet_filter<'py>(
        py: Python<'py>,
        nu: PyReadonlyArray1<'py, f64>,
        scale: f64,
        wbw: f64,
        wcf: f64,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let nu = nu.as_slice()?;
        let h = fdcwt::morlet_filter(nu, scale, wbw, wcf);
        Ok(h.into_pyarray(py))
    }
}
