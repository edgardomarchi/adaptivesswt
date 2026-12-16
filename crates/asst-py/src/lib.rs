/// Native core of adaptivesswt, implemented in Rust.
#[pyo3::pymodule]
mod _core {
    use numpy::ndarray::Array2;
    use numpy::{Complex64, IntoPyArray, PyArray1, PyArray2, PyReadonlyArray1};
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

    /// Analytic CWT (cmorB-C), shape (len(scales), len(signal)).
    #[pyfunction]
    fn cwt<'py>(
        py: Python<'py>,
        signal: PyReadonlyArray1<'py, Complex64>,
        scales: PyReadonlyArray1<'py, f64>,
        wbw: f64,
        wcf: f64,
        bounds: (f64, f64),
    ) -> PyResult<Bound<'py, PyArray2<Complex64>>> {
        let x = signal.as_slice()?;
        let a = scales.as_slice()?;
        let w = fdcwt::cwt(x, a, wbw, wcf, bounds);
        let w = Array2::from_shape_vec((a.len(), x.len()), w).expect("cwt returns K*N values");
        Ok(w.into_pyarray(py))
    }
}
