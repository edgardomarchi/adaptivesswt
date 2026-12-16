"""Type stubs for the Rust extension module ``adaptivesswt._core``."""

import numpy as np
import numpy.typing as npt

def morlet_psi_hat(f: float, wbw: float, wcf: float) -> float: ...
def morlet_filter(
    nu: npt.NDArray[np.float64], scale: float, wbw: float, wcf: float
) -> npt.NDArray[np.float64]: ...
def cwt(
    signal: npt.NDArray[np.complex128],
    scales: npt.NDArray[np.float64],
    wbw: float,
    wcf: float,
    bounds: tuple[float, float],
) -> npt.NDArray[np.complex128]: ...
