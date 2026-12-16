#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import logging
from dataclasses import dataclass, fields
from multiprocessing import cpu_count
from typing import Literal, Optional, Tuple, Union

import numpy as np
from pywt import (
    ContinuousWavelet,  # type: ignore # Pylance seems to fail finding ContinuousWavelet within pywt
    integrate_wavelet,
)

logger = logging.getLogger(__name__)


@dataclass(init=True)
class Configuration:
    """SST Configuration helper class

    This dataclass contains as attributes all the parameters needed to correctly
    configure the SST function. It has common parameters by default.
    It also provides an `asdict()` method to pass those parameters as **kwargs

    Returns
    -------
    Configuration object
        Configuration object with attributes to use as parameters to SST

    Example
    -------
    >>> import adaptivesswt as asswt
    >>> config = asswt.Configuration(min_freq=1, max_freq=10, num_freqs= 20, ts=(1/40))
    >>> ...
    >>> sst, cwt, freqs, wab, tail = asswt.sswt(signal, **config.asdict())

    """

    min_freq: float
    max_freq: float
    num_freqs: int
    ts: float = 1
    wcf: float = 1
    wbw: float = 1.5
    wavelet_bounds: Tuple[int, ...] = (-6, 6)
    threshold: float = 0.01
    num_processes: int = cpu_count()
    custom_scales: Union[np.ndarray, None] = None
    pad: int = 0
    plot_filters: bool = False
    wav: Optional[ContinuousWavelet] = None
    int_psi: Optional[np.ndarray] = None
    int_step: Optional[float] = None
    c_psi: complex = 1
    transform: Literal['sst', 'tsst', 'tfr', 'set'] = 'sst'
    cwt: Literal['analytic', 'analytic_numpy', 'pywt'] = 'analytic'

    def __post_init__(self):
        self.update()
        logger.debug('Configuration created: %s\n', self)

    def update(self):
        """Updates the secondary configuration parameters.

        This method needs to be called when the primary configuration parameters are changed.
        """
        self.wav = ContinuousWavelet(f'cmor{self.wbw}-{self.wcf}')
        self.wav.lower_bound, self.wav.upper_bound = self.wavelet_bounds  # type: ignore # Pylance seems to fail finding attributes within pywavelets
        self.int_psi, x = integrate_wavelet(self.wav)  # type: ignore # integrate wavelet always operates with a ContinuousWavelet object
        self.c_psi: complex = np.pi * np.conjugate(self.int_psi[np.argmin(np.abs(x))])  # type: ignore # Optional types will allways exist

    def asdict(self):
        """Returns the configuration as a dictionary.

        Returns
        -------
        dict
            Dictionary containing configuration parameters.
        """
        return dict((field.name, getattr(self, field.name)) for field in fields(self))


def main():
    """Main function for testing."""
    config = Configuration(min_freq=1, max_freq=10, num_freqs=10)
    print(config)
    print(config.wav)
    print(config.asdict())


if __name__ == '__main__':
    main()
