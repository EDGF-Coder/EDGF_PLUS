"""Radio energy model used by every layer."""
from __future__ import annotations

import numpy as np

from .config import RadioModel


def tx_energy(bits, distance, radio: RadioModel = RadioModel()):
    """Energy (J) to transmit ``bits`` over ``distance`` metres.

    E_Tx = k*E_elec + k*eps_fs*d^2   if d <  d0
         = k*E_elec + k*eps_mp*d^4   if d >= d0
    Works element-wise on NumPy arrays.
    """
    d = np.asarray(distance, dtype=float)
    amp = np.where(d < radio.d0, radio.eps_fs * d ** 2, radio.eps_mp * d ** 4)
    return np.asarray(bits, dtype=float) * (radio.e_elec + amp)


def rx_energy(bits, radio: RadioModel = RadioModel()):
    """Energy (J) to receive ``bits``: E_Rx = k*E_elec."""
    return np.asarray(bits, dtype=float) * radio.e_elec


def aggregation_energy(bits, radio: RadioModel = RadioModel()):
    """Energy (J) a cluster head spends aggregating ``bits``."""
    return np.asarray(bits, dtype=float) * radio.e_da
