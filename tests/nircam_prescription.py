"""A small synthetic NIRCam channel: pupil, mask, stop, surfaces."""

import jax.numpy as jnp
import numpy as np
from physicaloptix.elements import BandLimitedRoundMask

from instrumentarium import NIRCamInputs
from instrumentarium.nircam import mask_region

DIAMETER_M = 6.5
NPUP = 32
SCALE = 0.0624
CORE_SIGMA = 7.015586669815619 / 0.6  # the second zero of J1, over 0.6


def _coords():
    return (np.arange(NPUP) - (NPUP - 1) / 2) / NPUP


def _pupil():
    x = _coords()
    xx, yy = np.meshgrid(x, x)
    amp = ((xx**2 + yy**2) <= 0.25).astype(float)
    amp[(np.abs(xx) < 0.04) & (yy > 0)] = 0.0
    amp[(xx > 0.1) & (yy < -0.1) & (amp > 0)] = 0.5
    return amp


def _ote_opd():
    xx, yy = np.meshgrid(_coords(), _coords())
    return 300.0 * yy + 500.0 * xx * yy + 800.0 * xx**3


def _lyot():
    xx, yy = np.meshgrid(_coords(), _coords())
    lyot = ((xx**2 + yy**2) <= 0.42**2).astype(float)
    lyot[(xx > 0.3) & (np.abs(yy) < 0.05)] = 0.0
    return lyot


def _si_cube():
    xx, yy = np.meshgrid(_coords(), _coords())
    base = 400.0 * xx**2 - 250.0 * xx * yy + 600.0 * yy**3
    return np.stack([base, 0.7 * base[::-1, :] + 30.0 * xx])


def _support():
    _, yy = np.meshgrid(_coords(), _coords())
    support = np.ones((NPUP, NPUP))
    support[(yy < -0.25) & (yy > -0.35)] = 0.0
    return support


def _inputs():
    mask = BandLimitedRoundMask(
        sigma_per_arcsec=CORE_SIGMA, regions=(mask_region(0.1, 0.5, 0.2, None, 0.3),)
    )
    return NIRCamInputs(
        pupil_amplitude=jnp.asarray(_pupil()),
        pupil_diameter_m=DIAMETER_M,
        v3_idl_y_angle_deg=0.0,
        ote_opd_nm=jnp.asarray(_ote_opd()),
        focal_mask=mask,
        lyot_amplitude=jnp.asarray(_lyot()),
        si_support=jnp.asarray(_support()),
    )
