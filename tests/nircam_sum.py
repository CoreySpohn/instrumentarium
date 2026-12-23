"""One wavelength of the NIRCam relay as plain Fourier sums, with NumPy only.

The image of a point source, written out from meters, radians and nanometers, to
compare ``nircam_optics`` with. It shares no code with the optic: not the transforms,
not the grids, not the mask profile.
"""

import numpy as np
import scipy.special

ARCSEC_TO_RAD = np.pi / (180.0 * 3600.0)
NM_TO_M = 1e-9
J1_ZERO2 = 7.015586669815619  # the second zero of J1, where the profile is cut off


def _mask(x, y, sigma_per_arcsec, center, regions):
    """Amplitude of a round band-limited mask with boxes of constant amplitude."""
    xr, yr = np.broadcast_arrays(x - center[0], y - center[1])
    radius = np.hypot(xr, yr)
    s = np.clip(sigma_per_arcsec * radius, np.finfo(float).tiny, J1_ZERO2)
    out = np.where(radius == 0, 0.0, 1.0 - (2.0 * scipy.special.j1(s) / s) ** 2)
    for x_lo, x_hi, y_lo, y_hi, amplitude in regions:
        inside = np.ones(out.shape, bool)
        for value, low, high in ((xr, x_lo, x_hi), (yr, y_lo, y_hi)):
            if low is not None:
                inside &= value > low
            if high is not None:
                inside &= value < high
        out = np.where(inside, amplitude, out)
    return out


def _axis(count, step):
    """Sample centers about the optical axis."""
    return (np.arange(count) - (count - 1) / 2) * step


def image_per_arcsec2(
    pupil,
    diameter_m,
    wavelength_nm,
    source_arcsec,
    step_arcsec,
    samples,
    *,
    ote_opd_nm,
    mask_sigma_per_arcsec,
    mask_center_arcsec,
    mask_regions,
    mask_oversample,
    lyot,
    support,
    si_opd_nm,
):
    """Share of the source's light per arcsec^2 on a square grid about the axis.

    The pupil amplitude and the telescope's path are reflected in y by the relay, then
    meet the mask, the stop, the support and the instrument's path. The mask is sampled
    ``mask_oversample`` times per lambda/D over the whole band of the pupil samples.
    The light into the pupil is one.
    """
    count = pupil.shape[0]
    wavelength_m = wavelength_nm * NM_TO_M
    x_m = _axis(count, diameter_m / count)

    def transform(field, from_x, to_x, sign, cell):
        kernel = np.exp(sign * 2j * np.pi * np.outer(to_x, from_x) / wavelength_m)
        return kernel @ field @ kernel.T * cell

    def phasor(path_nm):
        return np.exp(2j * np.pi * path_nm * NM_TO_M / wavelength_m)

    sx, sy = np.asarray(source_arcsec) * ARCSEC_TO_RAD
    xx, yy = np.meshgrid(x_m, x_m)
    unit = pupil / np.sqrt(np.sum(pupil**2) / count**2)
    field = (unit * phasor(ote_opd_nm))[::-1] * phasor((sx * xx + sy * yy) / NM_TO_M)

    # Angles of the mask plane, in radians; their step is a part of lambda/D.
    theta = _axis(count * mask_oversample, wavelength_m / diameter_m / mask_oversample)
    focal = transform(field, x_m, theta, -1, 1 / count**2)
    at = theta / ARCSEC_TO_RAD
    focal *= _mask(
        at[None, :],
        at[:, None],
        mask_sigma_per_arcsec,
        mask_center_arcsec,
        mask_regions,
    )
    behind = transform(focal, theta, x_m, 1, 1 / mask_oversample**2)
    behind *= lyot * support * phasor(si_opd_nm)

    out = _axis(samples, step_arcsec * ARCSEC_TO_RAD)
    amplitude = transform(behind, x_m, out, -1, 1 / count**2)
    lod_arcsec = wavelength_m / diameter_m / ARCSEC_TO_RAD
    return np.abs(amplitude) ** 2 / lod_arcsec**2
