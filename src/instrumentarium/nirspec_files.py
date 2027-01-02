"""Open NIRSpec reference models for the IFU, G235H or G395H.

The science selection from 2023 July 24 in CRDS jwst_1584.pmap.
Open the basenames under https://jwst-crds.stsci.edu/unchecked_get/references/jwst/
with stdatamodels.jwst.datamodels.open. Record their hashes with the observation.
"""

from collections.abc import Mapping
from typing import Any

import numpy as np
from coronachrome import Chip, TraceGeometry
from coronachrome.places import fit_plane
from hwoutils.constants import arcsec2rad, deg2rad, m2nm, nm2m
from optixstuff.spectral import Band

# Filter and the versions of the disperser and fore optics per grating.
_GRATINGS = {"G235H": ("F170LP", 86, 70), "G395H": ("F290LP", 83, 65)}


def nirspec_files(grating: str = "G395H") -> dict[str, str]:
    """Return the eleven full-frame science reference basenames of a grating.

    G395H goes with F290LP and G235H with F170LP. Nine files serve both.
    """
    if grating not in _GRATINGS:
        raise ValueError(f"expected a grating of {sorted(_GRATINGS)}")
    _, disperser, fore = _GRATINGS[grating]
    codes = dict(
        camera=10,
        collimator=10,
        fpa=11,
        ifufore=15,
        ifupost=18,
        ifuslicer=19,
        ote=13,
        wavelengthrange=8,
        disperser=disperser,
        fore=fore,
        chromcorr=3,
    )
    return {k: f"jwst_nirspec_{k}_{v:04}.asdf" for k, v in codes.items()}


def _camera(models, detector):
    """Combine the focal plane and fifth-degree camera in each direction.

    jwst 3.0.0 detector_to_gwa passes zero-based pixels directly to fpa.
    """
    fpa = getattr(models["fpa"], detector.lower() + "_model")
    camera = models["camera"].model
    grid = np.linspace(0, 2047, 10)
    x, y = (a.ravel() for a in np.meshgrid(grid, grid))
    sign = 1 if detector == "NRS1" else -1
    zero = 0 if sign == 1 else 2047
    a, b = camera(*fpa(zero + sign * x, zero + sign * y))
    xp, yp = fpa.inverse(*camera.inverse(a, b))
    return np.stack(
        [
            fit_plane(x, y, (a, b), 5),
            fit_plane(a, b, (zero + sign * xp, zero + sign * yp), 5),
        ]
    )


def _incident(models, apertures_m, band_m):
    """Map normalized slit coordinates to tangents before the wheel rotation."""
    grid = np.linspace(-0.55, 0.55, 7)
    u, v = (a.ravel() for a in np.meshgrid(grid, grid))
    collimate = models["collimator"].model.inverse
    terms = []
    for i, (x, y, width, height) in enumerate(apertures_m):
        post = getattr(models["ifupost"], f"slice_{i}")
        a, b = post.linear(*models["ifuslicer"].model(x + width * u, y + height * v))
        p = post.xpoly(a, b)
        q = post.ypoly(a, b)
        dx = post.xpoly_distortion(a, b)
        dy = post.ypoly_distortion(a, b)
        # The pipeline inverts the transverse angle at midband. The
        # chromatic exit correction over a half band costs less than
        # 0.005 pixel here. Keep the mixed term but drop u squared.
        wave = band_m.mean()
        fit = fit_plane(u, v, collimate(p + wave * dx, q + wave * dy), 2)
        terms.append(fit[[0, 3, 1, 4, 2]])
    return np.array(terms)


def _sky_map(models, apertures_m, band_m):
    """Keep the common chromatic shift separate from spatial distortion.

    Fit the two reference directions independently at midband. The
    inverse telescope and fore models have their own measured coefficients.
    """
    slicer = models["ifuslicer"].model
    entrance = models["ifufore"].model
    fore = models["fore"].model
    ote = models["ote"].model
    chrom = models["chromcorr"].model
    mid = band_m.mean()
    half = 0.5 * np.ptp(band_m)

    def direction(x, y, wave):
        a, b = entrance(*slicer(x, y), wave)
        p, q = fore(a, b, wave)
        p, q, _ = chrom(p, q, wave)
        return ote(p, q)

    t = np.polynomial.chebyshev.chebpts1(17)
    drift = np.polynomial.polynomial.polyfit(
        t, np.column_stack(direction(t * 0, t * 0, mid + half * t)), 6
    )
    centers = apertures_m[:, :2]
    extent = np.max(abs(centers) + apertures_m[:, 2:] / 2, axis=0)
    grid = np.linspace(-1, 1, 9)
    x, y = (a.ravel() for a in np.meshgrid(grid * extent[0], grid * extent[1]))
    wave = np.full_like(x, mid)
    p, q = direction(x, y, wave)
    a, b = ote.inverse(p, q)
    a, b = chrom.inverse(a, b, wave)[:2]
    a, b = fore.inverse(a, b, wave)
    xp, yp = slicer.inverse(*entrance.inverse(a, b, wave))
    p = p - drift[0, 0]
    q = q - drift[0, 1]
    return np.stack([fit_plane(x, y, (p, q), 3), fit_plane(p, q, (xp, yp), 3)]), drift


def read_nirspec_geometry(
    files: Mapping[str, Any],
    grating_width_m: tuple[float, float] = (16.6, 7.9),
    *,
    grating: str = "G395H",
    band: Band | None = None,
    gwa_tilts: tuple[float, float] | None = None,
) -> TraceGeometry:
    """Fit both chips from open models keyed by basename.

    Give a ``band`` to draw only part of the grating's range. The sampling
    then serves its blue end and not that of the grating. The angles and the
    sky reference are fitted at its middle, so two gratings read over one band
    share their source offsets.

    Pass the exposure's (GWA_XTIL, GWA_YTIL) as ``gwa_tilts`` to correct the
    grating angles. Omit the pair for the reference position.
    """
    models = {key: files[name] for key, name in nirspec_files(grating).items()}
    blocking = _GRATINGS[grating][0]
    d = models["disperser"]
    if (
        d.meta.instrument.grating != grating
        or models["fore"].meta.instrument.filter != blocking
    ):
        raise ValueError(f"expected {grating} and {blocking}")
    wheel = np.array([d.theta_x, d.theta_y, d.theta_z, d.tilt_y]) * deg2rad
    if gwa_tilts is not None:
        readings = np.asarray(gwa_tilts, dtype=float)
        if readings.shape != (2,) or not np.isfinite(readings).all():
            raise ValueError("expected two finite grating wheel readings")
        # jwst.assign_wcs.nirspec.correct_tilt: the sensors measure the
        # reflected beam, with Y sensitive to rotation about X and vice versa.
        for axis, sensor in enumerate((d.gwa_tilty, d.gwa_tiltx)):
            angle = sensor.tilt_model
            change = angle(readings[1 - axis]) - angle(sensor.zeroreadings[0])
            wheel[axis] += 0.5 * change * arcsec2rad
    ranges = models["wavelengthrange"]
    k = ranges.waverange_selector.index(f"{blocking}_{grating}")
    full = Band(*(np.asarray(ranges.wavelengthrange[k], dtype=np.float64) * m2nm))
    band = full if band is None else band
    if not full.low_nm <= band.low_nm < band.high_nm <= full.high_nm:
        raise ValueError(
            f"{grating} is calibrated from {full.low_nm} nm to {full.high_nm}"
        )
    band_m = np.array([band.low_nm, band.high_nm]) * nm2m
    table = models["ifuslicer"].data
    if not np.array_equal(table["NO"], np.arange(30)):
        raise ValueError("expected 30 ordered IFU slices")
    apertures = np.column_stack(
        [table[key] for key in ("XC", "YC", "SIZEX", "SIZEY")]
    ).astype(np.float64)
    direction, drift = _sky_map(models, apertures, band_m)
    chips = (
        Chip(_camera(models, "NRS1"), 0.1, (2048, 2048)),
        Chip(_camera(models, "NRS2"), 0.1, (2048, 2048)),
    )
    return TraceGeometry(
        apertures,
        band,
        wheel,
        _incident(models, apertures, band_m),
        direction,
        drift,
        d.groovedensity * nm2m,
        int(ranges.order[k]),
        grating_width_m,
        chips,
    )
