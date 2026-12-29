"""Read the IFU optical model from open NIRSpec reference files.

A model is selected by exposure type, filter, grating and observation date
in CRDS. Download each basename from nirspec_files under
https://jwst-crds.stsci.edu/unchecked_get/references/jwst/ and open it
with stdatamodels.jwst.datamodels.open. Use only reference files.

The camera and sky fits are shared across slices. The tiny bundle
of incident rays at each slit admits a much lower order expansion than a
direct polynomial in detector position and wavelength.
"""

from collections.abc import Mapping
from typing import Any

import equinox as eqx
import numpy as np
from hwoutils.constants import deg2rad, m2nm, nm2m
from hwoutils.leaves import as_float64
from physicaloptix.coatings import sellmeier

__all__ = ["nirspec_files", "read_nirspec_geometry"]

# NRS_IFU science branch from 2023-07-24, CRDS jwst_1584.pmap.
# The earlier jwst_1321.pmap used 0015/0016 and had no chromcorr.
_COMMON = dict(
    camera=10,
    collimator=10,
    fpa=11,
    ifufore=15,
    ifupost=18,
    ifuslicer=19,
    ote=13,
    wavelengthrange=8,
)
_MODES = {
    "G395H": ("F290LP", 83, 65, 3),
    "G395M": ("F290LP", 84, 65, 3),
    "PRISM": ("CLEAR", 81, 68, 5),
    "G140H": ("F100LP", 82, 64, 2),
}
_LAST_PIXEL = 2047


def nirspec_files(grating: str, context: int = 1584) -> dict[str, str]:
    """Give the full-frame science files for the chosen CRDS build context.

    Use for dates from 2023 July 24. High and medium long-wave settings
    use F290LP, G140H uses F100LP, and the prism uses CLEAR.
    """
    if grating not in _MODES or context not in (1321, 1584):
        raise ValueError("unknown IFU grating or CRDS context")
    _, disperser, fore, chrom = _MODES[grating]
    codes = dict(_COMMON, disperser=disperser, fore=fore)
    if context == 1321:
        codes.update(ifupost=16, ifuslicer=15)
    else:
        codes.update(chromcorr=chrom)
    return {k: f"jwst_nirspec_{k}_{v:04}.asdf" for k, v in codes.items()}


def _surface(x, y, values, degree):
    """Compress a smooth two-output plane in ascending total degree.

    Normalize the columns before solving in host double precision. The
    inputs range from meters at the slicer to pixels at the detector.
    Within a degree the x exponent decreases, e.g. x*x, x*y, y*y.
    """
    columns = np.stack(
        [x ** (k - j) * y**j for k in range(degree + 1) for j in range(k + 1)], axis=1
    )
    scale = np.linalg.norm(columns, axis=0)
    fit, _, rank, _ = np.linalg.lstsq(
        columns / scale, np.column_stack(values), rcond=None
    )
    if rank != len(scale):
        raise ValueError("singular optical plane")
    return fit / scale[:, None]


def _camera(models, detector):
    """Combine the focal plane and fifth-degree camera in each direction."""
    fpa = getattr(models["fpa"], detector.lower() + "_model")
    camera = models["camera"].model
    grid = np.linspace(0, _LAST_PIXEL, 10)
    x, y = (a.ravel() for a in np.meshgrid(grid, grid))
    sign = 1 if detector == "NRS1" else -1
    zero = 0 if sign == 1 else _LAST_PIXEL
    a, b = camera(*fpa(zero + sign * x, zero + sign * y))
    xp, yp = fpa.inverse(*camera.inverse(a, b))
    return np.stack(
        [
            _surface(x, y, (a, b), 5),
            _surface(a, b, (zero + sign * xp, zero + sign * yp), 5),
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
        fit = _surface(u, v, collimate(p + wave * dx, q + wave * dy), 2)
        terms.append(fit[[0, 1, 2, 4, 5]])
    return np.array(terms)


def _field(models, apertures_m, band_m):
    """Keep the common chromatic shift separate from spatial distortion.

    Fit the two reference directions independently at midband. The
    inverse telescope and fore models have their own measured coefficients.
    """
    slicer = models["ifuslicer"].model
    entrance = models["ifufore"].model
    fore = models["fore"].model
    ote = models["ote"].model
    chrom = models["chromcorr"].model if "chromcorr" in models else None
    mid = band_m.mean()
    half = 0.5 * np.ptp(band_m)

    def field(x, y, wave):
        a, b = entrance(*slicer(x, y), wave)
        p, q = fore(a, b, wave)
        if chrom is not None:
            p, q, _ = chrom(p, q, wave)
        return ote(p, q)

    t = np.polynomial.chebyshev.chebpts1(17)
    drift = np.polynomial.polynomial.polyfit(
        t, np.column_stack(field(t * 0, t * 0, mid + half * t)), 6
    )
    centers = apertures_m[:, :2]
    extent = np.max(abs(centers) + apertures_m[:, 2:] / 2, axis=0)
    grid = np.linspace(-1, 1, 9)
    x, y = (a.ravel() for a in np.meshgrid(grid * extent[0], grid * extent[1]))
    wave = np.full_like(x, mid)
    p, q = field(x, y, wave)
    a, b = ote.inverse(p, q)
    if chrom is not None:
        a, b = chrom.inverse(a, b, wave)[:2]
    a, b = fore.inverse(a, b, wave)
    xp, yp = slicer.inverse(*entrance.inverse(a, b, wave))
    p = p - drift[0, 0]
    q = q - drift[0, 1]
    return np.stack([_surface(x, y, (p, q), 3), _surface(p, q, (xp, yp), 3)]), drift


def read_nirspec_geometry(
    files: Mapping[str, Any], grating: str, detector: str, *, context: int = 1584
) -> tuple[dict[str, Any], tuple[str, ...]]:
    """Read one calibrated chip and return geometry arguments and file names.

    Pass open stdatamodels JWST reference models keyed by *basename* from
    nirspec_files. The caller owns the files. Construct GratingGeometry
    with the returned keyword arguments in a float64 process. The model
    assumes full-frame zero-based science pixels, zero sensor corrections,
    and the cold Sellmeier law (35 K reference for the prism). No exposure,
    astrometric attitude or barycentric correction participates.

    A caller can vary the first two angles in radians on the resulting
    geometry. A raw wheel sensor reading needs its corresponding tilt
    polynomial, subtraction of the zero reading, half-angle factor and
    interchange of axes before use.
    """
    if detector not in ("NRS1", "NRS2") or (
        detector == "NRS2" and grating in ("PRISM", "G395M")
    ):
        raise ValueError(f"no IFU coverage for {grating} on {detector}")
    names = nirspec_files(grating, context)
    models = {key: files[name] for key, name in names.items()}
    d = models["disperser"]
    filt = _MODES[grating][0]
    if (
        d.meta.instrument.grating != grating
        or models["fore"].meta.instrument.filter != filt
    ):
        raise ValueError("wrong grating or filter in reference model")
    ranges = models["wavelengthrange"]
    k = ranges.waverange_selector.index(filt + "_" + grating)
    band = np.asarray(ranges.wavelengthrange[k], dtype=np.float64)
    table = models["ifuslicer"].data
    if not np.array_equal(table["NO"], np.arange(30)):
        raise ValueError("expected 30 ordered IFU slices")
    apertures = np.column_stack(
        [table[key] for key in ("XC", "YC", "SIZEX", "SIZEY")]
    ).astype(np.float64)
    field, drift = _field(models, apertures, band)
    args = dict(
        band_nm=band * m2nm,
        angles_rad=np.array([d.theta_x, d.theta_y, d.theta_z, d.tilt_y]) * deg2rad,
        apertures_m=apertures,
        incident=_incident(models, apertures, band),
        camera=_camera(models, detector),
        field=field,
        drift_arcsec=drift,
    )
    if grating == "PRISM":
        args.update(
            prism_rad=d.angle * deg2rad,
            glass=eqx.Partial(
                sellmeier, b=as_float64(d.kcoef), c_um2=as_float64(d.lcoef)
            ),
        )
    else:
        args["dispersion_per_nm"] = -ranges.order[k] * d.groovedensity * nm2m
    return args, tuple(names.values())
