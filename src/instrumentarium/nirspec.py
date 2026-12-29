"""Read the IFU optical model from open NIRSpec reference files.

A model is selected by exposure type, filter, grating and observation date
in CRDS. Download each basename from nirspec_files under
https://jwst-crds.stsci.edu/unchecked_get/references/jwst/ and open it
with stdatamodels.jwst.datamodels.open. Use only reference files.

The camera and sky fits are shared across slices. The tiny bundle
of incident rays at each slit admits a much lower order expansion than a
direct polynomial in detector position and wavelength.
"""

from collections.abc import Callable, Mapping
from typing import Any

import equinox as eqx
import jax.numpy as jnp
import numpy as np
from coronachrome import GratingGeometry, SlicerTrain, slicer_image
from hwoutils.constants import arcsec2rad, deg2rad, m2nm, nm2m, two_pi
from hwoutils.leaves import as_float64, refuse_if
from jaxtyping import Array
from optixstuff.grids import PixelGrid
from physicaloptix import SlicerRelay
from physicaloptix.coatings import sellmeier

__all__ = ["NIRSpec", "nirspec_files", "read_nirspec_geometry"]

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


class NIRSpec(eqx.Module):
    """A G395H IFU with a shared entrance, relay, wheel and one or two chips.

    The reference files specify geometry. The default projected rectangular
    stops (16.6 by 7.9 m), equal strip delays, clear geometric slits and
    square pupil are modeling assumptions. Replace the relay or supply
    measured entrance fields for a different optical prescription.
    """

    train: SlicerTrain
    detectors: tuple[str, ...] = eqx.field(static=True)
    second_camera: Array | None = None

    def __check_init__(self):
        """Pair each science name with exactly one camera prescription."""
        if (
            len(self.detectors) != 1 + (self.second_camera is not None)
            or len(set(self.detectors)) != len(self.detectors)
            or not set(self.detectors) <= {"NRS1", "NRS2"}
        ):
            raise ValueError("choose one camera per distinct detector")

    @classmethod
    def from_calibration(
        cls,
        files: Mapping[str, Any],
        grating: str = "G395H",
        *,
        detectors: tuple[str, ...] = ("NRS1", "NRS2"),
        context: int = 1584,
    ):
        """Read open models by basename, in the requested detector order."""
        if grating != "G395H":
            raise ValueError("the projected grating sampling requires G395H")
        if not detectors or len(set(detectors)) != len(detectors):
            raise ValueError("choose distinct detectors")
        geometries = [
            GratingGeometry(
                **read_nirspec_geometry(files, grating, d, context=context)[0]
            )
            for d in detectors
        ]
        widths = (16.6, 7.9)
        zero = np.zeros((30, 2))
        relay = SlicerRelay(
            [widths] * 30,
            zero,
            zero,
            widths,
            np.zeros((2, 2)),
            np.zeros((30, 2, 2)),
            np.zeros(30),
        )
        grid = PixelGrid.regular((226, 226), 0.025, "arcsec")
        train = SlicerTrain.from_calibration(
            geometries[0], relay, grid, (276, 40), (128, 40)
        )
        return cls(
            train,
            tuple(detectors),
            geometries[1].camera if len(detectors) > 1 else None,
        )

    def expose(
        self,
        places_arcsec: Array,
        wavelengths_nm: np.ndarray,
        counts_e: Array,
        nodes_nm: np.ndarray,
        *,
        half_path_nm: float = 0.0,
        field_at: Callable[[PixelGrid, Array, Array], Array] | None = None,
        box: tuple[int, int] = (51, 29),
        samples: int = 5,
        glow_e: Mapping[str, Array] | None = None,
        bad: Mapping[str, Array] | None = None,
    ) -> tuple[dict[str, Array], dict[str, Array]]:
        """Return science images and losses in expected electrons.

        Give rectified (across, along) positions (points, 2) and integrated
        counts (bins, points) before the modeled apertures. Include collecting
        area, efficiency and exposure time. Each bin lands at its supplied
        wavelength. Optical nodes alone must sample chromatic changes in
        the response. Both wavelength grids are fixed host arrays.

        The 6.5 m square pupil has opposite paths on its two halves. To
        replace it, pass field_at(grid, wavelength_nm, places_arcsec)
        returning one complex unit field per point in inverse arcsec.
        Optional maps glow_e (detected background) and bad (boolean)
        are keyed by detector. Masked pixels return zero.

        Aperture loss includes the entrance and reimaging through the
        slits. Unrecorded light includes diffraction at the grating,
        truncation, the chip gap and all unselected silicon. Its signed
        balance also includes integration error. Neither loss includes
        the additive background.
        """
        t = self.train
        if counts_e.ndim != 2 or places_arcsec.shape != (counts_e.shape[1], 2):
            raise ValueError("give a pair of angles per point")

        def incident(nm):
            if field_at is not None:
                return field_at(t.cells(), nm, places_arcsec)
            x, y = t.cells().regular_axes()
            a, b = places_arcsec.T[:, :, None]
            d = 6.5 * arcsec2rad / (nm * nm2m)
            u = d * (x - a)
            across = d * jnp.sinc(u / 2) * jnp.cos(two_pi * (half_path_nm / nm - u / 4))
            return across[:, None] * jnp.sinc(d * (y - b))[:, :, None] + 0j

        frames = {}
        recorded = masked = 0.0
        for i, name in enumerate(self.detectors):
            if i:
                t = eqx.tree_at(lambda m: m.geometry.camera, t, self.second_camera)
            image, through = slicer_image(
                t,
                incident,
                nodes_nm,
                wavelengths_nm,
                counts_e,
                box=box,
                samples=samples,
            )
            recorded += image.sum()
            if glow_e is not None:
                glow = jnp.asarray(glow_e[name])
                if glow.shape not in ((), image.shape):
                    raise ValueError("give a scalar or one background per pixel")
                image += refuse_if(
                    (glow < 0) | ~jnp.isfinite(glow), glow, "invalid glow"
                )
            if bad is not None:
                if bad[name].dtype != jnp.bool_ or bad[name].shape != image.shape:
                    raise ValueError("give a boolean chip mask")
                masked += jnp.where(bad[name], image, 0).sum()
                image = jnp.where(bad[name], 0, image)
            frames[name] = image
        return frames, dict(
            apertures=counts_e.sum() - through,
            unrecorded=through - recorded,
            masked=jnp.asarray(masked),
        )
