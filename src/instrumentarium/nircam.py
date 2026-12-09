"""JWST NIRCam imaging and round-mask coronagraph path from an exported prescription.

The builder reproduces the plane sequence STPSF resolves for a NIRCam
calculation: the entrance pupil (amplitude and, optionally, the fixed OTE
OPD), the coordinate inversion in y that STPSF places after the telescope,
optionally a round band-limited focal-plane mask and the Lyot stop, optionally
the instrument (SI) wavefront error in the exit pupil after the Lyot stop, and
a matrix Fourier transform to the science focal plane sampled at the detector
pixel scale times ``oversample``. The output grid matches STPSF's
``OVERSAMP`` product: ``detector_npix * oversample`` samples per side with the
optical axis at index ``(n - 1) / 2``.

Plane order and placement: the OTE OPD acts in the entrance pupil, BEFORE the
focal mask, and the SI WFE acts in the exit pupil AFTER the Lyot stop. The two
are separate optics; folding them into one entrance screen changes the
coronagraphic image, because only light that reaches the mask plane with the
OTE error is redistributed by the occulter.

Focal-plane mask propagation (``FocalPlaneMask``, the generic stage in
``physicaloptix.elements``): the pupil field ``E`` is
carried to a mask-plane window by the continuous-FT pair (the dense MFT, or on
the full band a zero-padded FFT that equals it to roundoff), and the field
returned to the Lyot plane is ``E + B[(M - 1) F E]`` (a Babinet form), with
``F`` / ``B`` the MFT pair and ``M`` the amplitude transmission sampled on the
window. The unperturbed field ``E`` is carried through exactly on any window,
and only ``(M - 1)`` outside the window is dropped: a window that contains a
compactly supported perturbation loses nothing. The NIRCam round masks are NOT
compactly supported: besides the occulting core, the holder edge (opaque for
y > 10 arcsec) and the glass edge (a strip at -13 < y < -11.5 arcsec, all x)
run to the edge of any band, so every window narrower than the full band drops
part of the mask. The default window is therefore the pupil raster's full
Nyquist band (``npup`` lambda/D wide, ``npup * mask_oversample`` samples): it
is the raster's information limit (a sampled pupil's far field is periodic
beyond it) and the band a padded-FFT propagation of the same raster covers. On
it ``B F`` is the identity to roundoff and the Babinet form equals the direct
propagation ``B[M F E]``: every part of the mask the sampled pupil can resolve
is applied. Narrower windows (``mask_extent_lod``) are for convergence
studies, not for masks with extended regions.

Transform choice (``NIRCamConfig.mask_transform``): on the full band the window
is the complete conjugate grid of the pupil raster, so ``F`` and ``B`` are
length-``npup * mask_oversample`` DFTs with exact phase ramps for the
half-sample centering (``physicaloptix.transforms.FullBandFraunhofer``). That
costs ``O(N**2 log N)`` time and ``O(N**2)`` memory, against the dense MFT's
``(N, npup)`` kernel matrices, and reproduces the MFT (forward map, adjoint and
round trip) to roundoff with the same weights. ``"auto"`` (the default) uses
the FFT on the full band and the MFT on any other window; ``"mft"`` forces the
MFT, and ``"fft"`` raises where it does not apply (a window other than the full
band, or a non-integer ``mask_oversample``).

Frames and signs:

- The pupil arrays are in the entrance-pupil frame (+x = +V2, +y = +V3,
  rows are y). The inversion reflects them in y, so the exit pupil (Lyot
  stop, SI WFE) and the mask plane are in the detector frame: the entrance
  frame with y reversed. Lyot and SI arrays are therefore given in the exit
  frame, as STPSF applies them.
- Source positions are given in the detector-oriented output frame (x right,
  y up), as STPSF's ``source_offset_x`` / ``source_offset_y``. The tilt is
  applied at the entrance pupil, reflected through the inversion, so the
  image lands at ``+position``; the mask is centered at its own
  ``center_arcsec`` in the same frame, independent of the source.
- OPDs held by ``NIRCamInputs`` are in this library's convention: nanometers
  of accumulated optical path (a positive OPD is a delayed wavefront), phasor
  ``exp(+2j pi opd / lambda)``, forward kernel ``exp(-2j pi u x)``, an implied
  ``exp(-i omega t)`` time dependence. STPSF (POPPY) instead writes OPDs in the
  Wyant-Creath sense, a positive OPD being an ADVANCED wavefront, and
  represents fields with an ``exp(+i omega t)`` time dependence (forward
  kernel ``exp(+2j pi u x)``, the same ``exp(+2j pi OPD / lambda)`` phasor).
  The same physical surface error therefore carries opposite OPD signs in the
  two codes, and the same physical field is represented by complex-conjugate
  amplitudes; intensities agree sample by sample. ``NIRCamInputs.from_bundle``
  converts each STPSF OPD once, at the import boundary: ``opd_nm = -1e9 *
  opd_m``. Real amplitude transmissions (pupil, mask, Lyot, SI support) are
  conjugation-invariant and are used as given.

Normalization: the source field is scaled so the field just after the
entrance pupil carries unit energy (``Field.energy() == 1``), the
entrance-pupil normalization STPSF applies with ``normalize='first'``. No
later renormalization happens, so ``out.intensity().integrated().data`` is
the fraction of entrance-pupil energy per output sample and finite-field,
mask and Lyot losses are kept.

Band and pixels: ``build_nircam_band`` propagates each wavelength node of a
``NIRCamBand`` independently (its own lambda/D scale, OPD phase, source tilt,
mask sampling and SI OPD) onto the one angular output grid set by the pixel
scale, and sums the photon-weighted energy images.
``integrate_detector_pixels`` then integrates detector pixels once, by summing
the ``oversample x oversample`` samples inside each pixel (the composite
midpoint rule, STPSF's ``DET_SAMP`` rule); no further pixel kernel may be
applied afterwards. ``nircam_detector_rates`` is the detector route: it passes
the detector's charge-diffusion kernel to the pixel integral and the electron
rates through ``SelectedInstrument.detector_frame``, which applies the
inter-pixel coupling (``NIRCamPixelResponse``).

Taps: ``OpticalPath.propagate(field, taps=...)`` records any stage output by
name (``entrance_pupil``, ``ote_opd``, ``inversion``, ``focal_mask`` = the
field arriving at the Lyot plane, ``lyot_stop`` = just after the Lyot stop,
``si_wfe``). The mask-plane field (after the mask) is not a stage output of
the pupil-to-pupil mask stage; ``mask_plane_field(path, taps)`` computes it
from the ``inversion`` tap.
"""

import dataclasses
import hashlib
import json
import math
from collections.abc import Mapping
from pathlib import Path
from typing import NamedTuple

import equinox as eqx
import jax.numpy as jnp
import numpy as np
from hwoutils.constants import m2nm, two_pi
from hwoutils.conversions import arcsec_to_lambda_d, lambda_d_to_arcsec
from hwoutils.precision import complex_of, like
from hwoutils.radial import get_center
from jaxtyping import Array
from optixstuff import PixelResponse, Rates
from optixstuff.grids import Frame, PixelGrid
from physicaloptix.core import ChromaticTable, Field, PlaneKind
from physicaloptix.core.grid import grid_axis
from physicaloptix.elements import (
    BandLimitedRoundMask,
    CoordinateInversion,
    FocalPlaneMask,
    GeometricStop,
    MaskModes,
    ModeBasis,
    ParametricFocalMask,
    PhaseScreen,
    SampledOptic,
    SampledPhaseScreen,
    array_leaf,
    mask_basis,
    mask_window,
    optional_float_leaf,
    optional_leaf,
    select_mask_transform,
)
from physicaloptix.path import OpticalPath, Stage
from physicaloptix.plan import PlanDomain
from physicaloptix.polychromatic import PolychromaticPath
from physicaloptix.sources import PointSource, integrate_detector_pixels, point_source
from physicaloptix.transforms import Fraunhofer

STPSF_PHASOR = "exp(+i*2*pi*OPD/lambda)"
# How the Lyot stop is rendered at a shift (NIRCamConfig.lyot_render).
LYOT_RENDERS = ("bilinear", "geometric")
# Largest |analytic - sampled| accepted when a bundle's sampled focal mask is
# checked against its recorded analytic parameters (float64 evaluation noise).
MASK_CHECK_ATOL = 1e-12  # tol: algorithm, 1e-12 in amplitude transmission
_WAVELENGTH_MATCH_RTOL = 1e-12  # tol: algorithm, 1e-12 of the metadata wavelength


def _fits():
    try:
        from astropy.io import fits
    except ImportError as err:
        raise ImportError(
            "reading a prescription bundle needs astropy (pip install astropy)"
        ) from err
    return fits


class _BundleFile(NamedTuple):
    """One verified bundle file: its manifest entry, digest and FITS content.

    Attributes:
        entry: The manifest record of the file.
        digest: The sha256 of the file.
        header: The primary header.
        data: The primary array.
        extra: The requested extensions as ``(data, header)`` by name.
    """

    entry: dict
    digest: str
    header: object
    data: np.ndarray
    extra: dict


class _Bundle:
    """A prescription bundle directory: the manifest and its checked files.

    Args:
        root: The bundle directory (containing ``manifest.json``).

    Raises:
        FileNotFoundError: The directory has no ``manifest.json``.
    """

    def __init__(self, root):
        self.root = Path(root)
        self.manifest_path = self.root / "manifest.json"
        if not self.manifest_path.exists():
            raise FileNotFoundError(f"no manifest.json in bundle directory {self.root}")
        self.manifest = json.loads(self.manifest_path.read_text())

    def file(self, key):
        """The path and sha256 of the listed file ``key``, after checking both.

        Args:
            key: The ``bundle_files`` entry to resolve.

        Returns:
            The file path and its hex digest.

        Raises:
            FileNotFoundError: The listed file is missing.
            ValueError: The digest differs from the manifest value.
        """
        entry = self.manifest["bundle_files"][key]
        file_path = self.root / entry["file"]
        if not file_path.exists():
            raise FileNotFoundError(
                f"bundle file {entry['file']} listed in {self.manifest_path} is missing"
            )
        digest = hashlib.sha256(file_path.read_bytes()).hexdigest()
        if digest != entry.get("sha256"):
            raise ValueError(
                f"{entry['file']}: sha256 {digest} does not match the "
                f"manifest value {entry.get('sha256')}"
            )
        return file_path, digest

    def fits(self, key, extensions=()):
        """Open the checked file ``key``: primary array, header and extensions.

        Args:
            key: The ``bundle_files`` entry to open.
            extensions: Names of extensions to read as ``(data, header)``.

        Returns:
            The manifest entry, digest, primary header and data, and the
            requested extensions.

        Raises:
            ValueError: A requested extension is absent.
        """
        file_path, digest = self.file(key)
        entry = self.manifest["bundle_files"][key]
        with _fits().open(file_path) as hdul:
            header = hdul[0].header
            data = np.array(hdul[0].data, dtype=float)
            extra = {}
            for name in extensions:
                if name not in hdul:
                    raise ValueError(f"{entry['file']}: no {name} extension")
                extra[name] = (
                    np.array(hdul[name].data, dtype=float),
                    hdul[name].header,
                )
        return _BundleFile(entry, digest, header, data, extra)


def _stage_names(names):
    """Convert ``free_stages`` to a tuple of names, refusing a bare string.

    Args:
        names: An iterable of stage names.

    Returns:
        The names as a tuple.

    Raises:
        ValueError: ``names`` is a string, which would split into characters.
    """
    if isinstance(names, str):
        raise ValueError(
            f"free_stages is a sequence of stage names, not a string, got {names!r}"
        )
    return tuple(names)


class NIRCamConfig(eqx.Module):
    """What to compute: wavelength, source position, stages and sampling.

    Attributes:
        wavelength_nm: Monochromatic wavelength in nanometers.
        pixel_scale_arcsec: Detector pixel scale in arcseconds per pixel.
        detector_npix: Output field size in detector pixels per side.
        oversample: Output samples per detector pixel along each axis.
        source_position_arcsec: ``(x, y)`` source offset in arcseconds in the
            detector-oriented output frame.
        ote_opd: Apply the fixed OTE OPD in the entrance pupil (pre-mask).
        focal_mask: Apply the focal-plane mask (``inputs.focal_mask``).
        lyot_stop: Apply the Lyot stop (``inputs.lyot_amplitude``).
        si_wfe: Apply the SI WFE and its support in the exit pupil, after the
            Lyot stop (post-mask).

            Each of these four stage toggles is ``"auto"`` (the default: apply
            the stage if ``inputs`` carries its array, skip it if not),
            ``True`` (apply it, and raise if the array is missing) or
            ``False`` (skip it even when the array is present, for ablation).
            The choice is resolved once on the host when the path is built.
        mask_oversample: Mask-plane samples per lambda/D (D = the pupil array
            side), i.e. a pitch of ``1 / mask_oversample`` lambda/D.
        mask_extent_lod: Full width of the mask-plane window in lambda/D;
            ``None`` is the pupil raster's full Nyquist band (``npup``), the
            only exact choice for masks whose ``M - 1`` is not compact.
        mask_transform: How the mask stage propagates: ``"auto"`` (FFT on the
            full band, MFT on a narrower window), ``"fft"`` (full band only;
            needs a window of exactly ``npup`` lambda/D, checked at build) or
            ``"mft"`` (dense matrix transform on any window).
        planned: Whether ``build_nircam_band`` returns the planned model (the exact
            rewrites of ``physicaloptix.plan``: row-pruned mask, cached kernels,
            windowed science MFT). ``False`` returns the plain definition.
        lyot_max_shift_px: Largest rigid shift of the Lyot stop, in pupil samples
            along each axis, that the band model will be asked to render (the
            ``lyot_stop`` ``shift_px`` leaf): the plan's shift bound. With it the
            science MFT sums only over the bounding box of the nonzero stop grown by
            ``ceil(lyot_max_shift_px)`` samples; the stop checks the bound at run time
            and raises beyond it. ``None`` (default) leaves the shift unbounded and
            sums the whole pupil. Needs ``lyot_stop``. A ``"geometric"`` stop limits no
            window (``lyot_render``), so the bound then neither narrows the sum nor
            is checked against its shift.
        lyot_render: How the Lyot stop is rendered at its ``shift_px``.
            ``"bilinear"`` (default) is the ``SampledOptic`` of
            ``inputs.lyot_amplitude`` shifted by bilinear interpolation, which has a
            kink in a loss at every integer shift. ``"geometric"`` is the
            ``physicaloptix.GeometricStop`` built from it: the signed distance to the
            stop's 0.5 contour, shifted by a cubic B-spline and mapped through a C2
            edge three samples wide, so a loss is twice differentiable in the shift at
            every shift. The geometric render is not the sampled array: it equals it
            only three or more samples from the edge, a binary stop places its edge
            only to a sample, and interior values below one render at one. It needs
            a real Lyot stop with values in ``[0, 1]`` that cross 0.5, built once per
            node on the host, and an applied ``lyot_stop``.
        free_stages: Names of band stages whose direct transmission edits can vary
            outside the plan. Allowed names are ``"focal_mask"`` and ``"lyot_stop"``,
            each at most once, with its toggle set to ``True`` or ``"auto"``. The
            band builder refuses a free stage that resolves to absent. The plan
            leaves a free mask in its unpruned form and a free stop out of the
            science window. Only used when ``planned``.
        mask_modes: Shared angular modes for fractional amplitude and optional OPD
            in ``build_nircam_band``. Requires an applied focal mask with real design
            transmission. The default plan includes every mode-support row, so
            ``amplitude`` and ``opd_nm`` can be fitted with that plan. ``None`` keeps
            the sampled design as the stage.
    """

    wavelength_nm: float = eqx.field(static=True, converter=float)
    pixel_scale_arcsec: float = eqx.field(static=True)
    detector_npix: int = eqx.field(static=True, default=81)
    oversample: int = eqx.field(static=True, default=4)
    source_position_arcsec: tuple[float, float] = eqx.field(
        static=True, default=(0.0, 0.0), converter=tuple
    )
    ote_opd: bool | str = eqx.field(static=True, default="auto")
    focal_mask: bool | str = eqx.field(static=True, default="auto")
    lyot_stop: bool | str = eqx.field(static=True, default="auto")
    si_wfe: bool | str = eqx.field(static=True, default="auto")
    mask_oversample: int = eqx.field(static=True, default=4)
    mask_extent_lod: float | None = eqx.field(static=True, default=None)
    mask_transform: str = eqx.field(static=True, default="auto")
    planned: bool = eqx.field(static=True, default=True)
    lyot_max_shift_px: float | None = eqx.field(static=True, default=None)
    lyot_render: str = eqx.field(static=True, default="bilinear")
    free_stages: tuple[str, ...] = eqx.field(
        static=True, default=(), converter=_stage_names
    )
    mask_modes: MaskModes | None = eqx.field(static=True, default=None)

    def __check_init__(self):
        """Validate physical and planning options at construction."""
        unsupported = tuple(
            name for name in self.free_stages if name not in _FREE_STAGE_NAMES
        )
        if unsupported:
            raise ValueError(
                f"free_stages contains unsupported names {unsupported!r}. "
                f"The allowed names are {_FREE_STAGE_NAMES!r}."
            )
        repeated = tuple(
            name for name in _FREE_STAGE_NAMES if self.free_stages.count(name) > 1
        )
        if repeated:
            raise ValueError(f"free_stages contains repeated names {repeated!r}")
        for name in self.free_stages:
            if getattr(self, name) is False:
                raise ValueError(f"free_stages contains {name!r} but {name}=False")
        if not self.planned and (
            self.lyot_max_shift_px is not None or self.free_stages
        ):
            raise ValueError(
                "lyot_max_shift_px and free_stages configure the plan, which "
                "planned=False does not make"
            )
        if self.lyot_max_shift_px is not None and (
            not self.lyot_max_shift_px >= 0 or not self.lyot_stop
        ):
            raise ValueError(
                "lyot_max_shift_px must be non-negative and needs lyot_stop, "
                f"got {self.lyot_max_shift_px} with lyot_stop={self.lyot_stop}"
            )
        if not self.wavelength_nm > 0:
            raise ValueError(
                f"wavelength_nm must be positive, got {self.wavelength_nm}"
            )
        if not self.pixel_scale_arcsec > 0:
            raise ValueError(
                f"pixel_scale_arcsec must be positive, got {self.pixel_scale_arcsec}"
            )
        if self.detector_npix < 1 or self.oversample < 1:
            raise ValueError(
                "detector_npix and oversample must be at least 1, got "
                f"{self.detector_npix} and {self.oversample}"
            )
        if len(self.source_position_arcsec) != 2:
            raise ValueError(
                "source_position_arcsec must be (x, y), got "
                f"{self.source_position_arcsec}"
            )
        if self.mask_oversample < 1:
            raise ValueError(
                f"mask_oversample must be at least 1, got {self.mask_oversample}"
            )
        if self.mask_extent_lod is not None and not self.mask_extent_lod > 0:
            raise ValueError(
                f"mask_extent_lod must be positive, got {self.mask_extent_lod}"
            )
        for name in ("ote_opd", "focal_mask", "lyot_stop", "si_wfe"):
            flag = getattr(self, name)
            if not (
                flag == "auto" if isinstance(flag, str) else isinstance(flag, bool)
            ):
                raise ValueError(f"{name} must be True, False or 'auto', got {flag!r}")
        if self.lyot_render not in LYOT_RENDERS:
            raise ValueError(
                f"lyot_render must be one of {LYOT_RENDERS}, got {self.lyot_render!r}"
            )
        if self.lyot_render != "bilinear" and self.lyot_stop is False:
            raise ValueError(
                f"lyot_render={self.lyot_render!r} renders the Lyot stop, which "
                "lyot_stop=False skips"
            )
        if self.mask_transform not in ("auto", "fft", "mft"):
            raise ValueError(
                f"mask_transform must be auto, fft or mft, got {self.mask_transform!r}"
            )
        if self.mask_modes is not None and not isinstance(self.mask_modes, MaskModes):
            raise ValueError("mask_modes must be a MaskModes instance or None")


class _Provenance:
    """A read-only, hashable record of where an input came from.

    Holds the sorted items of a mapping, nested mappings and lists frozen
    recursively (lists become tuples), so a module can carry it as a static
    field and pass through ``jax.jit`` without it becoming leaves. Equal
    content gives equal hashes, so equal records never retrace.

    Values are limited to what hashes and compares stably: ``str``, ``bool``,
    ``int``, finite ``float`` and ``None`` (exact types, not subclasses), and
    lists, tuples and string-keyed mappings of them. Anything else is refused
    at construction, naming the key: NumPy scalars and arrays, ``Decimal``,
    NaN and infinite floats, sets and frozensets, and objects whose hashing or
    equality the record cannot vouch for. Equality also tells the scalar types
    apart, so ``1``, ``1.0`` and ``True`` make different records. A record
    reads like a mapping (``record[key]``, ``keys``, ``items``, ``get``, ``in``)
    but is not a ``Mapping``, so it compares equal only to another record and
    never to a dict or any other mapping, in either operand order; compare
    with a plain mapping through :meth:`to_dict`, which returns plain dicts
    and lists, for example for JSON.

    Args:
        items: A mapping or pairs to freeze.
        _path: Where this record sits, for the refusal messages; set by the
            enclosing record.

    Raises:
        TypeError: If a key is not a ``str`` or a value is of a type the
            record does not hold; the message names the key.
        ValueError: If a float is NaN or infinite; the message names the key.
    """

    def __init__(self, items=(), *, _path="provenance"):
        data = dict(items)
        for key in data:
            if type(key) is not str:
                raise TypeError(
                    f"{_path} has the key {key!r} of type {type(key).__name__}; "
                    "provenance keys are strings"
                )
        self._items = tuple(
            (k, _freeze(data[k], f"{_path}[{k!r}]")) for k in sorted(data)
        )
        self._lookup = dict(self._items)
        self._key = tuple((k, _canonical(v)) for k, v in self._items)

    def __getitem__(self, key):
        return self._lookup[key]

    def __iter__(self):
        return (k for k, _ in self._items)

    def __len__(self):
        return len(self._items)

    def __contains__(self, key):
        return key in self._lookup

    def keys(self):
        return self._lookup.keys()

    def values(self):
        return self._lookup.values()

    def items(self):
        return self._lookup.items()

    def get(self, key, default=None):
        return self._lookup.get(key, default)

    def __eq__(self, other):
        # Not NotImplemented: a Mapping on the other side would then compare
        # its items and call a record equal to a plain mapping.
        return isinstance(other, _Provenance) and self._key == other._key

    def __hash__(self):
        return hash(self._key)

    def __repr__(self):
        return f"{type(self).__name__}({self.to_dict()!r})"

    def to_dict(self):
        """Return the record as plain nested dicts and lists.

        Returns:
            A new ``dict`` whose nested records are ``dict`` and whose tuples
            are ``list``, ready for ``json.dumps``.
        """
        return {k: _thaw(v) for k, v in self._items}


_SCALAR_TYPES = (str, bool, int, type(None))


def _header_value(value):
    """A FITS header value in a form provenance holds.

    FITS cards hold strings, booleans, integers, floats and complex numbers.
    A complex value becomes ``{"real": float, "imag": float}``; the others
    pass through unchanged.
    """
    if type(value) is complex:
        return {"real": value.real, "imag": value.imag}
    return value


def _freeze(value, path):
    """Freeze an allowed value; refuse any other, naming where it sits."""
    if isinstance(value, _Provenance):
        return value
    if isinstance(value, Mapping):
        return _Provenance(value, _path=path)
    if isinstance(value, list | tuple):
        return tuple(_freeze(v, f"{path}[{i}]") for i, v in enumerate(value))
    if type(value) in _SCALAR_TYPES:
        return value
    if type(value) is float:
        if not math.isfinite(value):
            raise ValueError(
                f"{path} is {value!r}; provenance floats are finite, so record "
                "a string such as 'nan' instead"
            )
        return value
    raise TypeError(
        f"{path} holds a {type(value).__name__}; provenance holds str, bool, "
        "int, finite float and None, and lists, tuples and string-keyed "
        "mappings of them"
    )


def _canonical(value):
    """A hashable key that tells the scalar types and signed zeros apart."""
    if isinstance(value, _Provenance):
        return ("mapping", value._key)
    if isinstance(value, tuple):
        return ("sequence", tuple(_canonical(v) for v in value))
    if type(value) is float:
        return ("float", value.hex())
    return (type(value).__name__, value)


def _thaw(value):
    if isinstance(value, _Provenance):
        return value.to_dict()
    if isinstance(value, tuple):
        return [_thaw(v) for v in value]
    return value


def _init_added_fields(module, base, added):
    """Set the fields a subclass adds, as a generated initializer would.

    A public constructor here is written out (to freeze provenance before
    anything walks the arguments), so a subclass inherits it instead of
    getting a generated one. The fields the subclass declares arrive here by
    keyword; a declared field left out takes its default.

    Args:
        module: The module being initialized.
        base: The class whose written-out constructor sets its own fields.
        added: The extra keyword arguments.

    Raises:
        TypeError: If a keyword names no added field, or an added field
            without a default is left out.
    """
    own = {f.name for f in dataclasses.fields(base)}
    fields = {
        f.name: f for f in dataclasses.fields(module) if f.init and f.name not in own
    }
    name = type(module).__name__
    for key, value in added.items():
        if key not in fields:
            raise TypeError(f"{name}() got an unexpected keyword argument {key!r}")
        setattr(module, key, value)
    for key, field in fields.items():
        if key in added:
            continue
        if field.default is not dataclasses.MISSING:
            setattr(module, key, field.default)
        elif field.default_factory is not dataclasses.MISSING:
            setattr(module, key, field.default_factory())
        else:
            raise TypeError(f"{name}() missing required keyword argument {key!r}")


class NIRCamInputs(eqx.Module):
    """The optical prescription arrays, their physical sampling and provenance.

    Attributes:
        pupil_amplitude: Entrance-pupil electric-field amplitude transmission,
            square ``(n, n)``, entrance-pupil frame (+x = +V2, +y = +V3, rows
            are y), optical axis at index ``(n - 1) / 2``.
        pupil_diameter_m: Physical side length of the pupil array in meters;
            it sets the lambda/D unit of the output grid.
        ote_opd_nm: Optional fixed OTE OPD on the same grid, in nanometers in
            this library's sign convention (see the module docstring).
        focal_mask: Optional focal-plane mask: any module with a
            ``transmission(x_arcsec, y_arcsec)`` method returning the
            amplitude transmission in the mask-plane frame (for example
            ``BandLimitedRoundMask``).
        lyot_amplitude: Optional Lyot-stop amplitude transmission on the pupil
            grid, exit-pupil frame.
        si_opd_nm: Optional SI OPD on the pupil grid, exit-pupil frame, in this
            library's sign convention, valid at ``si_wavelength_nm``.
        si_support: Optional SI amplitude support (defaults to ones).
        si_wavelength_nm: Wavelength the SI OPD applies at (it is
            wavelength-dependent); required with ``si_opd_nm``.
        provenance: Where the arrays came from (file names, checksums).
    """

    pupil_amplitude: Array = eqx.field(converter=array_leaf)
    pupil_diameter_m: float = eqx.field(static=True)
    ote_opd_nm: Array | None = eqx.field(default=None, converter=optional_float_leaf)
    focal_mask: eqx.Module | None = None
    lyot_amplitude: Array | None = eqx.field(default=None, converter=optional_leaf)
    si_opd_nm: Array | None = eqx.field(default=None, converter=optional_float_leaf)
    si_support: Array | None = eqx.field(default=None, converter=optional_leaf)
    si_wavelength_nm: float | None = eqx.field(static=True, default=None)
    provenance: Mapping = eqx.field(
        static=True, default_factory=dict, converter=_Provenance
    )

    def __init__(
        self,
        pupil_amplitude,
        pupil_diameter_m,
        ote_opd_nm=None,
        focal_mask=None,
        lyot_amplitude=None,
        si_opd_nm=None,
        si_support=None,
        si_wavelength_nm=None,
        provenance=None,
        **added,
    ):
        """Assign the fields; the field converters then run as declared.

        The provenance is frozen first, so a value it refuses is reported
        with its key path before anything else walks the arguments. A
        subclass that adds fields passes them by keyword.

        Args:
            pupil_amplitude: See the class attributes.
            pupil_diameter_m: See the class attributes.
            ote_opd_nm: See the class attributes.
            focal_mask: See the class attributes.
            lyot_amplitude: See the class attributes.
            si_opd_nm: See the class attributes.
            si_support: See the class attributes.
            si_wavelength_nm: See the class attributes.
            provenance: See the class attributes; None records nothing.
            **added: Fields a subclass adds, by name.
        """
        self.provenance = _Provenance({} if provenance is None else provenance)
        self.pupil_amplitude = pupil_amplitude
        self.pupil_diameter_m = pupil_diameter_m
        self.ote_opd_nm = ote_opd_nm
        self.focal_mask = focal_mask
        self.lyot_amplitude = lyot_amplitude
        self.si_opd_nm = si_opd_nm
        self.si_support = si_support
        self.si_wavelength_nm = si_wavelength_nm
        _init_added_fields(self, NIRCamInputs, added)

    def __check_init__(self):
        """Validate array shapes and the pupil diameter."""
        shape = self.pupil_amplitude.shape
        if len(shape) != 2 or shape[0] != shape[1]:
            raise ValueError(f"pupil_amplitude must be square 2D, got shape {shape}")
        for name in ("ote_opd_nm", "lyot_amplitude", "si_opd_nm", "si_support"):
            array = getattr(self, name)
            if array is not None and array.shape != shape:
                raise ValueError(
                    f"{name} shape {array.shape} does not match the pupil shape {shape}"
                )
        if self.si_opd_nm is not None and not (
            self.si_wavelength_nm is not None and self.si_wavelength_nm > 0
        ):
            raise ValueError(
                "si_opd_nm needs the positive wavelength it applies at "
                f"(si_wavelength_nm), got {self.si_wavelength_nm}"
            )
        if not self.pupil_diameter_m > 0:
            raise ValueError(
                f"pupil_diameter_m must be positive, got {self.pupil_diameter_m}"
            )

    @classmethod
    def from_bundle(cls, path):
        """Read an STPSF-exported NIRCam prescription bundle.

        Expected layout of the bundle directory (only the pupil is required;
        every other entry is read when the manifest lists it)::

            manifest.json          {"bundle_name": ...,
                                    "bundle_files": {
                                        "pupil_amplitude": {"file", "sha256"},
                                        "ote_opd": {...}, "lyot_stop": {...},
                                        "si_wfe_opd": {...},
                                        "focal_mask": {"file", "sha256",
                                                       "analytic": {...}}}}
            pupil_amplitude.fits   amplitude transmission (primary HDU)
            ote_opd.fits           OPD in meters, entrance frame, pre-mask
            lyot_stop.fits         amplitude transmission, exit frame
            si_wfe_opd.fits        OPD in meters, exit frame, post-mask, at
                                   the wavelength in header WAVELEN [m];
                                   extension SUPPORT = amplitude support
            focal_mask.fits        sampled mask amplitude, image plane

        Pupil-grid files are square, sampled on the entrance-pupil grid, and
        carry ``CONTENT``, ``BUNIT``, ``PIXSCALE`` with ``PIXUNIT = 'm/pix'``,
        ``NPIX``, ``CENTERX`` / ``CENTERY`` (0-based optical axis, which must
        be ``(NPIX - 1) / 2``) and ``PHASECNV`` (the STPSF phasor
        ``exp(+i*2*pi*OPD/lambda)``). Every file is checked against its
        manifest sha256 before use.

        The focal mask is taken from its ``analytic`` manifest record (kind
        ``nircamcircular``: ``sigma_per_arcsec``, ``j1_zero2``,
        ``regions_in_application_order``, ``shift_x`` / ``shift_y``), so it
        can be evaluated at any wavelength. The sampled file (``PIXUNIT =
        'arcsec/pix'``, zero angle at ``CENTERX = CENTERY = NPIX / 2``, header
        ``SIGMA`` and ``J1ZERO2``) is the mask as STPSF applied it on its own
        grid; the analytic mask is re-evaluated on that grid and must
        reproduce it to ``MASK_CHECK_ATOL``.

        OPDs are converted once, here, from STPSF's convention to this
        library's (see the module docstring): ``opd_nm = -1e9 * opd_m``.
        Amplitude arrays and orientations are used as given.

        Args:
            path: The bundle directory (containing ``manifest.json``).

        Returns:
            The ``NIRCamInputs`` with provenance recording the bundle name,
            the manifest hashes, each file's header and the focal-mask check.
            A complex header value is recorded as
            ``{"real": float, "imag": float}``, so the record stays
            JSON-ready.

        Raises:
            FileNotFoundError: A manifest or listed file is missing.
            ValueError: A checksum, unit, grid, convention or the analytic
                mask check does not match.
        """
        _fits()
        bundle = _Bundle(path)
        root = bundle.root
        manifest = bundle.manifest
        manifest_path = bundle.manifest_path
        entries = manifest.get("bundle_files", {})
        if "pupil_amplitude" not in entries:
            raise ValueError(f"{manifest_path} lists no pupil_amplitude file")

        files = {}

        def read(key, *, content, bunit, pupil=True, extensions=()):
            entry, digest, header, data, extra = bundle.fits(key, extensions)
            npix = data.shape[0]
            # STPSF focal masks place the axis on the integer center sample.
            center_y, center_x = get_center(data.shape) if pupil else (npix / 2,) * 2
            checks = {
                "CONTENT": (header.get("CONTENT"), content),
                "BUNIT": (header.get("BUNIT"), bunit),
                "PIXUNIT": (header.get("PIXUNIT"), "m/pix" if pupil else "arcsec/pix"),
                "CENTERX": (header.get("CENTERX"), center_x),
                "CENTERY": (header.get("CENTERY"), center_y),
            }
            if pupil:
                checks["PHASECNV"] = (header.get("PHASECNV"), STPSF_PHASOR)
            for card, (found, wanted) in checks.items():
                if found != wanted:
                    raise ValueError(
                        f"{entry['file']}: header {card} = {found!r}, expected "
                        f"{wanted!r}"
                    )
            if data.ndim != 2 or data.shape != (npix, npix):
                raise ValueError(
                    f"{entry['file']}: array must be square, got {data.shape}"
                )
            files[key] = {
                "file": entry["file"],
                "sha256": digest,
                "header": {
                    k: _header_value(header[k])
                    for k in header
                    if k not in ("COMMENT", "HISTORY", "")
                },
            }
            return data, header, extra

        amplitude, header, _ = read(
            "pupil_amplitude", content="amplitude_transmission", bunit=""
        )
        pixscale = float(header["PIXSCALE"])

        def read_pupil_grid(key, **kwargs):
            data, head, extra = read(key, **kwargs)
            if data.shape != amplitude.shape or float(head["PIXSCALE"]) != pixscale:
                raise ValueError(
                    f"{key} grid does not match the pupil grid: shape "
                    f"{data.shape} vs {amplitude.shape}, PIXSCALE "
                    f"{head['PIXSCALE']} vs {pixscale}"
                )
            return data, head, extra

        opd_nm = None
        if "ote_opd" in entries:
            opd_m, _, _ = read_pupil_grid("ote_opd", content="opd", bunit="m")
            opd_nm = jnp.asarray(-m2nm * opd_m)

        lyot = None
        if "lyot_stop" in entries:
            lyot_data, _, _ = read_pupil_grid(
                "lyot_stop", content="amplitude_transmission", bunit=""
            )
            lyot = jnp.asarray(lyot_data)

        si_opd_nm = si_support = si_wavelength_nm = None
        if "si_wfe_opd" in entries:
            si_m, si_header, extra = read_pupil_grid(
                "si_wfe_opd", content="opd", bunit="m", extensions=("SUPPORT",)
            )
            support, support_header = extra["SUPPORT"]
            if support_header.get("CONTENT") != "amplitude_transmission":
                raise ValueError(
                    "si_wfe_opd SUPPORT extension: CONTENT = "
                    f"{support_header.get('CONTENT')!r}, expected "
                    "'amplitude_transmission'"
                )
            if support.shape != si_m.shape:
                raise ValueError(
                    f"si_wfe_opd SUPPORT shape {support.shape} does not match "
                    f"the OPD shape {si_m.shape}"
                )
            if "WAVELEN" not in si_header:
                raise ValueError("si_wfe_opd: header WAVELEN [m] is missing")
            si_opd_nm = jnp.asarray(-m2nm * si_m)
            si_support = jnp.asarray(support)
            si_wavelength_nm = float(si_header["WAVELEN"]) * m2nm

        focal_mask = None
        mask_check = None
        if "focal_mask" in entries:
            focal_mask, mask_check = _read_focal_mask(read, entries["focal_mask"])

        provenance = {
            "bundle_name": manifest.get("bundle_name"),
            "bundle_path": str(root.resolve()),
            "manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
            "config_sha256": manifest.get("config_sha256"),
            "inputs_sha256": manifest.get("inputs_sha256"),
            "files": files,
        }
        if mask_check is not None:
            provenance["focal_mask_check"] = mask_check
        return cls(
            pupil_amplitude=jnp.asarray(amplitude),
            pupil_diameter_m=pixscale * amplitude.shape[0],
            ote_opd_nm=opd_nm,
            focal_mask=focal_mask,
            lyot_amplitude=lyot,
            si_opd_nm=si_opd_nm,
            si_support=si_support,
            si_wavelength_nm=si_wavelength_nm,
            provenance=provenance,
        )


def _read_focal_mask(read, entry):
    """Build the analytic round mask from a bundle entry and verify it.

    The analytic mask is evaluated on the sampled file's own grid (x along
    axis 1, y along axis 0, zero angle at ``CENTERX`` / ``CENTERY``) and must
    reproduce the sampled amplitude to ``MASK_CHECK_ATOL``.
    """
    analytic = entry.get("analytic")
    if not analytic:
        raise ValueError("focal_mask entry has no analytic record")
    if analytic.get("kind") != "nircamcircular":
        raise ValueError(
            f"focal_mask kind {analytic.get('kind')!r} is not supported "
            "(only 'nircamcircular')"
        )
    if analytic.get("rotation") not in (None, 0, 0.0):
        raise ValueError(
            f"focal_mask rotation {analytic.get('rotation')} is not supported"
        )
    regions = []
    for region in analytic.get("regions_in_application_order", []):
        x_range = region.get("x_range") or (None, None)
        y_range = region.get("y_range") or (None, None)
        regions.append(
            (x_range[0], x_range[1], y_range[0], y_range[1], float(region["amplitude"]))
        )
    mask = BandLimitedRoundMask(
        sigma_per_arcsec=float(analytic["sigma_per_arcsec"]),
        clip=float(analytic["j1_zero2"]),
        regions=tuple(regions),
        center_arcsec=(
            float(analytic.get("shift_x") or 0.0),
            float(analytic.get("shift_y") or 0.0),
        ),
    )
    sampled, header, _ = read(
        "focal_mask", content="amplitude_transmission", bunit="", pupil=False
    )
    for card, value in (("SIGMA", mask.sigma_per_arcsec), ("J1ZERO2", mask.clip)):
        if card in header and float(header[card]) != value:
            raise ValueError(
                f"focal_mask header {card} = {header[card]} does not match the "
                f"analytic record {value}"
            )
    step = float(header["PIXSCALE"])
    npix = sampled.shape[0]
    x = (np.arange(npix) - float(header["CENTERX"])) * step
    y = (np.arange(npix) - float(header["CENTERY"])) * step
    diff = float(
        np.abs(mask.transmission(x[np.newaxis, :], y[:, np.newaxis]) - sampled).max()
    )
    if not diff <= MASK_CHECK_ATOL:
        raise ValueError(
            f"the analytic focal mask does not reproduce the sampled mask: "
            f"max |analytic - sampled| = {diff:.3e} > {MASK_CHECK_ATOL:.0e}"
        )
    check = {
        "max_abs_diff_analytic_vs_sampled": diff,
        "sampled_npix": npix,
        "sampled_pixscale_arcsec": step,
        "sampled_wavelength_m": header.get("WAVELEN"),
        "atol": MASK_CHECK_ATOL,
    }
    return mask, check


def _focal_mask_window(config, pupil_grid, wavelength_nm, pupil_diameter_m):
    """The mask-plane window and its sample centers in arcseconds."""
    window = mask_window(
        pupil_grid,
        config.mask_oversample,
        frame=Frame(wavelength_nm, pupil_diameter_m, "circumscribed"),
        extent_lod=config.mask_extent_lod,
    )
    axis_arcsec = np.asarray(
        lambda_d_to_arcsec(grid_axis(window), wavelength_nm, pupil_diameter_m),
        dtype=float,
    )
    return window, axis_arcsec


def _focal_mask_stage(config, inputs, pupil_grid):
    """The mask-plane window, its sampled transmission and the transform pair."""
    window, theta = _focal_mask_window(
        config, pupil_grid, config.wavelength_nm, inputs.pupil_diameter_m
    )
    transform = select_mask_transform(
        pupil_grid, window, config.mask_oversample, config.mask_transform
    )
    transmission = inputs.focal_mask.transmission(
        theta[np.newaxis, :], theta[:, np.newaxis]
    )
    return FocalPlaneMask(transform=transform, transmission=like(transmission, inputs))


def _stage_enabled(flag, value, name, what):
    """Resolve a stage toggle against the presence of its input."""
    if flag == "auto":
        return value is not None
    if flag and value is None:
        raise ValueError(f"config.{name} is set but the inputs carry no {what}")
    return bool(flag)


def _stage_flags(config, inputs):
    """Resolve the four stage toggles against the inputs, on the host.

    ``"auto"`` applies a stage when its input is present; ``True`` requires the
    input; ``False`` skips the stage.

    Returns:
        A dict from toggle name to a plain ``bool``.

    Raises:
        ValueError: A toggle is ``True`` but ``inputs`` lacks its array.
    """
    present = (
        ("ote_opd", inputs.ote_opd_nm, "OTE OPD map"),
        ("focal_mask", inputs.focal_mask, "focal mask"),
        ("lyot_stop", inputs.lyot_amplitude, "Lyot stop"),
        ("si_wfe", inputs.si_opd_nm, "SI OPD"),
    )
    return {
        name: _stage_enabled(getattr(config, name), value, name, what)
        for name, value, what in present
    }


_FOCAL_MASK_STAGE = "focal_mask"
_LYOT_STOP_STAGE = "lyot_stop"
_FREE_STAGE_NAMES = (_FOCAL_MASK_STAGE, _LYOT_STOP_STAGE)


def build_nircam(
    config: NIRCamConfig, inputs: NIRCamInputs
) -> tuple[OpticalPath, Field]:
    """Build the NIRCam path and its source field.

    Stages, in order (optional ones only when applied):
    ``entrance_pupil`` (amplitude), ``ote_opd`` (pre-mask OPD),
    ``inversion`` (reflection in y), ``focal_mask`` (pupil -> mask ->
    Lyot-plane pupil, see ``FocalPlaneMask``), ``lyot_stop``, ``si_wfe``
    (SI support times the post-mask OPD phasor) and ``science_focal`` (MFT to
    the oversampled output grid). Any of them can be tapped by name in
    ``OpticalPath.propagate``; ``mask_plane_field`` gives the mask-plane
    field. With every optional stage off, the path is the no-mask path.

    Args:
        config: Wavelength, source position, stage toggles and sampling.
        inputs: The prescription arrays and pupil diameter.

    Returns:
        ``(path, field)``: the path and the entrance-plane source field to
        propagate through it. ``path.propagate(field)[0]`` is the focal field
        on ``detector_npix * oversample`` samples per side in lambda/D.

    Raises:
        ValueError: A toggle is ``True`` but ``inputs`` lacks its array, the SI
            OPD is for another wavelength, or a grid undersamples its MFT
            kernel (including a mask window wider than the full band).
    """
    wavelength_nm = config.wavelength_nm
    diameter_m = inputs.pupil_diameter_m
    amplitude = like(inputs.pupil_amplitude, inputs)
    npup = amplitude.shape[0]
    pupil_grid = PixelGrid.pupil(npup)
    n_focal = config.detector_npix * config.oversample
    focal_grid = PixelGrid.regular(
        (n_focal, n_focal), config.pixel_scale_arcsec / config.oversample, "arcsec"
    ).to_lod(wavelength_nm, Frame(wavelength_nm, diameter_m, "circumscribed"))

    stages = [
        Stage(
            "entrance_pupil",
            SampledOptic(
                transmission=amplitude, grid=pupil_grid, plane=PlaneKind.PUPIL
            ),
        )
    ]
    flags = _stage_flags(config, inputs)
    if flags["ote_opd"]:
        basis = ModeBasis(
            B=inputs.ote_opd_nm[jnp.newaxis],
            coeffs=jnp.ones(1, dtype=inputs.ote_opd_nm.dtype),
        )
        stages.append(
            Stage(
                "ote_opd", PhaseScreen(basis, pupil_grid, wavelength_nm=wavelength_nm)
            )
        )
    stages.append(Stage("inversion", CoordinateInversion(grid=pupil_grid, axis="y")))
    if flags["focal_mask"]:
        stages.append(
            Stage(_FOCAL_MASK_STAGE, _focal_mask_stage(config, inputs, pupil_grid))
        )
    if config.lyot_render != "bilinear" and not flags["lyot_stop"]:
        raise ValueError(
            f"lyot_render={config.lyot_render!r} is set but lyot_stop resolves to "
            "absent: the inputs carry no Lyot stop to render"
        )
    if flags["lyot_stop"]:
        lyot = like(inputs.lyot_amplitude, amplitude)
        if config.lyot_render == "geometric":
            stop = GeometricStop.from_sampled(lyot, pupil_grid, PlaneKind.PUPIL)
        else:
            stop = SampledOptic(
                transmission=lyot, grid=pupil_grid, plane=PlaneKind.PUPIL
            )
        stages.append(Stage(_LYOT_STOP_STAGE, stop))
    if flags["si_wfe"]:
        if not np.isclose(
            inputs.si_wavelength_nm, wavelength_nm, rtol=_WAVELENGTH_MATCH_RTOL, atol=0
        ):
            raise ValueError(
                f"the SI OPD applies at {inputs.si_wavelength_nm} nm, not at the "
                f"configured wavelength {wavelength_nm} nm"
            )
        support = (
            jnp.ones_like(inputs.si_opd_nm)
            if inputs.si_support is None
            else inputs.si_support
        )
        phase = (inputs.si_opd_nm / like(wavelength_nm, inputs.si_opd_nm)) * two_pi
        phasor = support * jnp.exp(1j * phase)
        stages.append(
            Stage(
                "si_wfe",
                SampledOptic(
                    transmission=phasor, grid=pupil_grid, plane=PlaneKind.PUPIL
                ),
            )
        )
    stages.append(
        Stage(
            "science_focal",
            Fraunhofer(pupil_grid, focal_grid, on_undersampled="raise"),
        )
    )
    path = OpticalPath(stages=tuple(stages))

    energy = jnp.sum(amplitude**2) * pupil_grid.pixel_area
    flat = Field(
        data=jnp.full(
            (npup, npup), 1.0 / jnp.sqrt(energy), dtype=complex_of(energy.real.dtype)
        ),
        grid=pupil_grid,
        plane=PlaneKind.PUPIL,
    )
    sx, sy = config.source_position_arcsec
    # The tilt is applied upstream of the y inversion, so its y component is
    # reflected here to land at +sy in the detector frame.
    position_lod = (
        float(arcsec_to_lambda_d(sx, wavelength_nm, diameter_m)),
        -float(arcsec_to_lambda_d(sy, wavelength_nm, diameter_m)),
    )
    field = point_source(flat, position_lod=position_lod)
    return path, field


def mask_plane_field(path, taps):
    """The field just after the focal mask, on the mask-plane window.

    Args:
        path: A path from ``build_nircam`` with the ``focal_mask`` stage.
        taps: The tapped fields of ``path.propagate``; must include
            ``"inversion"``, the field entering the focal mask.

    Returns:
        A focal-plane ``Field`` on the mask-plane window (lambda/D, rows y);
        ``intensity().integrated().data`` is the fraction of entrance-pupil
        energy per window sample.

    Raises:
        ValueError: The path has no focal mask or the tap is missing.
    """
    ops = {stage.name: stage.op for stage in path.stages}
    if _FOCAL_MASK_STAGE not in ops:
        raise ValueError("the path has no focal_mask stage")
    if "inversion" not in taps:
        raise ValueError(
            "tap 'inversion' (the field entering the focal mask) is needed to "
            "form the mask-plane field"
        )
    return ops[_FOCAL_MASK_STAGE].mask_plane(taps["inversion"])


def _node_tuple(values):
    return tuple(float(v) for v in values)


class NIRCamBand(eqx.Module):
    """Wavelength nodes and photon weights of a band, with per-node SI OPDs.

    The weights are relative photon weights of a stated source spectrum
    through the filter; the band path normalizes them to unit sum, so
    the band image stays a fraction of entrance-pupil energy. They do not
    establish absolute throughput.

    Attributes:
        wavelengths_nm: Node wavelengths in nanometers.
        weights: Non-negative relative weight of each node.
        si_opd_nm: Optional SI OPD at each node, ``(n_nodes, n, n)``, exit
            frame, this library's sign convention (the SI WFE is
            wavelength-dependent, so every node carries its own map).
        provenance: Where the nodes came from (source spectrum, rule, hashes).
    """

    wavelengths_nm: tuple[float, ...] = eqx.field(static=True, converter=_node_tuple)
    weights: tuple[float, ...] = eqx.field(static=True, converter=_node_tuple)
    si_opd_nm: Array | None = eqx.field(default=None, converter=optional_float_leaf)
    provenance: Mapping = eqx.field(
        static=True, default_factory=dict, converter=_Provenance
    )

    def __init__(
        self, wavelengths_nm, weights, si_opd_nm=None, provenance=None, **added
    ):
        """Assign the fields; the field converters then run as declared.

        The provenance is frozen first, so a value it refuses is reported
        with its key path before anything else walks the arguments. A
        subclass that adds fields passes them by keyword.

        Args:
            wavelengths_nm: See the class attributes.
            weights: See the class attributes.
            si_opd_nm: See the class attributes.
            provenance: See the class attributes; None records nothing.
            **added: Fields a subclass adds, by name.
        """
        self.provenance = _Provenance({} if provenance is None else provenance)
        self.wavelengths_nm = wavelengths_nm
        self.weights = weights
        self.si_opd_nm = si_opd_nm
        _init_added_fields(self, NIRCamBand, added)

    def __check_init__(self):
        """Validate the node table, the weight count and the SI cube.

        The band owns the meaning of its table: one relative, dimensionless
        weight per node, and one ``(n, n)`` SI OPD slice per node. It checks
        those here, and that there is at least one node, that every wavelength
        and weight is finite, that wavelengths are positive, weights are
        non-negative and their sum is positive. The table is plain Python
        floats fixed at construction, so every check is concrete.

        Raises:
            ValueError: No node, a weight count that differs from the node
                count, a non-finite or non-positive wavelength, a non-finite or
                negative weight, a weight sum that is not positive (each message
                names the band field and the first offending entry), or an SI
                cube that does not hold one ``(n, n)`` slice per node.
        """
        nodes, weights = self.wavelengths_nm, self.weights
        if not nodes:
            raise ValueError("a band needs at least one wavelength node")
        if len(weights) != len(nodes):
            raise ValueError(
                f"weights must match the nodes: {len(nodes)} wavelengths, "
                f"{len(weights)} weights"
            )
        for name, values in (("wavelengths_nm", nodes), ("weights", weights)):
            for i, value in enumerate(values):
                if not math.isfinite(value):
                    raise ValueError(
                        f"NIRCamBand {name} must be finite; {name}[{i}] is {value!r}"
                    )
        for i, value in enumerate(nodes):
            if not value > 0:
                raise ValueError(
                    f"NIRCamBand wavelengths_nm must be positive; "
                    f"wavelengths_nm[{i}] is {value!r}"
                )
        for i, value in enumerate(weights):
            if value < 0:
                raise ValueError(
                    f"NIRCamBand weights must be nonnegative; weights[{i}] is {value!r}"
                )
        total = sum(weights)
        if not total > 0:
            raise ValueError(
                f"NIRCamBand weights must have a positive sum; got {total!r}"
            )
        n_nodes = len(nodes)
        if self.si_opd_nm is not None and (
            self.si_opd_nm.ndim != 3 or self.si_opd_nm.shape[0] != n_nodes
        ):
            raise ValueError(
                f"si_opd_nm must hold one (n, n) slice per node ({n_nodes}), "
                f"got shape {self.si_opd_nm.shape}"
            )

    @classmethod
    def from_bundle(cls, path, nlambda):
        """Read one node set (and its SI OPD cube) from a prescription bundle.

        Bundle layout (the manifest of ``NIRCamInputs.from_bundle`` plus)::

            manifest.json  {"configuration": {
                               "filter": "<FILTER>",
                               "<filter>_nodes": {
                                   "source_spectrum": ..., "rule": ...,
                                   "sets": {"<nlambda>": {
                                       "wavelengths_m": [...],
                                       "weights": [...]}}}}}
            si_wfe_opd.fits  extension ``OPD_<FILTER>_N<nlambda>``: the SI
                             OPD cube in meters (STPSF convention), one slice
                             per node, header ``WAVE<k>`` [m] per slice

        The cube is optional (no ``si_wfe_opd`` entry gives ``si_opd_nm =
        None``); when present, its file must match the manifest sha256 and
        every ``WAVE<k>`` must equal the node wavelength. OPDs are converted
        once, as in ``NIRCamInputs.from_bundle``: ``opd_nm = -1e9 * opd_m``.

        Args:
            path: The bundle directory (containing ``manifest.json``).
            nlambda: Number of nodes of the set to read.

        Returns:
            The ``NIRCamBand`` with provenance (source spectrum, node rule,
            cube extension and file hash).

        Raises:
            FileNotFoundError: The manifest or the SI file is missing.
            ValueError: The node set is absent, or the cube does not match
                its checksum, unit, shape or node wavelengths.
        """
        bundle = _Bundle(path)
        manifest = bundle.manifest
        manifest_path = bundle.manifest_path
        configuration = manifest.get("configuration", {})
        filter_name = str(configuration.get("filter", ""))
        record = configuration.get(f"{filter_name.lower()}_nodes", {})
        sets = record.get("sets", {})
        if str(nlambda) not in sets:
            raise ValueError(
                f"{manifest_path} has no {filter_name} node set for nlambda = "
                f"{nlambda} (available: {sorted(sets)})"
            )
        node_set = sets[str(nlambda)]
        wavelengths_m = [float(w) for w in node_set["wavelengths_m"]]
        provenance = {
            "bundle_name": manifest.get("bundle_name"),
            "filter": filter_name,
            "nlambda": int(nlambda),
            "source_spectrum": record.get("source_spectrum"),
            "rule": record.get("rule"),
            "note": record.get("note"),
        }
        si_opd_nm = None
        entry = manifest.get("bundle_files", {}).get("si_wfe_opd")
        if entry is not None:
            extname = f"OPD_{filter_name.upper()}_N{nlambda}"
            loaded = bundle.fits("si_wfe_opd", (extname,))
            digest = loaded.digest
            cube_m, header = loaded.extra[extname]
            if header.get("BUNIT") != "m":
                raise ValueError(
                    f"{entry['file']} {extname}: header BUNIT = "
                    f"{header.get('BUNIT')!r}, expected 'm'"
                )
            if cube_m.ndim != 3 or cube_m.shape[0] != len(wavelengths_m):
                raise ValueError(
                    f"{entry['file']} {extname}: shape {cube_m.shape} does not "
                    f"hold {len(wavelengths_m)} node slices"
                )
            for k, wavelength_m in enumerate(wavelengths_m):
                found = header.get(f"WAVE{k}")
                if found is None or not np.isclose(
                    float(found), wavelength_m, rtol=_WAVELENGTH_MATCH_RTOL, atol=0
                ):
                    raise ValueError(
                        f"{entry['file']} {extname}: header WAVE{k} = {found} "
                        f"does not match node {k} at {wavelength_m} m"
                    )
            si_opd_nm = jnp.asarray(-m2nm * cube_m)
            provenance["si_wfe_opd_extension"] = extname
            provenance["si_wfe_opd_sha256"] = digest
        return cls(
            wavelengths_nm=[w * m2nm for w in wavelengths_m],
            weights=node_set["weights"],
            si_opd_nm=si_opd_nm,
            provenance=provenance,
        )


def build_nircam_band(config, inputs, band):
    """Build the band as one late-bound path with shared fitting seams.

    The band is one ``PolychromaticPath`` over the wavelength nodes, so a
    parameter that is shared across the band exists once. The stages whose
    data depend on the wavelength (the focal mask sampled at each node's
    lambda/D scale, the per-node SI phasor, the science output grid) use
    ``ChromaticTable`` data built exactly as ``build_nircam`` builds them
    for that node, and the fixed OTE OPD screen binds its wavelength late.
    Everything else is one object read by every node.

    Stages, in order (optional ones only when applied):
    ``entrance_pupil``, ``ote_opd``, ``ote_offset``, ``inversion``,
    ``focal_mask``, ``lyot_stop``, ``si_wfe``, ``si_offset``,
    ``science_focal``. The shared fitting leaves start at zero:

    - ``ote_offset``: ``SampledPhaseScreen`` OPD map in the entrance pupil
      (pre-mask), nanometers, same frame as the OTE OPD.
    - ``focal_mask`` (with ``mask_modes``): ``ParametricFocalMask`` with a shared
      fractional ``amplitude`` and, when enabled, ``opd_nm`` in nanometers.
      Select the amplitude with ``lambda m: m.path.stage("focal_mask").amplitude``.
    - ``si_offset``: ``SampledPhaseScreen`` OPD map in the exit pupil (post
      mask), nanometers, same frame as the SI OPD.
    - ``lyot_stop`` (when applied): ``shift_px`` ``(x, y)``, a rigid shift of the
      stop in samples: bilinear (order 1; see ``SampledOptic``) by default, or the
      C2 render of ``physicaloptix.GeometricStop`` with
      ``config.lyot_render="geometric"``.

    Select them for fitting by stage name, for example
    ``lambda m: m.path.stage("ote_offset").opd_nm``. The returned
    ``PointSource`` carries the source position.

    With every seam at zero, ``image((source,))`` equals the weighted sum of
    the images of one ``build_nircam`` path per node.

    Args:
        config: Everything but the wavelength, which each node replaces. Its
            ``source_position_arcsec`` becomes the returned source's position.
        inputs: The prescription; its SI OPD is replaced per node when
            ``band.si_opd_nm`` is given.
        band: The nodes and weights.

    Returns:
        ``(model, source)``: the ``PolychromaticPath`` (with the NIRCam y
        reflection as its source parity), planned when ``config.planned``, and the
        ``PointSource`` at the configured position.

    Raises:
        ValueError: ``mask_modes`` is set and the focal mask is absent or has
            complex design transmission, or, with ``planned``, the Lyot stop
            bounded by ``lyot_max_shift_px`` or a stage named in ``free_stages``
            resolves to absent.
    """
    if config.mask_modes is not None and not _stage_enabled(
        config.focal_mask, inputs.focal_mask, "focal_mask", "focal mask"
    ):
        raise ValueError("mask_modes is set but focal_mask resolves to absent")

    nodes = band.wavelengths_nm
    node_paths = []
    entrance = None
    for k, wavelength_nm in enumerate(nodes):
        node_config = dataclasses.replace(
            config, wavelength_nm=wavelength_nm, source_position_arcsec=(0.0, 0.0)
        )
        node_inputs = inputs
        if band.si_opd_nm is not None:
            node_inputs = dataclasses.replace(
                inputs, si_opd_nm=band.si_opd_nm[k], si_wavelength_nm=wavelength_nm
            )
        path, field = build_nircam(node_config, node_inputs)
        node_paths.append({stage.name: stage.op for stage in path.stages})
        if entrance is None:
            entrance = field
    first = node_paths[0]
    pupil_grid = first["entrance_pupil"].grid
    zero_opd = jnp.zeros_like(entrance.data.real)

    def table(name):
        return ChromaticTable(tuple(ops[name] for ops in node_paths), nodes)

    stages = [Stage("entrance_pupil", first["entrance_pupil"])]
    if "ote_opd" in first:
        stages.append(Stage("ote_opd", first["ote_opd"]))
    stages.append(Stage("ote_offset", SampledPhaseScreen(zero_opd, pupil_grid)))
    stages.append(Stage("inversion", first["inversion"]))
    if _FOCAL_MASK_STAGE in first:
        mask = table(_FOCAL_MASK_STAGE)
        if config.mask_modes is not None:
            if any(jnp.iscomplexobj(op.transmission) for op in mask.ops):
                raise ValueError("mask_modes needs a real design transmission")
            axes_arcsec = tuple(
                _focal_mask_window(config, pupil_grid, nm, inputs.pupil_diameter_m)[1]
                for nm in nodes
            )
            basis = mask_basis(
                config.mask_modes,
                axes_arcsec,
                nodes,
                center_arcsec=getattr(inputs.focal_mask, "center_arcsec", (0.0, 0.0)),
                dtype=mask.ops[0].transmission.dtype,
            )
            mask = ParametricFocalMask(mask, basis)
        stages.append(Stage(_FOCAL_MASK_STAGE, mask))
    if _LYOT_STOP_STAGE in first:
        stages.append(
            Stage(
                _LYOT_STOP_STAGE,
                dataclasses.replace(
                    first[_LYOT_STOP_STAGE], shift_px=jnp.zeros(2, dtype=zero_opd.dtype)
                ),
            )
        )
    if "si_wfe" in first:
        stages.append(Stage("si_wfe", table("si_wfe")))
    stages.append(Stage("si_offset", SampledPhaseScreen(zero_opd, pupil_grid)))
    stages.append(Stage("science_focal", table("science_focal")))
    model = PolychromaticPath(
        OpticalPath(stages=tuple(stages)),
        entrance,
        nodes,
        band.weights,
        inputs.pupil_diameter_m,
        source_parity=(1, -1),
    )
    if config.planned:
        if config.lyot_max_shift_px is not None and _LYOT_STOP_STAGE not in first:
            raise ValueError(
                "lyot_max_shift_px is set but lyot_stop resolves to absent: the "
                "inputs carry no Lyot stop, so there is nothing to bound"
            )
        absent = tuple(name for name in config.free_stages if name not in first)
        if absent:
            raise ValueError(
                f"free_stages names {absent!r}, which resolve to absent: the "
                "inputs carry no such stage, so there is nothing to free"
            )
        model = model.plan(
            PlanDomain(shift_bound_px=config.lyot_max_shift_px, free=config.free_stages)
        )
    return model, PointSource(
        like(config.source_position_arcsec, zero_opd), flux=like(1.0, zero_opd)
    )


# Inter-pixel capacitance of the ten NIRCam detectors, as the JWST calibration
# reference files record it: the deconvolution kernel that undoes the coupling,
# symmetric about the centre, as (file, centre, edge, corner) with the edge and
# corner taps negative. Context jwst_1584.pmap, reftype IPC, pedigree GROUND,
# USEAFTER 2015-10-01, one file per detector (no filter dependence).
_IPC_DECONVOLUTION = {
    "NRCA1": (
        "jwst_nircam_ipc_0026.fits",
        1.021422028541565,
        -0.005186453927308321,
        -0.0001690462086116895,
    ),
    "NRCA2": (
        "jwst_nircam_ipc_0025.fits",
        1.0228941440582275,
        -0.00551206897944212,
        -0.0002114643284585327,
    ),
    "NRCA3": (
        "jwst_nircam_ipc_0030.fits",
        1.0248963832855225,
        -0.005992230959236622,
        -0.0002318660554010421,
    ),
    "NRCA4": (
        "jwst_nircam_ipc_0021.fits",
        1.0247453451156616,
        -0.005941002629697323,
        -0.00024534622207283974,
    ),
    "NRCALONG": (
        "jwst_nircam_ipc_0028.fits",
        1.027340292930603,
        -0.006536541040986776,
        -0.00029853315209038556,
    ),
    "NRCB1": (
        "jwst_nircam_ipc_0029.fits",
        1.0224826335906982,
        -0.005417980719357729,
        -0.00020268384832888842,
    ),
    "NRCB2": (
        "jwst_nircam_ipc_0024.fits",
        1.0204411745071411,
        -0.004935708828270435,
        -0.00017459297669120133,
    ),
    "NRCB3": (
        "jwst_nircam_ipc_0022.fits",
        1.023924469947815,
        -0.005763490218669176,
        -0.00021762942196801305,
    ),
    "NRCB4": (
        "jwst_nircam_ipc_0027.fits",
        1.0249489545822144,
        -0.0060067144222557545,
        -0.00023051087919156998,
    ),
    "NRCBLONG": (
        "jwst_nircam_ipc_0023.fits",
        1.024877667427063,
        -0.005936294794082642,
        -0.00028312651556916535,
    ),
}
# Gaussian charge-diffusion width in arcseconds per channel, from the STPSF 2.2.0
# defaults (stpsf/constants.py,
# INSTRUMENT_DETECTOR_CHARGE_DIFFUSION_DEFAULT_PARAMETERS). STPSF labels them
# placeholders fitted to preliminary empirical PSFs, so they are a heuristic
# width, not a measured sensor constant. The width in detector pixels divides by
# the nominal NIRCam plate scale of the channel below (STPSF itself divides by
# the plate scale of the image it convolves).
_DIFFUSION_ARCSEC = {"SW": 0.0062, "LW": 0.018}
_PIXEL_SCALE_ARCSEC = {"SW": 0.031, "LW": 0.063}


def _ipc_coupling_kernel(centre, edge, corner):
    """Invert a symmetric 3 by 3 deconvolution kernel into a coupling kernel.

    The inverse is taken on a periodic 64 by 64 grid, where the wrap-around is
    far below roundoff for these kernels, then cropped to 3 by 3 and
    normalized to unit sum.

    Returns:
        ``(taps, dropped)``: the ``(3, 3)`` unit-sum taps and the charge
        fraction the crop removed before normalizing.
    """
    n = 64
    deconvolution = np.zeros((n, n))
    deconvolution[:3, :3] = [
        [corner, edge, corner],
        [edge, centre, edge],
        [corner, edge, corner],
    ]
    deconvolution = np.roll(deconvolution, (-1, -1), (0, 1))
    full = np.real(np.fft.ifft2(1 / np.fft.fft2(deconvolution)))
    taps = np.roll(full, (1, 1), (0, 1))[:3, :3]
    return taps / taps.sum(), float((full.sum() - taps.sum()) / full.sum())


class NIRCamPixelResponse(PixelResponse):
    """The sensor response of one NIRCam detector, with where its values came from.

    ``from_detector`` is the NIRCam builder of ``PixelResponse``. Install it on the
    detector the NIRCam builder returns (``pixel_response=`` of the detector), so
    that ``SelectedInstrument.detector_frame`` and the pixel integral of
    ``nircam_detector_rates`` apply it.

    Attributes:
        provenance: The public sources of the values and how they were reduced.
    """

    provenance: Mapping = eqx.field(
        static=True, default_factory=dict, converter=_Provenance, kw_only=True
    )

    @classmethod
    def from_detector(cls, detector, *, diffusion=True):
        """Build the response of one NIRCam detector from public documentation.

        The coupling kernel is the inverse of the JWST CRDS NIRCam IPC
        deconvolution kernel of the detector, cropped to 3 by 3 and normalized
        (the recorded ``ipc_dropped_fraction`` is what the crop removed). The
        charge-diffusion width is the STPSF 2.2.0 default of the detector's
        channel, in detector pixels. Neither is a calibrated flight value: the
        IPC file has ground pedigree and the diffusion width is a heuristic.

        Args:
            detector: CRDS detector name, ``NRCA1`` to ``NRCA4``, ``NRCALONG``,
                ``NRCB1`` to ``NRCB4`` or ``NRCBLONG``.
            diffusion: Set the diffusion width; False leaves it None.

        Returns:
            The response, with its sources in ``provenance``.

        Raises:
            ValueError: The detector name is not a NIRCam detector.
        """
        if detector not in _IPC_DECONVOLUTION:
            raise ValueError(
                f"unknown NIRCam detector {detector!r}; use one of "
                f"{sorted(_IPC_DECONVOLUTION)}"
            )
        file, centre, edge, corner = _IPC_DECONVOLUTION[detector]
        taps, dropped = _ipc_coupling_kernel(centre, edge, corner)
        channel = "LW" if detector.endswith("LONG") else "SW"
        sigma_px = _DIFFUSION_ARCSEC[channel] / _PIXEL_SCALE_ARCSEC[channel]
        provenance = {
            "detector": detector,
            "ipc_source": "JWST CRDS NIRCam IPC reference file (deconvolution kernel)",
            "ipc_file": file,
            "ipc_context": "jwst_1584.pmap",
            "ipc_pedigree": "GROUND",
            "ipc_useafter": "2015-10-01T00:00:00",
            "ipc_deconvolution_centre": centre,
            "ipc_deconvolution_edge": edge,
            "ipc_deconvolution_corner": corner,
            "ipc_reduction": "inverse on a periodic grid, cropped to 3 by 3, unit sum",
            "ipc_dropped_fraction": dropped,
        }
        if diffusion:
            provenance |= {
                "diffusion_source": "STPSF 2.2.0 constants, charge diffusion default",
                "diffusion_sigma_arcsec": _DIFFUSION_ARCSEC[channel],
                "diffusion_pixel_scale_arcsec": _PIXEL_SCALE_ARCSEC[channel],
                "diffusion_pixel_scale_note": "nominal channel plate scale",
                "diffusion_status": "placeholder fitted to preliminary empirical PSFs",
            }
        return cls(
            diffusion_sigma_px=sigma_px if diffusion else None,
            ipc_kernel=taps,
            provenance=provenance,
        )


def nircam_detector_rates(
    config,
    inputs,
    band,
    selected,
    *,
    electron_rate,
    bandpass,
    shift_px=None,
    conditions=None,
):
    """Render one source through the detector of a selected instrument.

    The band image (``build_nircam_band``) is integrated over detector pixels
    with the installed response's charge-diffusion kernel and the detector
    registration ``shift_px``, scaled by the source's electron rate, and
    passed through ``SelectedInstrument.detector_frame``, which applies the
    inter-pixel coupling. With no ``pixel_response`` installed it is the plain
    pixel sum.

    Args:
        config: The NIRCam configuration (its ``oversample`` sets the kernel).
        inputs: The prescription.
        band: The nodes and weights.
        selected: The ``SelectedInstrument`` whose detector frames the rates.
        electron_rate: Total source rate in electron/s; the image is the
            fraction of that rate per sample.
        bandpass: The ``optixstuff.Band`` the rates are labelled with.
        shift_px: Optional ``(dy, dx)`` displacement of the image content in
            detector pixels; positive moves content down and right, as in
            ``physicaloptix.sources.integrate_detector_pixels``.
        conditions: Exposure coordinates for the installed pixel records,
            passed to ``detector_frame``.

    Returns:
        Detector-frame electron ``Rates`` with the source in ``planet``,
        shaped ``(1, ny, nx)``.

    Raises:
        ValueError: The configuration's detector shape or pixel scale differs
            from the selected detector's.
    """
    detector = selected.detector
    if (config.detector_npix, config.detector_npix) != tuple(detector.shape) or not (
        math.isclose(
            config.pixel_scale_arcsec,
            detector.pixel_scale_arcsec,
            rel_tol=1e-9,
            abs_tol=0.0,
        )
    ):
        raise ValueError(
            f"the configuration renders {config.detector_npix} pixels at "
            f"{config.pixel_scale_arcsec} arcsec but the detector is "
            f"{tuple(detector.shape)} at {detector.pixel_scale_arcsec} arcsec"
        )
    model, source = build_nircam_band(config, inputs, band)
    image = model.image(source)
    response = detector.pixel_response
    kernel = None if response is None else response.subpixel_kernel(config.oversample)
    pixels = integrate_detector_pixels(
        image, config.oversample, kernel=kernel, shift_px=shift_px
    )
    rates = Rates(
        (bandpass,),
        "electron",
        planet=jnp.asarray(electron_rate, dtype=pixels.data.dtype) * pixels.data[None],
    )
    return selected.detector_frame(rates, conditions=conditions)
