"""The prescription of JWST NIRCam, its mask regions and the reader of its bundle.

``NIRCamInputs`` holds what describes the channel: the entrance pupil, the two
measured paths, the round band-limited mask, the Lyot stop and the support of the
instrument's surface. ``instrumentarium.nircam_optics`` builds the camera from it.

Frames and signs:

- The pupil amplitude and the telescope's path are in the entrance-pupil frame
  (+x = +V2, +y = +V3, rows are y). The optic turns them by the aperture's
  V3IdlYAngle before reflecting y. The Lyot stop, the instrument's path and
  its support, and the mask center are in the instrument frame after reflection.
- Paths held by ``NIRCamInputs`` are nanometers of accumulated optical path (a
  positive value is a delayed wavefront), phasor ``exp(+2j pi opd / lambda)``,
  forward kernel ``exp(-2j pi u x)``, an implied ``exp(-i omega t)`` time
  dependence. STPSF (POPPY) instead writes paths in the Wyant-Creath sense, a
  positive value being an advanced wavefront, and represents fields with an
  ``exp(+i omega t)`` time dependence (forward kernel ``exp(+2j pi u x)``, the same
  phasor). The same surface error therefore carries opposite signs in the two, and
  the images agree for matching geometry. ``NIRCamInputs.from_bundle`` converts each
  STPSF path once, at the import: ``opd_nm = -1e9 * opd_m``. Real amplitude
  transmissions (pupil, mask, stop, support) are the same in both and are used as
  given.
"""

import hashlib
import json
import math
from collections.abc import Mapping
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import NamedTuple

import equinox as eqx
import jax.numpy as jnp
import numpy as np
from hwoutils.constants import arcsec2mas, m2nm
from hwoutils.leaves import as_float_leaf, as_leaf, optional
from hwoutils.provenance import file_sha256
from hwoutils.radial import get_center
from jaxtyping import Array
from physicaloptix.elements import (
    BandLimitedRoundMask,
    MaskRegion,
)

from instrumentarium.jwst_files import _stpsf_opd_m_to_nm

STPSF_PHASOR = "exp(+i*2*pi*OPD/lambda)"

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
        digest = file_sha256(file_path)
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


@dataclass(frozen=True, init=False, eq=False, repr=False)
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

    Attributes:
        pairs: The frozen ``(key, value)`` pairs in key order.

    Raises:
        TypeError: If a key is not a ``str`` or a value is of a type the
            record does not hold; the message names the key.
        ValueError: If a float is NaN or infinite; the message names the key.
    """

    pairs: tuple

    def __init__(self, items=(), *, _path="provenance"):
        data = dict(items)
        for key in data:
            if type(key) is not str:
                raise TypeError(
                    f"{_path} has the key {key!r} of type {type(key).__name__}; "
                    "provenance keys are strings"
                )
        pairs = tuple((k, _freeze(data[k], f"{_path}[{k!r}]")) for k in sorted(data))
        object.__setattr__(self, "pairs", pairs)

    @cached_property
    def _lookup(self):
        return dict(self.pairs)

    @cached_property
    def _key(self):
        return tuple((k, _canonical(v)) for k, v in self.pairs)

    def __getitem__(self, key):
        return self._lookup[key]

    def __iter__(self):
        return (k for k, _ in self.pairs)

    def __len__(self):
        return len(self.pairs)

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
        return {k: _thaw(v) for k, v in self.pairs}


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
        v3_idl_y_angle_deg: SIAF V3IdlYAngle in degrees from V3 to ideal +y.
            Required to build the optic. Give zero explicitly for aligned axes
            or for comparison with STPSF's unrotated OVERSAMP image.
    """

    pupil_amplitude: Array = eqx.field(converter=as_leaf)
    pupil_diameter_m: float = eqx.field(static=True)
    ote_opd_nm: Array | None = eqx.field(
        default=None, converter=optional(as_float_leaf)
    )
    focal_mask: eqx.Module | None = None
    lyot_amplitude: Array | None = eqx.field(default=None, converter=optional(as_leaf))
    si_opd_nm: Array | None = eqx.field(default=None, converter=optional(as_float_leaf))
    si_support: Array | None = eqx.field(default=None, converter=optional(as_leaf))
    si_wavelength_nm: float | None = eqx.field(static=True, default=None)
    provenance: Mapping = eqx.field(
        static=True, default_factory=dict, converter=_Provenance
    )
    v3_idl_y_angle_deg: float | None = eqx.field(static=True, default=None)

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
        *,
        v3_idl_y_angle_deg=None,
    ):
        """Assign the fields; the field converters then run as declared.

        The provenance is frozen first, so a value it refuses is reported
        with its key path before anything else walks the arguments.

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
            v3_idl_y_angle_deg: See the class attributes.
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
        self.v3_idl_y_angle_deg = (
            None if v3_idl_y_angle_deg is None else float(v3_idl_y_angle_deg)
        )

    def __check_init__(self):
        """Validate array shapes, pupil diameter, and aperture angle."""
        if self.v3_idl_y_angle_deg is not None and not math.isfinite(
            self.v3_idl_y_angle_deg
        ):
            raise ValueError("v3_idl_y_angle_deg (V3I_YANG) must be finite")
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
    def from_bundle(cls, path, *, header=None, v3_idl_y_angle_deg=None):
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
        grid. Tiles share that origin (+x along columns, +y along rows).
        The largest absolute amplitude error over all tiles is recorded and
        must not exceed the larger of ``MASK_CHECK_ATOL`` and 64 machine epsilons.

        OPDs are converted once, here, from STPSF's convention to this
        library's (see the module docstring): ``opd_nm = -1e9 * opd_m``.
        Amplitude arrays and orientations are used as given.

        Args:
            path: The bundle directory (containing ``manifest.json``).
            header: Exposure header from ``open_nircam_file``, including SCI.
                Reads the aperture angle from ``V3I_YANG``.
            v3_idl_y_angle_deg: SIAF angle in degrees for use without a file,
                for example ``SUB320A335R.v3_idl_y_angle_deg``. Without either
                source the bundle can be inspected but cannot build an optic.

        Returns:
            The ``NIRCamInputs`` with provenance recording the bundle name,
            the manifest hashes, each file's header and the focal-mask check.
            A complex header value is recorded as
            ``{"real": float, "imag": float}``, so the record stays
            JSON-ready.

        Raises:
            FileNotFoundError: A manifest or listed file is missing.
            ValueError: The header lacks the angle, both sources are supplied,
                or a checksum, unit, grid, convention or mask check fails.
        """
        if header is not None:
            if v3_idl_y_angle_deg is not None:
                raise ValueError("give header or v3_idl_y_angle_deg, not both")
            if header.get("V3I_YANG") is None:
                raise ValueError("the exposure header has no V3I_YANG")
            v3_idl_y_angle_deg = header["V3I_YANG"]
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
                "NPIX": (header.get("NPIX"), npix),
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
            opd_nm = _stpsf_opd_m_to_nm(opd_m)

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
            si_opd_nm = _stpsf_opd_m_to_nm(si_m)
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
            v3_idl_y_angle_deg=v3_idl_y_angle_deg,
        )


# A region edge the bundle leaves open is placed far beyond any mask window.
_OPEN_EDGE_ARCSEC = 1.0e3


def mask_region(x_lo, x_hi, y_lo, y_hi, amplitude):
    """A rectangular mask region from bounds in arcsec, a bound of None left open.

    Args:
        x_lo: Left edge in arcsec relative to the mask centre, or None.
        x_hi: Right edge in arcsec, or None.
        y_lo: Lower edge in arcsec, or None.
        y_hi: Upper edge in arcsec, or None.
        amplitude: Amplitude transmission inside the region.

    Returns:
        The ``physicaloptix.elements.MaskRegion`` of the rectangle; an open edge sits
        at ``_OPEN_EDGE_ARCSEC``.
    """
    edges = [
        (-_OPEN_EDGE_ARCSEC if i % 2 == 0 else _OPEN_EDGE_ARCSEC) if v is None else v
        for i, v in enumerate((x_lo, x_hi, y_lo, y_hi))
    ]
    return MaskRegion.box(*(float(e) * arcsec2mas for e in edges), amplitude)


_MASK_TILE = 512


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
            mask_region(
                x_range[0],
                x_range[1],
                y_range[0],
                y_range[1],
                float(region["amplitude"]),
            )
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
        if card not in header or float(header[card]) != value:
            raise ValueError(
                f"focal_mask header {card} = {header.get(card)} does not match the "
                f"analytic record {value}"
            )
    step = float(header["PIXSCALE"])
    npix = sampled.shape[0]
    if not npix:
        raise ValueError("expected a nonempty focal mask")
    x = (np.arange(npix) - float(header["CENTERX"])) * step
    y = (np.arange(npix) - float(header["CENTERY"])) * step
    diff = 0.0
    for row in range(0, npix, _MASK_TILE):
        rows = slice(row, row + _MASK_TILE)
        for col in range(0, npix, _MASK_TILE):
            cols = slice(col, col + _MASK_TILE)
            values = mask.transmission(x[None, cols], y[rows, None])
            error = np.abs(np.asarray(values) - sampled[rows, cols]).max()
            diff = float(np.maximum(diff, error))
    # The profile evaluates at the working precision.
    atol = max(MASK_CHECK_ATOL, 64.0 * float(jnp.finfo(values.dtype).eps))
    if not diff <= atol:
        raise ValueError(
            f"the analytic focal mask does not reproduce the sampled mask: "
            f"max |analytic - sampled| = {diff:.3e} > {atol:.0e}"
        )
    check = {
        "max_abs_diff_analytic_vs_sampled": diff,
        "sampled_npix": npix,
        "sampled_pixscale_arcsec": step,
        "sampled_wavelength_m": header.get("WAVELEN"),
        "atol": atol,
    }
    return mask, check
