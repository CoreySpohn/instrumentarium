"""NIRCam as an observation instrument: relay, stop outline, wavefront bases, detector.

``nircam_instrument`` assembles what a keyed forward model reads of one NIRCam
configuration, from public pieces and the values of an exposure header:

- ``NIRCamOptics`` implements ``optixstuff.AbstractObservationOptics``. Its relay is the
  band path of ``nircam._nircam_relay`` with the keyed stages in place: the Lyot stop
  is a ``PlacedStop`` of the stop ``Outline`` at the keyed ``InstrumentState``,
  the OTE and SI wavefronts become screens that take the keyed OPD and instrument
  coefficients, and the science stage is an ``AffineFraunhofer`` evaluated on the
  exposure's own native grid, appended at each call.
- ``NIRCamInstrument.instrument`` is an ``optixstuff.Instrument`` whose detector is a
  ``chargedup.IntegratingDetector`` (box and charge diffusion, inter-pixel coupling from
  the header ALPHA and BETA, gain) and whose zero point is built from the header
  conversion values on the infinite aperture.

Frames and signs, each stated once:

- The relay reflects y once (the ``inversion`` stage). The relay path owns that map
  (``entrance_from_detector = diag(1, -1)``) and applies it to the detector-frame
  source offsets; neither the optics nor the caller reflect anything.
- The detector basis has a rotation (the clock ``Q``, that of the second pixel axis
  from +y, ``_pupil_clock``) and a triangular part. Every
  pupil-plane array of this instrument (the entrance amplitude, the OTE and SI maps,
  the stop outline) lives in the clocked frame, the frame whose axes are the detector
  axes rotated by ``Q``; ``AffineFraunhofer`` evaluates the exposure grid exactly
  there. The clock is a static fact of the SIAF map and is verified against every grid
  the optics are called with.
- Sky handedness is ``parity`` (the image is north up and east left, a mirror of an
  east-right frame). It is a different fact from the relay reflection.

Wavefront leaves. Each wavefront is tilt-free low-order modes plus, optionally, a
coloured full-grid drift map: white coordinates on the pupil grid pushed through a
declared linear colouring (``TiltFreeColouring``, piston, tip and tilt removed under
the fixed nominal weight, the retained white coordinates keeping their unit prior).
The OTE side is a ``WavefrontSurface`` (leaves ``basis.coeffs`` and ``drift_coeffs``);
the SI side is ``InstrumentEpoch.si_coeffs`` (the low-order coefficients) and
``InstrumentEpoch.si_drift_coeffs`` (the retained drift coordinates).

Declared reconstructions. A measured quantity enters at the wavelength nodes through a
stated rule, never silently: the SI map is the linear interpolation in wavelength of
the measured cube inside its range (a node outside it is refused), the throughput is
the linear interpolation of its table, and the stop outline is the level-one-half
contour of the shipped stop raster (``lyot_outline``), so the outline reproduces that
raster to the sub-sample accuracy of the contour (``RASTER_MATCH_RTOL`` in the tests)
and nothing finer.
"""

import dataclasses
import hashlib
import math

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import optixstuff as ox
from chargedup import (
    ChargeResponse,
    CoaddedReadout,
    IntegratingDetector,
    InterpixelCapacitance,
)
from coronagraphoto.observatory import ZeroPoint as MeasuredZeroPoint
from hwoutils.constants import nm2um
from hwoutils.conversions import mjy_per_sr_to_jy
from hwoutils.leaves import as_float_leaf
from hwoutils.precision import like
from jaxtyping import Array, ArrayLike
from optixstuff import (
    AbstractObservationOptics,
    AbstractStampedOpdSurface,
    InstrumentState,
    Outline,
    Placement,
    ReferenceAperture,
    Segment,
    ZeroPoint,
)
from optixstuff.grids import PixelGrid
from optixstuff.spectral import Transmission
from physicaloptix.core import PlaneKind
from physicaloptix.elements import (
    GeometricStopRenderer,
    ModeBasis,
    PhaseScreen,
    PlacedStop,
    TiltFreeBasis,
    TiltFreeColouring,
    contour_loops,
    tilt_free_basis,
    tilt_free_colouring,
    zernike_basis,
)
from physicaloptix.path import OpticalPath, Stage, reference_node_fractions
from physicaloptix.polychromatic import PolychromaticPath
from physicaloptix.sources import PointSource
from physicaloptix.transforms import AffineFraunhofer

from instrumentarium.nircam import (
    _RELAY_ENTRANCE_FROM_DETECTOR,
    MaskSampling,
    NIRCamBand,
    _nircam_relay,
    _stpsf_disk_diameter,
)

__all__ = [
    "NRCALONG_F444W_MASK335R_HEADER",
    "NIRCamHeader",
    "NIRCamInstrument",
    "NIRCamOptics",
    "WavefrontSurface",
    "lyot_outline",
    "nircam_instrument",
    "nircam_zero_point",
    "throughput_breaks_nm",
]

LYOT_FRAME = "lyot_exit"

# NIRCam pixel pitch of the H2RG sensor chip assemblies, in micrometres.
PIXEL_PITCH_UM = 18.0
# STPSF 2.2.0 long-wavelength charge-diffusion width and plate scale, in arcseconds
# (stpsf/constants.py, INSTRUMENT_DETECTOR_CHARGE_DIFFUSION_DEFAULT_PARAMETERS).
STPSF_DIFFUSION_ARCSEC_LW = 0.018
PLATE_SCALE_ARCSEC_LW = 0.063

# Diameter of the circle around the telescope's pupil, the unit disk of STPSF's modes.
_TELESCOPE_DIAMETER_M = 6.603464
# Tilt by the wedge of the round and bar masks, for the short and the long channel: the
# range in nm that the source gives for the curve, and the coefficients of Noll mode 3
# in nm against micrometers, highest power first. From ctilt_short and ctilt_long of
# NIRCamFieldAndWavelengthDependentAberration in
# https://github.com/spacetelescope/stpsf/blob/develop/stpsf/optics.py
_WEDGE_CURVES_NM = (
    ((1700.0, 2300.0), (-1620.3792, 3240.7584)),
    # Fitted up to 4500 nm. STPSF uses it for F460M and F480M too, and so does this.
    ((2500.0, 5000.0), (-134.9596, 1939.0256, -8683.2786, 12515.1242)),
)

_NODE_MATCH_RTOL = 1e-6  # tol: algorithm, node match, float32 epsilon is 1.2e-7
_CLOCK_MATCH_ATOL = 1e-9  # tol: algorithm, radians, two factorizations of one basis


@dataclasses.dataclass(frozen=True)
class NIRCamHeader:
    """The calibration values one exposure header carries, with their sources.

    Attributes:
        photmjsr: Header ``PHOTMJSR``, MJy per steradian per data number per second.
        pixar_sr: Header ``PIXAR_SR``, the nominal pixel solid angle in steradians.
        gain_e_per_dn: Detector gain in electrons per data number.
        ipc_alpha: Nearest-neighbour inter-pixel coupling fraction (CRDS ``ALPHA``).
        ipc_beta: Diagonal-neighbour coupling fraction (CRDS ``BETA``).
        diffusion_sigma_um: Charge-diffusion width in micrometres.
        pixel_pitch_um: Physical pixel pitch in micrometres.
        read_noise_e_rms: Read noise in electrons per read.
        dark_current_e_per_pixel_s: Dark current in electrons per pixel per second.
        bunit: Unit of the data, ``"MJy/sr"`` for a calibrated image.
        provenance: ``(key, source)`` pairs naming where each value came from.
    """

    photmjsr: float
    pixar_sr: float
    gain_e_per_dn: float
    ipc_alpha: float
    ipc_beta: float
    diffusion_sigma_um: float
    pixel_pitch_um: float = PIXEL_PITCH_UM
    read_noise_e_rms: float = 0.0
    dark_current_e_per_pixel_s: float = 0.0
    bunit: str = "MJy/sr"
    provenance: tuple = ()

    def coupling_kernel(self):
        """The forward 3 by 3 coupling kernel, summing to one.

        Returns:
            Host array: ``alpha`` on the four edge neighbours, ``beta`` on the four
            corner neighbours, the rest on the centre tap.
        """
        a, b = self.ipc_alpha, self.ipc_beta
        return np.array([[b, a, b], [a, 1.0 - 4.0 * a - 4.0 * b, a], [b, a, b]])


# Public header and reference-file values of filter F444W on detector NRCALONG, for the
# subarray SUB320A335R behind the mask 335R and its Lyot stop. The reference files are
# named by their CRDS id. PHOTMJSR was measured through that stop. The clear pupil has
# another value, and with this one an optic without a stop makes a source too faint.
NRCALONG_F444W_MASK335R_HEADER = NIRCamHeader(
    photmjsr=2.486000061,
    pixar_sr=9.20944023299612e-14,
    gain_e_per_dn=1.82,
    ipc_alpha=0.0062037,
    ipc_beta=0.0003619,
    diffusion_sigma_um=STPSF_DIFFUSION_ARCSEC_LW
    / PLATE_SCALE_ARCSEC_LW
    * PIXEL_PITCH_UM,
    provenance=(
        ("photmjsr", "jwst_nircam_photom_0168"),
        ("pixar_sr", "exposure header PIXAR_SR"),
        ("gain_e_per_dn", "jwst_nircam_gain_0097"),
        ("ipc_alpha", "jwst_nircam_ipc_0028 ALPHA"),
        ("ipc_beta", "jwst_nircam_ipc_0028 BETA"),
        (
            "diffusion_sigma_um",
            "STPSF 2.2.0 long-wavelength default, 0.018 arcsec over the 0.063 arcsec "
            "plate scale times the pitch; a placeholder STPSF fitted to preliminary "
            "empirical PSFs, a heuristic prior and not a measured sensor constant",
        ),
        ("pixel_pitch_um", "NIRCam H2RG sensor chip assembly pitch"),
        ("read_noise_e_rms", "not modelled: zero"),
        ("dark_current_e_per_pixel_s", "not modelled: zero"),
    ),
)


def throughput_breaks_nm(wavelengths_nm, response, *, kink_rtol=1e-3):
    """Interior knots of a tabulated response where its slope changes.

    A quadrature piece must not straddle a kink of the response or its Gauss-Legendre
    accuracy is lost, so the kinks are declared as breaks. A knot is a kink when the
    slope on its two sides differs by more than ``kink_rtol`` of the largest slope.

    Args:
        wavelengths_nm: Increasing table wavelengths in nanometers.
        response: Table values, same shape.
        kink_rtol: Relative slope change that makes a knot a break.

    Returns:
        Host array of the break wavelengths in nm.
    """
    x = np.asarray(wavelengths_nm, dtype=np.float64)
    y = np.asarray(response, dtype=np.float64)
    slope = np.diff(y) / np.diff(x)
    scale = max(float(np.max(np.abs(slope))), np.finfo(np.float64).tiny)
    jump = np.abs(np.diff(slope)) > kink_rtol * scale
    return x[1:-1][jump]


def _pupil_clock(basis_arcsec):
    """Return the turn of the pupil on a detector with these pixel axes, in radians.

    It is the angle of the second pixel axis from +y, ``atan2(-b, d)`` for the basis
    ``((a, b), (c, d))``. In the SIAF the ideal y axis of an aperture is that axis
    (V3IdlYAngle equals V3SciYAngle), and the pixels are slanted along the first.
    """
    (_, along), (_, up) = basis_arcsec
    return math.atan2(-float(along), float(up))


def lyot_outline(lyot_amplitude, pupil_diameter_m):
    """The stop outline of a Lyot raster: its level-one-half contour, in meters.

    This is a declared reconstruction. The raster is the only public description of the
    stop, so the outline is its half-transmission contour as
    ``physicaloptix.contour_loops`` draws it, with linear interpolation of the sample
    values along the cell edges; a graded raster (area coverage) therefore gives the
    edge to a fraction of a sample, and a binary raster gives its staircase to half a
    sample. Loops run with the transmitting side on the left (outer loops
    counterclockwise, holes clockwise).

    Args:
        lyot_amplitude: Host-readable array ``(n, n)`` of the stop transmission on the
            pupil grid of ``NIRCamInputs``, in the exit frame.
        pupil_diameter_m: Pupil diameter in meters, the extent of the raster.

    Returns:
        The ``optixstuff.Outline`` in meters, in the ``"lyot_exit"`` frame.

    Raises:
        ValueError: The raster is not square or holds no contour.
    """
    raster = np.asarray(lyot_amplitude, dtype=np.float64)
    if raster.ndim != 2 or raster.shape[0] != raster.shape[1]:
        # check (invariant)
        raise ValueError(f"the stop raster must be square, got {raster.shape}")
    n = raster.shape[0]
    loops = contour_loops(np.pad(raster, 1))
    if not loops:
        # check (invariant)
        raise ValueError("the stop raster has no contour at half transmission")
    grid = PixelGrid.pupil(n)
    (a, b), (c, d) = grid.basis  # the identity scaled by 1 / n: it keeps orientation
    to_m = float(pupil_diameter_m)
    edges = []
    for loop in loops:
        dx, dy = loop[:, 0] - 1.0 - grid.center_x, loop[:, 1] - 1.0 - grid.center_y
        xy = np.stack([to_m * (a * dx + b * dy), to_m * (c * dx + d * dy)], axis=1)
        edges.append(
            [
                Segment(tuple(p), tuple(q))
                for p, q in zip(xy, np.roll(xy, -1, axis=0), strict=True)
            ]
        )
    return Outline.from_loops(edges, unit="m", frame=LYOT_FRAME)


def _interp_cube(wavelengths_nm, cube, nodes_nm):
    """Linear interpolation of a measured cube to the nodes, inside its range only."""
    w = np.asarray(wavelengths_nm, dtype=np.float64)
    nodes = np.asarray(nodes_nm, dtype=np.float64)
    if nodes.min() < w.min() or nodes.max() > w.max():
        # check (feature-gap: the SI map is never extrapolated)
        raise ValueError(
            f"the SI map is measured over {w.min()} to {w.max()} nm; the band nodes "
            f"reach {nodes.min()} to {nodes.max()} nm and the map is not extrapolated"
        )
    cube = np.asarray(cube, dtype=np.float64)
    out = np.empty((len(nodes), *cube.shape[1:]))
    for k, node in enumerate(nodes):
        j = int(np.clip(np.searchsorted(w, node) - 1, 0, len(w) - 2))
        t = (node - w[j]) / (w[j + 1] - w[j])
        out[k] = (1 - t) * cube[j] + t * cube[j + 1]
    return out


def _si_wedge_correction_nm(pupil, diameter_m, reference_nm, band, response):
    """Path in nm that moves the tilt of a coronagraph's wedge to the mean of a band.

    Args:
        pupil: Grid of the pupil.
        diameter_m: Width of that grid in meters.
        reference_nm: Wavelength at which the maps have no tilt from the wedge.
        band: The band, which the response has to cover.
        response: Relative electrons per photon.
    """
    if not response.low_nm <= band.low_nm <= band.high_nm <= response.high_nm:
        raise ValueError(
            f"the response covers {response.low_nm} to {response.high_nm} nm and not "
            f"all of {band}; give the response of this filter"
        )
    mean_nm = band.center_nm
    if band.width_nm > 0:
        knots_nm = response.wavelength_nm.nm
        inside = (knots_nm > band.low_nm) & (knots_nm < band.high_nm)
        knots_nm = np.r_[band.low_nm, knots_nm[inside], band.high_nm]
        values = np.asarray(response(knots_nm))
        if not np.any(values):
            raise ValueError(
                f"the response is zero over {band}; give the response of this filter"
            )
        mean_nm = float(Transmission(knots_nm, values).mean_nm)
    first, last = sorted((reference_nm, mean_nm))
    curve = [c for (low, high), c in _WEDGE_CURVES_NM if low <= first <= last <= high]
    if not curve:
        raise ValueError(
            f"no curve of the wedge leads from {reference_nm} nm to the mean of the "
            f"band, {mean_nm:.0f} nm. They hold for 1700 to 2300 nm (reference 2100) "
            "and 2500 to 5000 nm (reference 3350). Give si_tilt_reference_nm=None for "
            "maps that are referred to the band"
        )
    ref, mean = np.polyval(curve[0], np.array([reference_nm, mean_nm]) * nm2um)
    # The imported path has the opposite sign to STPSF. Noll mode 3 is 2 y on the unit
    # disk, and a wedge has no edge there. The frame is the detector's, behind the
    # reflection.
    y = np.asarray(pupil.coordinates()[1]) * diameter_m / (_TELESCOPE_DIAMETER_M / 2)
    return (mean - ref) * 2 * y


def _drift_size(colouring):
    """Number of retained white coordinates of a drift colouring (0 for None)."""
    if colouring is None:
        return 0
    return int(colouring.weight.size) - colouring.n_removed


class WavefrontSurface(AbstractStampedOpdSurface):
    """A tilt-free OPD surface: low-order modes plus an optional coloured drift map.

    ``opd() = basis.coeffs . basis.B + drift(drift_coeffs)``. Both parts are tilt free
    under the same nominal weight, so the stamp is one digest. The drift coordinates
    are retained white coordinates with a unit prior; the colouring supplies the
    covariance of the map.

    Attributes:
        basis: Tilt-free low-order ``ModeBasis`` (nm per unit coefficient).
        drift: The coloured drift map, or None for a surface of modes only.
        drift_coeffs: Retained white coordinates of the drift map, shape ``(d,)``;
            empty when there is no drift.
        grid: Pupil grid in meters the maps are sampled on.
    """

    basis: ModeBasis
    drift: TiltFreeColouring | None
    drift_coeffs: Array = eqx.field(converter=as_float_leaf)
    grid: PixelGrid

    def __check_init__(self):
        """Pair the drift with the basis' weight and size its coordinates."""
        if self.drift is not None and self.drift.weight_digest != self.weight_digest:
            # check (invariant: both parts are tilt free under one weight)
            raise ValueError("the drift map and the modes use different pupil weights")
        if self.drift_coeffs.shape != (_drift_size(self.drift),):
            # check (invariant: the coordinates of the colouring)
            raise ValueError(
                f"drift_coeffs has shape {self.drift_coeffs.shape}; the drift map "
                f"keeps {_drift_size(self.drift)} white coordinates"
            )

    @property
    def weight_digest(self) -> str:
        """Digest of the pupil weight both parts were made tilt free under."""
        return self.basis.weight_digest or ""

    def opd(self):
        """The modes plus the drift map.

        Returns:
            The OPD in nm, shape ``grid.shape``.
        """
        opd = self.basis.opd()
        if self.drift is not None:
            opd = opd + self.drift(self.drift_coeffs.astype(opd.dtype)).astype(
                opd.dtype
            )
        return opd


class NIRCamOptics(AbstractObservationOptics):
    """The NIRCam builder of the observation forward model.

    Everything here is static data of the instrument: the relay is built once at the
    quadrature nodes, and the stop outline, the clock and the wavefront bases do not
    change with a fit. The keyed state, the wavefront and the instrument coefficients
    arrive as arguments of ``node_fractions``.

    Attributes:
        name: Name of the instrument configuration.
        outline: The stop outline every ``InstrumentState`` of this instrument places.
        parity: Detector handedness, -1 or +1.
        pupil_xy_m: Coordinates ``(2, n, n)`` in meters of the pupil samples the
            telescope surfaces are evaluated on.
        path: Identifier of the optical train the zero point was built for.
        placement_qualified: The placement coordinates the stop renderer has passed a
            reference test for (its ``qualified`` list).
        ote_weight_digest: Stamp of the nominal entrance amplitude the OTE basis uses.
        n_si_coeffs: Number of tilt-free instrument modes.
        n_si_drift_coeffs: Number of retained white coordinates of the SI drift map.
        relay: The band path with the keyed stages in place of the fixed ones; it ends
            at the SI stage, and its ``wavelengths_nm`` are the nodes the relay and the
            zero point were built at.
        oversample: Integer refinement of the node images over the native grid.
        clock_rad: Static clock of the detector basis, radians.
        si_basis: Tilt-free SI modes ``(m, n, n)`` in nanometers.
        si_drift: The coloured SI drift map, or None.
        throughput_nm: Wavelengths of the declared response table.
        throughput_response: The response table, linearly interpolated.
    """

    name: str = eqx.field(static=True)
    outline: Outline
    parity: int = eqx.field(static=True)
    pupil_xy_m: Array
    path: str = eqx.field(static=True)
    placement_qualified: tuple = eqx.field(static=True)
    ote_weight_digest: str = eqx.field(static=True)
    n_si_coeffs: int = eqx.field(static=True)
    n_si_drift_coeffs: int = eqx.field(static=True)
    relay: PolychromaticPath
    oversample: int = eqx.field(static=True)
    clock_rad: float = eqx.field(static=True)
    si_basis: Array
    si_drift: TiltFreeColouring | None
    throughput_nm: tuple = eqx.field(static=True)
    throughput_response: tuple = eqx.field(static=True)

    def nominal_state(self, name="nominal"):
        """The stop state at zero placement and zero edge offset.

        Args:
            name: Key name of the state.

        Returns:
            The ``InstrumentState``.
        """
        outline = self.outline
        return InstrumentState(
            Placement(frame=outline.frame),
            instrument=self.name,
            outline_digest=outline.digest,
            name=name,
        )

    def response_at(self, nodes_nm):
        """The declared response table, linearly interpolated at the nodes.

        Args:
            nodes_nm: Wavelength nodes in nm, shape ``(Q,)``.

        Returns:
            Relative response, shape ``(Q,)``.
        """
        nodes = jnp.asarray(nodes_nm)
        return jnp.interp(
            nodes,
            like(self.throughput_nm, nodes),
            like(self.throughput_response, nodes),
        )

    def _check_nodes(self, nodes_nm):
        """Refuse nodes other than the ones the relay was built at (concrete only)."""
        try:
            nodes = np.asarray(nodes_nm, dtype=np.float64)
        except (TypeError, jax.errors.TracerArrayConversionError):
            return  # traced nodes cannot be compared; the relay's own are used
        built = self.relay.wavelengths_nm
        if nodes.shape != (len(built),) or not np.allclose(
            nodes, built, rtol=_NODE_MATCH_RTOL, atol=0
        ):
            # check (seam: nodes of the call against the nodes the relay was built at)
            raise ValueError(
                "the optics were built at the nodes "
                f"{built} nm and are called with {tuple(nodes.tolist())}"
            )

    def _stage_ops(self, *, state, opd_nm=None, si_opd_nm=None):
        """The relay path with the stop at ``state`` and the keyed wavefronts."""
        stages = []
        for stage in self.relay.path.stages:
            op = stage.op
            if stage.name == "lyot_stop":
                op = dataclasses.replace(
                    op, placement=state.placement, edge_offset_m=state.edge_offset_m
                )
            elif stage.name == "ote_offset" and opd_nm is not None:
                op = dataclasses.replace(op, opd_nm=opd_nm)
            elif stage.name == "si_offset" and si_opd_nm is not None:
                op = dataclasses.replace(op, opd_nm=si_opd_nm)
            stages.append(Stage(stage.name, op))
        return stages

    def _si_opd(self, si_coeffs, si_drift_coeffs, like_array):
        dtype = like_array.dtype
        coeffs = jnp.asarray(si_coeffs, dtype=dtype)
        opd = jnp.tensordot(coeffs, self.si_basis.astype(dtype), axes=1)
        if self.si_drift is not None:
            drift = jnp.asarray(si_drift_coeffs, dtype=dtype)
            opd = opd + self.si_drift(drift).astype(dtype)
        return opd

    def node_fractions(
        self,
        *,
        nodes_nm,
        offsets_arcsec,
        registration_arcsec,
        grid,
        margin_px,
        opd_nm,
        si_coeffs,
        si_drift_coeffs,
        state,
    ):
        """Unit-energy node images on the exposure grid padded and refined.

        The final stage is the affine evaluator on ``grid.refined(oversample,
        margin_px)``: the exposure's own basis, with the header mask centre as the
        optical axis and the registration as a traced displacement. The offsets are on
        the detector frame; the relay applies its own reflection and the clock.

        Args:
            nodes_nm: Wavelength nodes in nm; they must be the nodes of the relay.
            offsets_arcsec: Detector-frame source offsets, shape ``(S, 2)``.
            registration_arcsec: Detector displacement of the image, shape ``(2,)``.
            grid: The native exposure grid, crop-local.
            margin_px: Native pixels of real field beyond the crop on every side.
            opd_nm: Total telescope OPD on ``pupil_xy_m``, nm.
            si_coeffs: Instrument mode coefficients, shape ``(n_si_coeffs,)``.
            si_drift_coeffs: Retained white coordinates of the SI drift map, shape
                ``(n_si_drift_coeffs,)``.
            state: The keyed stop state.

        Returns:
            Integral ``Image`` over ``("source", "node")`` on the refined grid.

        Raises:
            ValueError: The nodes differ from the relay's or the grid's clock is not the
                clock of this instrument.
        """
        self._check_nodes(nodes_nm)
        fine = grid.refined(self.oversample, margin_px)
        evaluator = AffineFraunhofer(
            self.relay.entrance.grid,
            fine,
            self.relay.pupil_diameter_m,
            clock=self.clock_rad,
        )
        if not math.isclose(
            evaluator.clock_rad, self.clock_rad, rel_tol=0, abs_tol=_CLOCK_MATCH_ATOL
        ):
            # check (seam: the exposure grid clock against the clock of the SI map)
            raise ValueError(
                f"the grid has the clock {evaluator.clock_rad} rad but the optics "
                f"were built for {self.clock_rad} rad"
            )
        offsets = jnp.asarray(offsets_arcsec)
        dtype = jnp.result_type(offsets, opd_nm)
        stages = self._stage_ops(
            state=state,
            opd_nm=jnp.asarray(opd_nm, dtype),
            si_opd_nm=self._si_opd(si_coeffs, si_drift_coeffs, jnp.zeros((), dtype)),
        )
        stages.append(Stage("science_focal", evaluator))
        model = dataclasses.replace(self.relay, path=OpticalPath(tuple(stages)))
        sources = [PointSource(offsets[i]) for i in range(offsets.shape[0])]
        return model.node_fractions(
            sources, jnp.asarray(registration_arcsec, dtype), chunk=64
        )

    def reference_node_fractions(self, *, nodes_nm, state):
        """Fraction of entrance energy kept by the stop and the SI support, mask out.

        Args:
            nodes_nm: Wavelength nodes in nm; they must be the nodes of the relay.
            state: The stop state, with its placement and edge offset.

        Returns:
            Fractions, shape ``(Q,)``, traced in the state.
        """
        self._check_nodes(nodes_nm)
        stages = self._stage_ops(state=state)
        names = [s.name for s in stages]
        through = "si_wfe" if "si_wfe" in names else "lyot_stop"
        without = ("focal_mask",) if "focal_mask" in names else ()
        return reference_node_fractions(
            OpticalPath(tuple(stages)),
            self.relay.entrance,
            np.asarray(self.relay.wavelengths_nm),
            through=through,
            without=without,
        )


@dataclasses.dataclass(frozen=True)
class NIRCamInstrument:
    """What ``nircam_instrument`` builds: the optics, the instrument record and bases.

    Attributes:
        optics: The builder of the observation forward model.
        instrument: The ``optixstuff.Instrument``: chargedup detector and zero point.
        quadrature: The band rule the optics, the zero point and the sampling share.
        band: The observed band.
        header: The calibration values everything was built from.
        ote_basis: Tilt-free OTE modes on the nominal entrance amplitude.
        ote_drift: The coloured OTE drift map on the same weight, or None.
        baseline_opd_nm: The calibrated OTE baseline map, or None.
    """

    optics: NIRCamOptics
    instrument: ox.Instrument
    quadrature: ox.Quadrature
    band: ox.Band
    header: NIRCamHeader
    ote_basis: TiltFreeBasis
    ote_drift: TiltFreeColouring | None
    baseline_opd_nm: Array | None

    def _meter_grid(self):
        n = self.optics.pupil_xy_m.shape[-1]
        step = float(self.optics.relay.pupil_diameter_m) / n
        return PixelGrid.regular((n, n), step, "meter")

    def ote_surface(self, coeffs=None, drift_coeffs=None):
        """A stamped OTE surface on the meter grid: tilt-free modes and drift map.

        Args:
            coeffs: Retained mode coefficients, shape ``(k,)``; zero by default.
            drift_coeffs: Retained white coordinates of the drift map, shape ``(d,)``
                with ``d`` zero when the instrument was built without a drift map;
                zero by default.

        Returns:
            A ``WavefrontSurface`` that can be a ``TelescopeEpoch`` surface.
        """
        basis = self.ote_basis.mode_basis(coeffs)
        if drift_coeffs is None:
            drift_coeffs = jnp.zeros(_drift_size(self.ote_drift), basis.B.dtype)
        return WavefrontSurface(basis, self.ote_drift, drift_coeffs, self._meter_grid())

    def baseline_surface(self):
        """The calibrated OTE baseline as a stamped surface on the meter grid.

        Returns:
            A ``PhaseScreen`` of the baseline map stamped with the nominal entrance
            weight, or None when the inputs carry no baseline.
        """
        if self.baseline_opd_nm is None:
            return None
        basis = ModeBasis(
            B=self.baseline_opd_nm[None],
            coeffs=jnp.ones(1, dtype=self.baseline_opd_nm.dtype),
            weight_digest=self.optics.ote_weight_digest,
        )
        return PhaseScreen(
            basis,
            self._meter_grid(),
            wavelength_nm=self.optics.relay.wavelengths_nm[0],
        )


def _train_digest(optics_parts):
    """A stable identifier of the optical train, from its static description."""
    text = "|".join(repr(part) for part in optics_parts)
    return hashlib.sha256(text.encode()).hexdigest()[:32]


def _wavefront(modes, weight, xy_m, drift):
    """Project the modes and optional drift under the same nominal pupil weight."""
    basis = tilt_free_basis(modes, weight, xy_m)
    colouring = None if drift is None else tilt_free_colouring(drift, weight, xy_m)
    return basis, colouring


# The largest diffusion width that a fit may try, over the width of the header. It
# sizes the margin of real light around the pixels.
_DIFFUSION_ROOM = 1.5


def _detector(header, pixel_scale, detector_shape, readout, **changes):
    """Build the charge response and readout from the detector calibration."""
    ipc = InterpixelCapacitance.from_kernel(header.coupling_kernel())
    settings = dict(
        pixel_scale_arcsec=pixel_scale,
        shape=tuple(detector_shape),
        qe=1.0,
        response=ChargeResponse(
            header.diffusion_sigma_um,
            max_sigma_um=_DIFFUSION_ROOM * header.diffusion_sigma_um,
        ),
        pixel_pitch_um=(header.pixel_pitch_um, header.pixel_pitch_um),
        ipc=ipc,
        gain_e_per_dn=header.gain_e_per_dn,
        readout=CoaddedReadout() if readout is None else readout,
        read_noise_e_rms=header.read_noise_e_rms,
        dark_current_e_per_pixel_s=header.dark_current_e_per_pixel_s,
    )
    return IntegratingDetector(**(settings | changes))


def _zero_point(optics, detector, header, band, nodes, weights):
    """Calibrate the nominal optical train at the band quadrature nodes."""
    nominal = optics.nominal_state()
    r_k = np.asarray(
        optics.reference_node_fractions(nodes_nm=nodes, state=nominal),
        dtype=np.float64,
    )
    return ZeroPoint.build(
        band=band,
        aperture=ReferenceAperture("infinite", None, None, optics.name),
        nodes_nm=jnp.asarray(nodes),
        weights_nm=jnp.asarray(weights),
        response=optics.response_at(jnp.asarray(nodes)),
        reference_node_fractions=r_k,
        pixel_solid_angle_sr=header.pixar_sr,
        photmjsr=header.photmjsr,
        gain=detector.gain_e_per_dn,
        data_unit=header.bunit,
        provenance=tuple((str(k), str(v)) for k, v in header.provenance),
        path=optics.path,
        readout=detector.readout.label,
    )


def nircam_zero_point(
    calibration: NIRCamHeader,
    detector: IntegratingDetector,
    relative_response: Transmission,
    *,
    fraction_passed: ArrayLike | None,
) -> MeasuredZeroPoint:
    """Return the electrons per second of a source of 1 Jy, all pixels together.

    Args:
        calibration: PHOTMJSR and PIXAR_SR. PHOTMJSR may be newer than the one in a
            frame, which only undoes what was done to that file.
        detector: From ``nircam_frames.nircam_detector``. It holds the gain.
        relative_response: Relative electrons per photon against wavelength.
        fraction_passed: Share of the light that the pupil stop passed when PHOTMJSR was
            measured, or None if PHOTMJSR is corrected for the stop.

    Returns:
        The gain of a ``coronagraphoto.observatory.Instrument``.
    """
    jy_per_dn = mjy_per_sr_to_jy(calibration.photmjsr, calibration.pixar_sr)
    rate = detector.hardware.gain_e_per_dn / jy_per_dn
    return MeasuredZeroPoint(rate, relative_response, fraction_passed)


def nircam_instrument(
    inputs,
    band,
    *,
    header,
    lyot_amplitude,
    throughput,
    basis_arcsec,
    detector_shape=(2048, 2048),
    name="nircam",
    order=7,
    field_lod=0.0,
    breaks_nm=None,
    oversample=2,
    parity=-1,
    si_map=None,
    si_tilt_reference_nm,
    n_ote_modes=11,
    n_si_modes=11,
    ote_drift=None,
    si_drift=None,
    readout=None,
    sampling=None,
):
    """Build the NIRCam optics, detector and zero point for one band.

    Args:
        inputs: The prescription (``NIRCamInputs``): entrance amplitude, optional
            baseline OTE OPD, focal mask and SI support. The stop comes from
            ``lyot_amplitude`` and the SI map from ``si_map`` or ``inputs.si_opd_nm``.
        band: The observed ``optixstuff.Band``.
        header: The ``NIRCamHeader`` of calibration values, including the detector's
            diffusion width, read noise and dark current.
        lyot_amplitude: Host-readable Lyot-stop raster ``(n, n)`` on the pupil grid of
            ``inputs``, in the exit frame. The stop outline is its half-transmission
            contour (``lyot_outline``) and its product with the SI support weights the
            SI basis.
        throughput: ``(wavelengths_nm, response)`` of the relative system response over
            the band; it includes the detector quantum efficiency and, by declaration,
            not the Lyot pupil. It is interpolated linearly. Photon response.
        basis_arcsec: The native detector basis ``((a, b), (c, d))`` in arcsec per
            pixel (the SIAF map); its clock is the static clock of the instrument.
        detector_shape: Full detector shape ``(ny, nx)``.
        name: Name of the instrument configuration.
        order: Quadrature nodes per piece of the band.
        field_lod: Largest separation in lambda/D at which the response is read; it
            sets the node count through the band rule.
        breaks_nm: Extra quadrature breaks; the response kinks are always declared.
        oversample: Refinement of the node images over the native pixel; it must keep
            the optical cutoff below Nyquist at the shortest node.
        parity: Detector handedness, -1 (north up, east left) or +1.
        si_map: Optional measured SI OPD as ``(wavelengths_nm, cube_nm)``, linearly
            interpolated to the nodes inside its range. Otherwise ``inputs.si_opd_nm``
            is taken as achromatic OPD.
        si_tilt_reference_nm: Reference wavelength of the STPSF coronagraphic
            wedge tilt in either SI input, 3350 nm in the long channel and 2100 nm
            in the short one. The same tilt correction at the
            photon-response-weighted band mean is added to every node. It has no
            default. Use None for
            a map already referenced to the band or measured without the wedge. It
            is not used without a focal mask.
        n_ote_modes: Noll modes of the OTE basis before piston, tip and tilt go.
        n_si_modes: Noll modes of the SI basis before piston, tip and tilt go.
        ote_drift: Optional linear colouring of the OTE drift map: a function from a
            white map ``(n, n)`` on the pupil grid to the map in nm, in the clocked
            pupil frame (for example a ``StationaryGaussianField`` colouring). It must
            be injective on white maps. The map is made tilt free under the nominal
            entrance amplitude and its retained coordinates keep the unit prior.
        si_drift: The same for the SI drift map, tilt free under the SI weight.
        readout: A chargedup readout law; ``CoaddedReadout`` when None. Its label is
            stamped on the zero point.
        sampling: The ``MaskSampling`` of the focal-plane mask; ``MaskSampling()``
            when None.

    Returns:
        The ``NIRCamInstrument``.

    Raises:
        ValueError: The SI map does not cover the nodes, or the node images would
            alias on the native grid.
    """
    diameter_m = inputs.pupil_diameter_m
    npup = inputs.pupil_amplitude.shape[0]
    pupil_grid = PixelGrid.pupil(npup)
    throughput_nm, response = (np.asarray(v, dtype=np.float64) for v in throughput)

    breaks = np.asarray(
        np.concatenate(
            [
                throughput_breaks_nm(throughput_nm, response),
                np.ravel(() if breaks_nm is None else breaks_nm),
            ]
        )
    )
    quadrature = ox.Quadrature.build(
        (band,), order=order, breaks_nm=breaks, field_lod=field_lod
    )
    nodes = np.asarray(quadrature.nodes_nm[0], dtype=np.float64)
    weights = np.asarray(quadrature.weights_nm[0], dtype=np.float64)

    if si_map is not None:
        cube = _interp_cube(*si_map, nodes)
    elif inputs.si_opd_nm is not None:
        cube = np.broadcast_to(np.asarray(inputs.si_opd_nm), (len(nodes), npup, npup))
    else:
        cube = None
    # The wedge belongs to the coronagraph.
    wedge = inputs.focal_mask is not None and si_tilt_reference_nm is not None
    if cube is not None and wedge:
        table = Transmission(throughput_nm, response)
        cube = cube + _si_wedge_correction_nm(
            pupil_grid, diameter_m, si_tilt_reference_nm, band, table
        )
    band_nodes = NIRCamBand(
        wavelengths_nm=nodes,
        weights=weights,
        si_opd_nm=None if cube is None else jnp.asarray(cube),
    )
    basis = np.asarray(basis_arcsec, dtype=np.float64)
    pixel_scale = math.sqrt(abs(float(np.linalg.det(basis))))
    outline = lyot_outline(lyot_amplitude, diameter_m)
    renderer = GeometricStopRenderer.from_outline(
        outline, pupil_grid, pupil_diameter_m=diameter_m
    )
    # One probe evaluator on a one-pixel grid of the real basis: it states the static
    # clock and checks the sampling now; the science stage is appended per call.
    probe_grid = PixelGrid((2, 2), 0.0, 0.0, tuple(map(tuple, basis)), "arcsec")
    probe = AffineFraunhofer(
        pupil_grid,
        probe_grid.refined(oversample, 0),
        diameter_m,
        clock=_pupil_clock(basis),
    )
    clock = probe.clock_rad
    stop = PlacedStop(
        renderer,
        outline,
        Placement(frame=outline.frame),
        pupil_grid,
        plane=PlaneKind.PUPIL,
    )
    relay = _nircam_relay(
        inputs, band_nodes, MaskSampling() if sampling is None else sampling, stop
    )

    cutoffs = [
        probe.at_wavelength(float(w)).optical_cutoff_cycles_per_pixel()
        for w in (nodes.min(), nodes.max())
    ]
    if not np.all(np.max(cutoffs, axis=0) < 0.5):
        # check (invariant: aliasing of the node images)
        raise ValueError(
            f"oversample={oversample} leaves the optical cutoff "
            f"{np.max(cutoffs, axis=0)} cycles per sample at or above Nyquist"
        )

    # Wavefront bases, tilt free under their fixed nominal weights.
    meter_grid = PixelGrid.regular((npup, npup), diameter_m / npup, "meter")
    xy_m = np.stack([np.asarray(c) for c in meter_grid.coordinates()])
    ote_weight = np.asarray(inputs.pupil_amplitude, dtype=np.float64)
    if min(n_ote_modes, n_si_modes) < 1:
        raise ValueError("n_ote_modes and n_si_modes must both be positive")
    modes = zernike_basis(
        pupil_grid, max(n_ote_modes, n_si_modes), diameter=_stpsf_disk_diameter(npup)
    ).B
    # Piston, tip and tilt belong to the pointing. Beyond the disk they are held and no
    # planes, so on a pupil that is lit there they would stay as modes.
    modes = modes.at[:3].set(0)
    ote_basis, ote_colouring = _wavefront(
        modes[:n_ote_modes], ote_weight, xy_m, ote_drift
    )
    support = (
        np.ones((npup, npup))
        if inputs.si_support is None
        else np.asarray(inputs.si_support, dtype=np.float64)
    )
    si_weight = np.asarray(lyot_amplitude, dtype=np.float64) * support
    si_basis, si_colouring = _wavefront(modes[:n_si_modes], si_weight, xy_m, si_drift)

    train = _train_digest(
        (
            outline.digest,
            ote_basis.weight_digest,
            si_basis.weight_digest,
            tuple(nodes.tolist()),
            _RELAY_ENTRANCE_FROM_DETECTOR,
            round(clock, 12),
            npup,
            diameter_m,
        )
    )
    optics = NIRCamOptics(
        name=name,
        outline=outline,
        parity=parity,
        pupil_xy_m=jnp.asarray(xy_m),
        path=train,
        placement_qualified=tuple(renderer.qualified),
        ote_weight_digest=ote_basis.weight_digest,
        n_si_coeffs=int(si_basis.B.shape[0]),
        n_si_drift_coeffs=_drift_size(si_colouring),
        relay=relay,
        oversample=int(oversample),
        clock_rad=float(clock),
        si_basis=si_basis.B,
        si_drift=si_colouring,
        throughput_nm=tuple(float(v) for v in throughput_nm),
        throughput_response=tuple(float(v) for v in response),
    )

    detector = _detector(header, pixel_scale, detector_shape, readout)
    zero_point = _zero_point(optics, detector, header, band, nodes, weights)
    instrument = ox.Instrument(name, detector=detector, zero_points=(zero_point,))
    baseline = (
        None
        if inputs.ote_opd_nm is None
        else jnp.asarray(inputs.ote_opd_nm, dtype=ote_basis.B.dtype)
    )
    return NIRCamInstrument(
        optics=optics,
        instrument=instrument,
        quadrature=quadrature,
        band=band,
        header=header,
        ote_basis=ote_basis,
        ote_drift=ote_colouring,
        baseline_opd_nm=baseline,
    )
