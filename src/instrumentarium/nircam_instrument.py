"""NIRCam as an observation instrument: relay, stop outline, wavefront bases, detector.

``nircam_instrument`` assembles what a keyed forward model reads of one NIRCam
configuration, from public pieces and the values of an exposure header:

- ``NIRCamOptics`` implements ``optixstuff.AbstractObservationOptics``. Its relay is the
  band path of ``build_nircam_band`` with three stages swapped for the observation
  contract: the Lyot stop becomes a ``PlacedStop`` of the stop ``Outline`` at the keyed
  ``InstrumentState``, the OTE and SI wavefronts become screens that take the keyed
  OPD and instrument coefficients, and the science stage becomes an
  ``AffineFraunhofer`` evaluated on the exposure's own native grid.
- ``NIRCamInstrument.instrument`` is an ``optixstuff.Instrument`` whose detector is a
  ``chargedup.IntegratingDetector`` (box and charge diffusion, inter-pixel coupling from
  the header ALPHA and BETA, gain) and whose zero point is built from the header
  conversion values on the infinite aperture.

Frames and signs, each stated once:

- The relay reflects y once (the ``inversion`` stage). The optics declare it as
  ``entrance_from_detector = diag(1, -1)``; the caller multiplies every detector-frame
  source offset by it, and the optics apply no reflection of their own.
- The detector basis has a rotation (the clock ``Q``) and a triangular part. Every
  pupil-plane array of this instrument (the entrance amplitude, the OTE and SI maps,
  the stop outline) lives in the clocked frame, the frame whose axes are the detector
  axes rotated by ``Q``; ``AffineFraunhofer`` evaluates the exposure grid exactly
  there. The clock is a static fact of the SIAF map and is verified against every grid
  the optics are called with.
- Sky handedness is ``parity`` (the image is north up and east left, a mirror of an
  east-right frame). It is a different fact from the relay reflection.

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
import jax.numpy as jnp
import numpy as np
import optixstuff as ox
from chargedup import (
    ChargeResponse,
    CoaddedReadout,
    IntegratingDetector,
    InterpixelCapacitance,
)
from hwoutils.precision import like
from jaxtyping import Array
from optixstuff import (
    AbstractObservationOptics,
    InstrumentEpoch,
    InstrumentState,
    Outline,
    Placement,
    ReferenceAperture,
    Segment,
    ZeroPoint,
)
from optixstuff.grids import PixelGrid
from physicaloptix.core import PlaneKind
from physicaloptix.elements import (
    PlacedStop,
    RasterStopRenderer,
    TiltFreeBasis,
    tilt_free_basis,
    zernike_basis,
)
from physicaloptix.path import OpticalPath, Stage, reference_node_fractions
from physicaloptix.polychromatic import PolychromaticPath
from physicaloptix.sources import PointSource
from physicaloptix.transforms import AffineFraunhofer

from instrumentarium.nircam import (
    _RELAY_ENTRANCE_FROM_DETECTOR,
    NIRCamBand,
    build_nircam_band,
)

__all__ = [
    "NRCALONG_F444W_HEADER",
    "NIRCamHeader",
    "NIRCamInstrument",
    "NIRCamOptics",
    "lyot_outline",
    "nircam_instrument",
    "throughput_breaks_nm",
]

LYOT_FRAME = "lyot_exit"
OTE_FRAME = "entrance"

# NIRCam pixel pitch of the H2RG sensor chip assemblies, in micrometres.
PIXEL_PITCH_UM = 18.0

# Charge-diffusion width in arcseconds per channel, from the STPSF 2.2.0 defaults
# (stpsf/constants.py, INSTRUMENT_DETECTOR_CHARGE_DIFFUSION_DEFAULT_PARAMETERS). STPSF
# labels them placeholders fitted to preliminary empirical PSFs, so they are a heuristic
# prior width, not a measured sensor constant; the width in micrometres is the width in
# arcseconds over the plate scale below times the pixel pitch.
STPSF_DIFFUSION_ARCSEC = {"SW": 0.0062, "LW": 0.018}
PLATE_SCALE_ARCSEC = {"SW": 0.031, "LW": 0.063}

# Level of the stop raster that the outline follows: half transmission.
OUTLINE_LEVEL = 0.5
# A contour vertex is dropped when it lies this close to the chord of its neighbours,
# in samples.
_COLLINEAR_TOL_SAMPLES = 1e-6  # tol: algorithm, 1 ppm of a squared sample step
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
        pixel_pitch_um: Physical pixel pitch in micrometres.
        bunit: Unit of the data, ``"MJy/sr"`` for a calibrated image.
        provenance: ``(key, source)`` pairs naming where each value came from.
    """

    photmjsr: float
    pixar_sr: float
    gain_e_per_dn: float
    ipc_alpha: float
    ipc_beta: float
    pixel_pitch_um: float = PIXEL_PITCH_UM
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


# Public header and reference-file values of the F444W long-wavelength channel of
# detector NRCALONG (the module A mask 335R observations): the calibration reference
# files are named by their CRDS id.
NRCALONG_F444W_HEADER = NIRCamHeader(
    photmjsr=2.486000061,
    pixar_sr=9.20944023299612e-14,
    gain_e_per_dn=1.82,
    ipc_alpha=0.0062037,
    ipc_beta=0.0003619,
    provenance=(
        ("photmjsr", "jwst_nircam_photom_0168"),
        ("pixar_sr", "exposure header PIXAR_SR"),
        ("gain_e_per_dn", "jwst_nircam_gain_0097"),
        ("ipc_alpha", "jwst_nircam_ipc_0028 ALPHA"),
        ("ipc_beta", "jwst_nircam_ipc_0028 BETA"),
        ("pixel_pitch_um", "NIRCam H2RG sensor chip assembly pitch"),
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


def _contour_loops(values, level):
    """Closed level-set loops of a padded raster, in (column, row) sample coordinates.

    Marching squares with linear interpolation along the cell edges; an ambiguous cell
    joins the transmitting corners when its centre value is above the level.

    Args:
        values: Host array ``(ny, nx)`` whose outer ring is below ``level``.
        level: The contour level.

    Returns:
        List of ``(n, 2)`` host arrays of ``(column, row)`` vertices, each closed.
    """
    ny, nx = values.shape
    inside = values > level
    points = {}

    def vertex(r0, c0, r1, c1):
        key = (r0, c0, r1, c1) if (r0, c0) < (r1, c1) else (r1, c1, r0, c0)
        if key not in points:
            v0, v1 = values[r0, c0], values[r1, c1]
            t = (level - v0) / (v1 - v0)
            points[key] = (c0 + t * (c1 - c0), r0 + t * (r1 - r0))
        return key

    links = {}

    def join(a, b):
        links.setdefault(a, []).append(b)
        links.setdefault(b, []).append(a)

    for r in range(ny - 1):
        for c in range(nx - 1):
            tl, tr = inside[r, c], inside[r, c + 1]
            bl, br = inside[r + 1, c], inside[r + 1, c + 1]
            top = (r, c, r, c + 1) if tl != tr else None
            right = (r, c + 1, r + 1, c + 1) if tr != br else None
            bottom = (r + 1, c, r + 1, c + 1) if bl != br else None
            left = (r, c, r + 1, c) if tl != bl else None
            cut = [e for e in (top, right, bottom, left) if e is not None]
            if len(cut) == 2:
                join(vertex(*cut[0]), vertex(*cut[1]))
            elif len(cut) == 4:
                centre = 0.25 * (
                    values[r, c]
                    + values[r, c + 1]
                    + values[r + 1, c]
                    + values[r + 1, c + 1]
                )
                together = (centre > level) == bool(tl)
                if together:
                    join(vertex(*top), vertex(*left))
                    join(vertex(*bottom), vertex(*right))
                else:
                    join(vertex(*top), vertex(*right))
                    join(vertex(*bottom), vertex(*left))
    loops, seen = [], set()
    for start in links:
        if start in seen:
            continue
        chain, previous, node = [start], None, start
        seen.add(start)
        while True:
            nxt = [n for n in links[node] if n != previous]
            node_next = nxt[0] if nxt else links[node][0]
            if node_next == start:
                break
            if node_next in seen:
                break
            chain.append(node_next)
            seen.add(node_next)
            previous, node = node, node_next
        loops.append(np.array([points[k] for k in chain], dtype=np.float64))
    return loops


def _simplify(loop):
    """Drop the vertices of a closed polyline that lie on a neighbour chord."""
    keep = []
    n = len(loop)
    for i in range(n):
        p, q, r = loop[i - 1], loop[i], loop[(i + 1) % n]
        cross = (q[0] - p[0]) * (r[1] - q[1]) - (q[1] - p[1]) * (r[0] - q[0])
        if abs(cross) > _COLLINEAR_TOL_SAMPLES * max(
            float(np.hypot(*(q - p))) * float(np.hypot(*(r - q))), 1.0
        ):
            keep.append(i)
    return loop[keep]


def _bilinear(values, col, row):
    """Bilinear sample of a raster at fractional ``(col, row)`` (host)."""
    ny, nx = values.shape
    c0 = int(np.clip(np.floor(col), 0, nx - 2))
    r0 = int(np.clip(np.floor(row), 0, ny - 2))
    fc, fr = col - c0, row - r0
    return (
        values[r0, c0] * (1 - fc) * (1 - fr)
        + values[r0, c0 + 1] * fc * (1 - fr)
        + values[r0 + 1, c0] * (1 - fc) * fr
        + values[r0 + 1, c0 + 1] * fc * fr
    )


def lyot_outline(
    lyot_amplitude, pupil_diameter_m, *, frame=LYOT_FRAME, level=OUTLINE_LEVEL
):
    """The stop outline of a Lyot raster: its level-set contour, in meters.

    This is a declared reconstruction. The raster is the only public description of the
    stop, so the outline is its ``level`` contour, with linear interpolation of the
    sample values along the cell edges; a graded raster (area coverage) therefore gives
    the edge to a fraction of a sample, and a binary raster gives its staircase to half
    a sample. Loops are oriented with the transmitting side on the left (outer loops
    counterclockwise, holes clockwise), and vertices that lie on the chord of their
    neighbours are dropped.

    Args:
        lyot_amplitude: Host-readable array ``(n, n)`` of the stop transmission on the
            pupil grid of ``NIRCamInputs``, in the exit frame.
        pupil_diameter_m: Pupil diameter in meters, the extent of the raster.
        frame: Name of the outline frame; a state's placement carries the same name.
        level: Contour level between zero and one.

    Returns:
        The ``optixstuff.Outline`` in meters.

    Raises:
        ValueError: The raster is not square or holds no contour at ``level``.
    """
    raster = np.asarray(lyot_amplitude, dtype=np.float64)
    if raster.ndim != 2 or raster.shape[0] != raster.shape[1]:
        # check (invariant)
        raise ValueError(f"the stop raster must be square, got {raster.shape}")
    n = raster.shape[0]
    padded = np.pad(raster, 1)
    loops = _contour_loops(padded, level)
    if not loops:
        # check (invariant)
        raise ValueError(f"the stop raster has no contour at level {level}")
    grid = PixelGrid.pupil(n)
    (a, b), (c, d) = grid.basis
    to_m = float(pupil_diameter_m)
    placed = []
    for loop in loops:
        loop = _simplify(loop)
        col, row = loop[:, 0] - 1.0, loop[:, 1] - 1.0  # undo the pad
        dx, dy = col - grid.center_x, row - grid.center_y
        xy = np.stack([to_m * (a * dx + b * dy), to_m * (c * dx + d * dy)], axis=1)
        step = xy[1] - xy[0]
        mid = 0.5 * (xy[0] + xy[1])
        left = np.array([-step[1], step[0]]) / np.hypot(*step)
        probe = mid + 0.1 * to_m / n * left
        # Back to sample coordinates through the inverse basis, then look up the side.
        inverse = np.linalg.inv(np.array([[a, b], [c, d]]))
        pc, pr = inverse @ (probe / to_m)
        value = _bilinear(raster, pc + grid.center_x, pr + grid.center_y)
        placed.append(xy if value > level else xy[::-1])
    edges = [
        [
            Segment(tuple(p), tuple(q))
            for p, q in zip(xy, np.roll(xy, -1, axis=0), strict=True)
        ]
        for xy in placed
    ]
    return Outline.from_loops(edges, unit="m", frame=frame)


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


def _clock_of(basis, pupil_grid, pupil_diameter_m):
    """The static clock of a native basis (the rotation of its QR split)."""
    probe = PixelGrid(
        (2, 2),
        0.0,
        0.0,
        tuple(tuple(float(v) for v in row) for row in basis),
        "arcsec",
    )
    return AffineFraunhofer(pupil_grid, probe, pupil_diameter_m).clock_rad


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
        entrance_from_detector: The relay reflection, ``((1, 0), (0, -1))``.
        ote_weight_digest: Stamp of the nominal entrance amplitude the OTE basis uses.
        n_si_coeffs: Number of instrument residual coefficients.
        relay: The band path with the keyed stages in place of the fixed ones.
        nodes_nm: The wavelength nodes the relay and the zero point were built at.
        oversample: Integer refinement of the node images over the native grid.
        clock_rad: Static clock of the detector basis, radians.
        si_basis: Tilt-free SI modes ``(n_si_coeffs, n, n)`` in nanometers.
        throughput_nm: Wavelengths of the declared response table.
        throughput_response: The response table, linearly interpolated.
    """

    name: str = eqx.field(static=True)
    outline: Outline
    parity: int = eqx.field(static=True)
    pupil_xy_m: Array
    path: str = eqx.field(static=True)
    entrance_from_detector: tuple = eqx.field(static=True)
    ote_weight_digest: str = eqx.field(static=True)
    n_si_coeffs: int = eqx.field(static=True)
    relay: PolychromaticPath
    nodes_nm: tuple = eqx.field(static=True)
    oversample: int = eqx.field(static=True)
    clock_rad: float = eqx.field(static=True)
    si_basis: Array
    throughput_nm: tuple = eqx.field(static=True)
    throughput_response: tuple = eqx.field(static=True)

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
        except (TypeError, jnp.exceptions.TracerArrayConversionError):
            return  # traced nodes cannot be compared; the relay's own are used
        if nodes.shape != (len(self.nodes_nm),) or not np.allclose(
            nodes, self.nodes_nm, rtol=_NODE_MATCH_RTOL, atol=0
        ):
            # check (seam: nodes of the call against the nodes the relay was built at)
            raise ValueError(
                "the optics were built at the nodes "
                f"{self.nodes_nm} nm and are called with {tuple(nodes.tolist())}"
            )

    def _stage_ops(self, *, state, opd_nm=None, si_opd_nm=None):
        """The relay path with the stop at ``state`` and the keyed wavefronts."""
        if state.outline_digest != self.outline.digest:
            # check (seam: the keyed state against the outline of this instrument)
            raise ValueError(
                f"the state {state.name!r} places the outline "
                f"{state.outline_digest!r}, not this instrument's "
                f"{self.outline.digest!r}"
            )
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

    def _si_opd(self, si_coeffs, like_array):
        coeffs = jnp.asarray(si_coeffs, dtype=like_array.dtype)
        if self.n_si_coeffs == 0:
            return jnp.zeros(self.pupil_xy_m.shape[1:], like_array.dtype)
        return jnp.tensordot(coeffs, self.si_basis.astype(like_array.dtype), axes=1)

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
        state,
    ):
        """Unit-energy node images on the exposure grid padded and refined.

        The final stage is the affine evaluator on ``grid.refined(oversample,
        margin_px)``: the exposure's own basis, with the header mask centre as the
        optical axis and the registration as a traced displacement. The offsets are
        already on the entrance frame; the relay rotates them into the clocked frame.

        Args:
            nodes_nm: Wavelength nodes in nm; they must be the nodes of the relay.
            offsets_arcsec: Entrance-frame source offsets, shape ``(S, 2)``.
            registration_arcsec: Detector displacement of the image, shape ``(2,)``.
            grid: The native exposure grid, crop-local.
            margin_px: Native pixels of real field beyond the crop on every side.
            opd_nm: Total telescope OPD on ``pupil_xy_m``, nm.
            si_coeffs: Instrument residual coefficients, shape ``(n_si_coeffs,)``.
            state: The keyed stop state.

        Returns:
            Integral ``Image`` over ``("source", "node")`` on the refined grid.

        Raises:
            ValueError: The nodes differ from the relay's, the state places another
                outline, or the grid's clock is not the clock of this instrument.
        """
        self._check_nodes(nodes_nm)
        fine = grid.refined(self.oversample, margin_px)
        evaluator = AffineFraunhofer(
            self.relay.entrance.grid, fine, self.relay.pupil_diameter_m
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
            si_opd_nm=self._si_opd(si_coeffs, jnp.zeros((), dtype)),
        )
        stages[-1] = Stage(stages[-1].name, evaluator)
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
            np.asarray(self.nodes_nm),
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
        baseline_opd_nm: The calibrated OTE baseline map, or None.
    """

    optics: NIRCamOptics
    instrument: ox.Instrument
    quadrature: ox.Quadrature
    band: ox.Band
    header: NIRCamHeader
    ote_basis: TiltFreeBasis
    baseline_opd_nm: Array | None

    def _meter_grid(self):
        n = self.optics.pupil_xy_m.shape[-1]
        step = float(self.optics.relay.pupil_diameter_m) / n
        return PixelGrid.regular((n, n), step, "meter")

    def nominal_state(self, name="nominal"):
        """The stop state at zero placement and zero edge offset.

        Args:
            name: Key name of the state.

        Returns:
            The ``InstrumentState``.
        """
        outline = self.optics.outline
        return InstrumentState(
            Placement(frame=outline.frame),
            instrument=self.optics.name,
            outline_digest=outline.digest,
            name=name,
        )

    def ote_surface(self, coeffs=None):
        """A stamped OTE surface on the meter grid: tilt-free modes with ``coeffs``.

        Args:
            coeffs: Retained coefficients, shape ``(k,)``; zero by default.

        Returns:
            A ``physicaloptix.elements.PhaseScreen`` that can be a ``TelescopeEpoch``
            surface.
        """
        from physicaloptix.elements import PhaseScreen

        return PhaseScreen(
            self.ote_basis.mode_basis(coeffs),
            self._meter_grid(),
            wavelength_nm=self.optics.nodes_nm[0],
        )

    def baseline_surface(self):
        """The calibrated OTE baseline as a stamped surface on the meter grid.

        Returns:
            A ``PhaseScreen`` of the baseline map stamped with the nominal entrance
            weight, or None when the inputs carry no baseline.
        """
        if self.baseline_opd_nm is None:
            return None
        from physicaloptix.elements import ModeBasis, PhaseScreen

        basis = ModeBasis(
            B=self.baseline_opd_nm[None],
            coeffs=jnp.ones(1, dtype=self.baseline_opd_nm.dtype),
            weight_digest=self.optics.ote_weight_digest,
        )
        return PhaseScreen(
            basis, self._meter_grid(), wavelength_nm=self.optics.nodes_nm[0]
        )

    def si_epoch(self, coeffs, name):
        """An instrument epoch with ``coeffs`` on the SI basis.

        Args:
            coeffs: Coefficients, shape ``(n_si_coeffs,)``.
            name: Key name of the epoch.

        Returns:
            The ``InstrumentEpoch``.
        """
        return InstrumentEpoch(
            jnp.asarray(coeffs), instrument=self.optics.name, name=name
        )


def _train_digest(optics_parts):
    """A stable identifier of the optical train, from its static description."""
    text = "|".join(repr(part) for part in optics_parts)
    return hashlib.sha256(text.encode()).hexdigest()[:32]


def nircam_instrument(
    inputs,
    band,
    *,
    header,
    config,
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
    n_ote_modes=11,
    n_si_modes=11,
    channel="LW",
    diffusion_sigma_um=None,
    readout=None,
    readout_mode="",
    read_noise_e_rms=0.0,
    dark_current_e_per_pixel_s=0.0,
    stop_oversample=4,
):
    """Build the NIRCam optics, detector and zero point for one band.

    Args:
        inputs: The prescription (``NIRCamInputs``): entrance amplitude, optional
            baseline OTE OPD, focal mask, Lyot raster and SI support. A Lyot raster is
            required: the stop outline is built from it (``lyot_outline``).
        band: The observed ``optixstuff.Band``.
        header: The ``NIRCamHeader`` of calibration values.
        config: ``NIRCamConfig`` for the mask sampling and stage choices; its
            wavelength, source position, OTE toggle and plan options are overridden.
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
        n_ote_modes: Noll modes of the OTE basis before piston, tip and tilt go.
        n_si_modes: Noll modes of the SI basis before piston, tip and tilt go.
        channel: ``"SW"`` or ``"LW"``, which picks the default diffusion width.
        diffusion_sigma_um: Charge-diffusion width in micrometres; the STPSF default of
            the channel when None.
        readout: A chargedup readout law; ``CoaddedReadout`` when None.
        readout_mode: Label of the readout configuration the gain was measured for.
        read_noise_e_rms: Read noise in electrons per read.
        dark_current_e_per_pixel_s: Dark current in electrons per pixel per second.
        stop_oversample: Coverage sub-samples per axis when rasterizing the outline.

    Returns:
        The ``NIRCamInstrument``.

    Raises:
        ValueError: The inputs carry no Lyot raster, the SI map does not cover the
            nodes, or the node images would alias on the native grid.
    """
    if inputs.lyot_amplitude is None:
        # check (feature-gap: a stop without a raster has no outline source)
        raise ValueError(
            "nircam_instrument needs a Lyot raster to build the stop outline"
        )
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
    band_nodes = NIRCamBand(
        wavelengths_nm=nodes,
        weights=weights,
        si_opd_nm=None if cube is None else jnp.asarray(cube),
    )
    basis = np.asarray(basis_arcsec, dtype=np.float64)
    pixel_scale = math.sqrt(abs(float(np.linalg.det(basis))))
    config = dataclasses.replace(
        config,
        wavelength_nm=float(nodes[0]),
        pixel_scale_arcsec=pixel_scale,
        ote_opd=False,
        lyot_stop=True,
        planned=False,
        si_wfe=cube is not None,
        lyot_max_shift_px=None,
        free_stages=(),
        lyot_render="bilinear",
        source_position_arcsec=(0.0, 0.0),
    )
    model, _ = build_nircam_band(config, inputs, band_nodes)

    outline = lyot_outline(inputs.lyot_amplitude, diameter_m)
    renderer = RasterStopRenderer.from_outline(
        outline, pupil_grid, pupil_diameter_m=diameter_m, oversample=stop_oversample
    )
    clock = _clock_of(basis, pupil_grid, diameter_m)
    placeholder = PixelGrid((2, 2), 0.0, 0.0, tuple(map(tuple, basis)), "arcsec")
    stages = []
    for stage in model.path.stages:
        op = stage.op
        if stage.name == "lyot_stop":
            op = PlacedStop(
                renderer,
                outline,
                Placement(frame=outline.frame),
                pupil_grid,
                plane=PlaneKind.PUPIL,
            )
        elif stage.name == "science_focal":
            op = AffineFraunhofer(pupil_grid, placeholder, diameter_m)
        stages.append(Stage(stage.name, op))
    relay = dataclasses.replace(model, path=OpticalPath(tuple(stages)))

    # The AffineFraunhofer needs a placeholder grid only to be a valid stage; check the
    # sampling now, on a one-pixel grid of the real basis.
    probe = placeholder.refined(oversample, 0)
    cutoffs = [
        AffineFraunhofer(pupil_grid, probe, diameter_m)
        .at_wavelength(float(w))
        .optical_cutoff_cycles_per_pixel()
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
    ote_basis = tilt_free_basis(
        np.asarray(zernike_basis(pupil_grid, n_ote_modes).B), ote_weight, xy_m
    )
    support = (
        np.ones((npup, npup))
        if inputs.si_support is None
        else np.asarray(inputs.si_support, dtype=np.float64)
    )
    si_weight = np.asarray(inputs.lyot_amplitude, dtype=np.float64) * support
    si_tilt_free = tilt_free_basis(
        np.asarray(zernike_basis(pupil_grid, n_si_modes).B), si_weight, xy_m
    )

    train = _train_digest(
        (
            outline.digest,
            ote_basis.weight_digest,
            si_tilt_free.weight_digest,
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
        entrance_from_detector=_RELAY_ENTRANCE_FROM_DETECTOR,
        ote_weight_digest=ote_basis.weight_digest,
        n_si_coeffs=int(si_tilt_free.B.shape[0]),
        relay=relay,
        nodes_nm=tuple(float(w) for w in nodes),
        oversample=int(oversample),
        clock_rad=float(clock),
        si_basis=si_tilt_free.B,
        throughput_nm=tuple(float(v) for v in throughput_nm),
        throughput_response=tuple(float(v) for v in response),
    )

    if diffusion_sigma_um is None:
        diffusion_sigma_um = (
            STPSF_DIFFUSION_ARCSEC[channel]
            / PLATE_SCALE_ARCSEC[channel]
            * header.pixel_pitch_um
        )
    ipc = InterpixelCapacitance.from_kernel(header.coupling_kernel())
    detector = IntegratingDetector(
        pixel_scale_arcsec=pixel_scale,
        shape=tuple(detector_shape),
        qe=1.0,
        response=ChargeResponse(diffusion_sigma_um),
        pixel_pitch_um=(header.pixel_pitch_um, header.pixel_pitch_um),
        ipc=ipc,
        gain_e_per_dn=header.gain_e_per_dn,
        readout_mode=readout_mode,
        readout=CoaddedReadout() if readout is None else readout,
        read_noise_e_rms=read_noise_e_rms,
        dark_current_e_per_pixel_s=dark_current_e_per_pixel_s,
    )

    nominal = InstrumentState(
        Placement(frame=outline.frame),
        instrument=name,
        outline_digest=outline.digest,
        name="nominal",
    )
    r_k = np.asarray(
        optics.reference_node_fractions(nodes_nm=nodes, state=nominal),
        dtype=np.float64,
    )
    zero_point = ZeroPoint.build(
        band=band,
        aperture=ReferenceAperture("infinite", None, None, name),
        nodes_nm=jnp.asarray(nodes),
        weights_nm=jnp.asarray(weights),
        response=optics.response_at(jnp.asarray(nodes)),
        reference_node_fractions=r_k,
        pixel_solid_angle_sr=header.pixar_sr,
        photmjsr=header.photmjsr,
        gain=header.gain_e_per_dn,
        data_unit=header.bunit,
        provenance=tuple((str(k), str(v)) for k, v in header.provenance),
        path=train,
        readout=readout_mode,
    )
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
        baseline_opd_nm=baseline,
    )
