"""Roman Coronagraph compact train: pupil, DM1-DM2 relay, masks, and focus.

The compact train follows the published Roman preflight compact prescription:
an entrance pupil normalized to unit total intensity, same-grid Fresnel
propagation from DM1 to DM2 and back, an optional shaped-pupil mask, a
focal-plane mask applied through matrix Fourier transforms (a direct mask for
shaped-pupil designs, a Babinet correction for hybrid-Lyot complex masks), a
Lyot stop, and a Fraunhofer transform to the image, which the prescription
then transposes.

Conventions:
    - Arrays use the prescription's integer-centered layout (center at
      ``n // 2``); :func:`proper_trim` crops and pads the same way.
    - Every stage is returned in prescription units: the physicaloptix field
      times that plane's sample spacing, so ``sum |E|**2`` is the fraction of
      entrance energy.
    - Source offsets are in lambda0/D of the design wavelength; the
      prescription tilts columns by ``source_y`` and rows by ``source_x``
      before its final transpose, so ``source_x`` lands on output columns.
    - On even pupil grids physicaloptix samples sit half a pixel from the
      prescription's; the image is corrected by the resulting known linear
      phase, so complex image fields match, not only intensities.
    - The prescription's matrix transform to the mask plane uses a ``+i``
      kernel and physicaloptix uses ``-i``, so masks are applied rotated by
      180 degrees; for odd mask arrays this is exact.
"""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from hwoutils.leaves import as_float_leaf, canonical
from hwoutils.map_coordinates import map_coordinates
from hwoutils.precision import like, precision_of
from jax.scipy.signal import fftconvolve
from jaxtyping import Array
from optixstuff.grids import Frame, PixelGrid
from physicaloptix.core import Field, PlaneKind
from physicaloptix.core.grid import grid_axis
from physicaloptix.elements import array_leaf, optional_float_leaf, optional_leaf
from physicaloptix.proper import proper_trim
from physicaloptix.sources import point_source
from physicaloptix.transforms import Fraunhofer, Fresnel

_DM_MAGNIFICATION_RTOL = 1e-6  # tol: algorithm, 1 ppm of the tabulated pitch ratio


def _actuator_leaf(values, *inputs):
    """Convert real commands with range checks at the shared input precision."""
    owners = (values, inputs)
    dtype = precision_of(owners)
    if not any(isinstance(x, jax.Array) for x in jax.tree.leaves(values)):
        values = np.asarray(values)
        if values.dtype.kind not in "fc":
            # Commands are real even when their host representation is integer.
            values = np.asarray(values, dtype=np.float64)
    return as_float_leaf(like(canonical(values, precision=dtype), owners))


def dm_surface(
    strokes_m,
    influence,
    *,
    influence_dx_m,
    influence_pitch_m,
    pitch_m,
    center_act,
    grid_npix,
    grid_dx_m,
    tilt_deg=(0.0, 0.0, 0.0),
    flip_lr=False,
):
    """Surface map of a deformable mirror on an integer-centered wavefront grid.

    Follows the prescription's DM model: actuator heights are placed on a grid
    sampled like the influence function, convolved with it, then orthographically
    projected onto the wavefront grid through the DM tilts and interpolated with
    cubic convolution (Keys, ``a = -0.5``).

    Sign: a positive height is a displacement of the facesheet into the DM
    (PROPER's ``dm_z`` convention), which delays the reflected wavefront by twice
    the height; heights measured positive away from the DM must be negated first.

    ``influence_dx_m``, ``influence_pitch_m``, ``pitch_m``, ``grid_npix``,
    ``grid_dx_m``, ``flip_lr`` and all array shapes set the computation and must
    be concrete (static under ``jax.jit``); ``strokes_m``, ``influence``,
    ``center_act`` and ``tilt_deg`` may be traced and differentiated.

    Args:
        strokes_m: Actuator heights in meters, ``(n_act_y, n_act_x)``; row index
            is y.
        influence: Influence function (unit peak for a unit actuator height), odd
            width and height, centered.
        influence_dx_m: Influence-function sample spacing as tabulated.
        influence_pitch_m: Actuator pitch the tabulated function assumes, an
            integer multiple of ``influence_dx_m``.
        pitch_m: Actuator pitch of this DM; the influence function is scaled to it.
        center_act: ``(x, y)`` of the optical axis in actuator units of the
            (flipped, if ``flip_lr``) array, the first actuator center at ``(0, 0)``.
        grid_npix: Output grid size; its center sample ``grid_npix // 2`` is the axis.
        grid_dx_m: Output sample spacing (for a pupil of ``pupil_diam_pix``
            samples across a beam of diameter ``D``, ``D / pupil_diam_pix``).
        tilt_deg: Rotations of the DM surface about x, then y, then z, in degrees
            (left-handed, origin at the axis).
        flip_lr: Mirror the actuator array and the influence function left-right;
            the center and the tilts stay in wavefront coordinates.

    Returns:
        Surface height in meters, ``(grid_npix, grid_npix)``.

    Raises:
        ValueError: If an array is not 2-D, the influence function has an even
            side, its magnification is not an integer, or it is wider than the
            nine-actuator margin of the convolution grid.
    """
    strokes = _actuator_leaf(
        strokes_m,
        influence,
        influence_dx_m,
        influence_pitch_m,
        pitch_m,
        center_act,
        grid_dx_m,
        tilt_deg,
    )
    influence = like(influence, strokes)
    if strokes.ndim != 2 or influence.ndim != 2:
        raise ValueError("strokes_m and influence must be 2-D arrays")
    if influence.shape[0] % 2 == 0 or influence.shape[1] % 2 == 0:
        raise ValueError("influence function must have odd width and height")
    ratio = influence_pitch_m / influence_dx_m
    mag = int(np.round(ratio))
    if abs(ratio - mag) > _DM_MAGNIFICATION_RTOL * ratio:
        raise ValueError(
            f"influence_pitch_m / influence_dx_m = {ratio} must be an integer"
        )
    margin = 9 * mag
    if max(influence.shape) // 2 > margin:
        raise ValueError(
            f"influence half-width {max(influence.shape) // 2} samples exceeds the "
            f"{margin}-sample margin of the convolution grid"
        )
    if flip_lr:
        strokes, influence = strokes[:, ::-1], influence[:, ::-1]
    dx_inf = influence_dx_m * pitch_m / influence_pitch_m
    ny_dm, nx_dm = strokes.shape
    nx_grid, ny_grid = nx_dm * mag + 2 * margin, ny_dm * mag + 2 * margin
    off = margin + mag // 2
    fine = jnp.zeros((ny_grid, nx_grid), dtype=strokes.dtype)
    fine = fine.at[off : off + ny_dm * mag : mag, off : off + nx_dm * mag : mag].set(
        strokes
    )
    fine = fftconvolve(fine, influence, mode="same")

    xdim = min(int(np.round(np.sqrt(2) * nx_grid * dx_inf / grid_dx_m)), grid_npix)
    ydim = min(int(np.round(np.sqrt(2) * ny_grid * dx_inf / grid_dx_m)), grid_npix)
    grid_dx_m = like(grid_dx_m, strokes)
    pitch_m = like(pitch_m, strokes)
    dx_inf = like(dx_inf, strokes)
    xc, yc = (like(c, strokes) for c in center_act)
    x = ((jnp.arange(xdim, dtype=strokes.dtype) - xdim // 2) * grid_dx_m)[None, :]
    y = ((jnp.arange(ydim, dtype=strokes.dtype) - ydim // 2) * grid_dx_m)[:, None]
    a, b, g = (jnp.deg2rad(like(t, strokes)) for t in tilt_deg)
    ca, sa, cb, sb, cg, sg = (
        jnp.cos(a),
        jnp.sin(a),
        jnp.cos(b),
        jnp.sin(b),
        jnp.cos(g),
        jnp.sin(g),
    )
    # projections of the unit square's edges through the rotation (x, y rows)
    m00, m01 = cb * cg, -cb * sg
    m10, m11 = ca * sg + sa * sb * cg, ca * cg - sa * sb * sg
    dx_dxs, dy_dxs = m00, m01
    dx_dys, dy_dys = m10, m11
    det = dx_dxs * dy_dys
    xs = (x / dx_dxs - y * dx_dys / det) / (1 - dy_dxs * dx_dys / det)
    ys = (y / dy_dys - x * dy_dxs / det) / (1 - dx_dys * dy_dxs / det)
    xdm = (xs + xc * pitch_m) / dx_inf + off
    ydm = (ys + yc * pitch_m) / dx_inf + off
    xdm, ydm = jnp.broadcast_arrays(xdm, ydm)
    values = map_coordinates(
        fine, [ydm, xdm], order=3, mode="constant", cval=jnp.zeros((), dtype=fine.dtype)
    )

    y0, x0 = grid_npix // 2 - ydim // 2, grid_npix // 2 - xdim // 2
    out = jnp.zeros((grid_npix, grid_npix), dtype=strokes.dtype)
    return out.at[y0 : y0 + ydim, x0 : x0 + xdim].set(values)


def _check_increasing(name, values):
    if any(isinstance(x, jax.core.Tracer) for x in jax.tree.leaves(values)):
        return
    v = np.asarray(values)
    if v.ndim != 1 or not v.size or not np.all(np.diff(v) > 0):
        raise ValueError(f"{name} must be a strictly increasing 1-D array")


def _voltage_array(values, ref):
    """Keep a host coordinate on the host, or a traced coordinate on device."""
    if any(isinstance(x, jax.Array) for x in jax.tree.leaves(values)):
        return like(values, ref)
    return np.asarray(values)


def _search_voltage(values, ref, *, upper):
    """Round a host search key outward and retain its residual for interpolation."""
    if isinstance(values, jax.Array):
        return values, values, jnp.zeros_like(values)
    rounded = values.astype(ref.dtype)
    direction = np.inf if upper else -np.inf
    adjust = values > rounded if upper else values < rounded
    keys = np.nextafter(
        rounded, ref.dtype.type(direction), out=rounded.copy(), where=adjust
    )
    residual = np.subtract(
        values, rounded, out=np.zeros_like(rounded), where=np.isfinite(values)
    )
    return like(keys, ref), like(rounded, ref), like(residual, ref)


def _interpolate_calibration(volts, ref, nodes, table):
    """Interpolate stroke or coupling channels with local voltage differences."""
    if len(nodes) == 1:
        return table[0]

    q, axis = _voltage_array(volts, ref), _voltage_array(nodes, ref)
    if isinstance(q, np.ndarray) and isinstance(axis, np.ndarray):
        left = np.clip(np.searchsorted(axis, q, side="right") - 1, 0, len(nodes) - 2)
        fraction = like((q - axis[left]) / np.diff(axis)[left], ref)
        below, above = q < axis[0], q > axis[-1]
    else:
        # At most one side is host data. Rounding its knots upward (or its
        # queries downward) preserves the interval chosen by a device query.
        query_key, q_high, q_tail = _search_voltage(q, ref, upper=False)
        axis_key, axis_high, axis_tail = _search_voltage(axis, ref, upper=True)
        left = jnp.clip(
            jnp.searchsorted(axis_key, query_key, side="right") - 1, 0, len(nodes) - 2
        )
        offset = (q_high - axis_high[left]) + (q_tail - axis_tail[left])
        width = np.diff(axis) if isinstance(axis, np.ndarray) else jnp.diff(axis)
        fraction = offset / like(width, ref)[left]
        below = (q_high - axis_high[0]) + (q_tail - axis_tail[0]) < 0
        above = (q_high - axis_high[-1]) + (q_tail - axis_tail[-1]) > 0
    y, x = jnp.indices(ref.shape, dtype=jnp.int32)
    shape = ref.shape + (1,) * (table.ndim - 3)
    # A strict clamp returns the tabulated endpoint. At the knot itself the
    # one-sided interpolation slope remains available to differentiation.
    fraction = jnp.where(below | above, 0, fraction).reshape(shape)
    lower, upper = table[left, y, x], table[left + 1, y, x]
    delta = upper - lower
    interpolated = jnp.where(
        fraction <= 0.5, lower + fraction * delta, upper + (fraction - 1) * delta
    )
    return jnp.where(
        below.reshape(shape),
        lower,
        jnp.where(above.reshape(shape), upper, interpolated),
    )


def volts_to_stroke(volts, *, stroke_volts, stroke_table_m, coupling_volts, coupling):
    """Actuator strokes of a voltage-driven DM from its per-actuator calibration.

    Each actuator's stroke is its calibration table interpolated at its voltage;
    a voltage-dependent 3 x 3 coupling kernel then spreads a fraction of that
    stroke onto the neighbors (the kernel center is taken as 1), and neighbors
    beyond the array edge are dropped. Interpolation is linear and clamps at the
    ends of the tables.

    Args:
        volts: Actuator voltages in volts, ``(n_act_y, n_act_x)``; row index is y.
        stroke_volts: Voltages of the stroke table in volts, ``(n_v,)``, strictly
            increasing.
        stroke_table_m: Stroke magnitude in meters at those voltages, positive
            toward the DM, relative to the 0 V surface, ``(n_v, n_act_y, n_act_x)``.
        coupling_volts: Voltages of the coupling table in volts, ``(n_c,)``,
            strictly increasing.
        coupling: Coupling kernels, ``(n_c, n_act_y, n_act_x, 3, 3)``, indexed
            ``[..., dy + 1, dx + 1]`` for the neighbor at ``(y + dy, x + dx)``.

    Returns:
        Stroke in meters, ``(n_act_y, n_act_x)``: negative for actuators that move
        toward the DM, which increasing voltage does.

    Raises:
        ValueError: If a table's shape does not match ``volts`` or its voltage
            axis is not strictly increasing.
    """
    v = _actuator_leaf(volts, stroke_volts, stroke_table_m, coupling_volts, coupling)
    if v.ndim != 2:
        raise ValueError("volts must be a 2-D array")
    ny, nx = v.shape
    n_v, n_c = len(stroke_volts), len(coupling_volts)
    stroke_table_m = like(stroke_table_m, v)
    coupling = like(coupling, v)
    if stroke_table_m.shape != (n_v, ny, nx):
        raise ValueError(f"stroke_table_m must have shape {(n_v, ny, nx)}")
    if coupling.shape != (n_c, ny, nx, 3, 3):
        raise ValueError(f"coupling must have shape {(n_c, ny, nx, 3, 3)}")
    _check_increasing("stroke_volts", stroke_volts)
    _check_increasing("coupling_volts", coupling_volts)
    stroke = _interpolate_calibration(volts, v, stroke_volts, stroke_table_m)
    c = _interpolate_calibration(volts, v, coupling_volts, coupling)
    c = c.at[:, :, 1, 1].set(1.0)
    padded = jnp.zeros((ny + 2, nx + 2), dtype=v.dtype)
    for j in range(3):
        for i in range(3):
            padded = padded.at[j : j + ny, i : i + nx].add(c[:, :, j, i] * stroke)
    return -padded[1:-1, 1:-1]


def _live_median(values, live):
    # nanquantile passes a wide NaN to its internal sort even for a typed rank.
    missing = like(jnp.nan, values)
    if not values.size:
        return missing
    valid = jnp.asarray(live, dtype=bool) & ~jnp.isnan(values)
    ordered = jnp.sort(jnp.where(valid, values, missing), axis=None)
    count = jnp.sum(valid)
    lower = ordered[jnp.maximum(count - 1, 0) // 2]
    upper = ordered[count // 2]
    # Halving a near-minimum normal can flush it to zero. Halve first only
    # when adding the operands could overflow, and preserve this order in XLA.
    half_max = float(jnp.finfo(values.dtype).max) / 2
    safe_sum = (jnp.abs(lower) <= half_max) & (jnp.abs(upper) <= half_max)
    midpoint = jnp.where(
        safe_sum,
        jax.lax.optimization_barrier(lower + upper) * 0.5,
        jax.lax.optimization_barrier(lower * 0.5) + upper * 0.5,
    )
    return jnp.where(count % 2, upper, midpoint)


def dm_strokes_from_volts(
    volts,
    *,
    stroke_volts,
    stroke_table_m,
    coupling_volts,
    coupling,
    volt_quantum,
    live,
):
    """Heights handed to :func:`dm_surface` for commanded DM voltages.

    Voltages are quantized down to the driver step, converted with
    :func:`volts_to_stroke`, referenced to zero median over the live actuators,
    and negated into :func:`dm_surface`'s convention (positive into the DM). The
    quantization passes gradients straight through, so derivatives with respect
    to ``volts`` are those of the unquantized conversion while the values are
    exactly the quantized ones. Neighbor-rule constraints are assumed already
    applied to ``volts``.

    Args:
        volts: Commanded voltages in volts, ``(n_act_y, n_act_x)``.
        stroke_volts: As in :func:`volts_to_stroke`.
        stroke_table_m: As in :func:`volts_to_stroke`.
        coupling_volts: As in :func:`volts_to_stroke`.
        coupling: As in :func:`volts_to_stroke`.
        volt_quantum: Driver voltage step in volts.
        live: Boolean mask of live actuators (neither dead nor tied), the shape
            of ``volts``.

    Returns:
        Actuator heights in meters, ``(n_act_y, n_act_x)``.

    Raises:
        ValueError: If ``live`` does not have the shape of ``volts``.
    """
    v = _actuator_leaf(
        volts, stroke_volts, stroke_table_m, coupling_volts, coupling, volt_quantum
    )
    live = jnp.asarray(live, dtype=bool)
    if live.shape != v.shape:
        raise ValueError(f"live must have the shape of volts {v.shape}")
    quantum = like(volt_quantum, v)
    step = jnp.floor(v / quantum) * quantum
    quantized = v + jax.lax.stop_gradient(step - v)
    stroke = volts_to_stroke(
        quantized,
        stroke_volts=stroke_volts,
        stroke_table_m=stroke_table_m,
        coupling_volts=coupling_volts,
        coupling=coupling,
    )
    median = _live_median(stroke, live)
    return -(stroke - median)


def dm_median_volts(volts, *, volt_quantum, live):
    """Median of the quantized voltages over live actuators.

    The flight DM model scales its bias-proportional surface-error map by this
    median. Quantization passes gradients straight through, as in
    :func:`dm_strokes_from_volts`.

    Args:
        volts: Commanded voltages in volts, ``(n_act_y, n_act_x)``.
        volt_quantum: Driver voltage step in volts.
        live: Boolean mask of live actuators, the shape of ``volts``.

    Returns:
        Scalar median of the quantized voltages in volts over the live actuators.

    Raises:
        ValueError: If ``live`` does not have the shape of ``volts``.
    """
    v = _actuator_leaf(volts, volt_quantum)
    live = jnp.asarray(live, dtype=bool)
    if live.shape != v.shape:
        raise ValueError(f"live must have the shape of volts {v.shape}")
    quantum = like(volt_quantum, v)
    step = jnp.floor(v / quantum) * quantum
    quantized = v + jax.lax.stop_gradient(step - v)
    return _live_median(quantized, live)


class RomanCompact(eqx.Module):
    """Monochromatic compact Roman coronagraph train on prescription grids.

    Attributes:
        pupil: Entrance pupil amplitude, (n_small, n_small).
        lyot: Lyot stop amplitude, (n_small, n_small).
        pupil_mask: Shaped-pupil mask on (n_big, n_big), or None.
        fpm: Focal-plane mask on its own odd grid (real for shaped-pupil designs,
            complex for hybrid-Lyot designs), or None.
        kind: 'spc' (direct focal mask) or 'hlc' (Babinet complex mask).
        n_small: Prescription grid size of the pupil and Lyot arrays.
        n_big: Prescription grid size fed to the focal-mask transform.
        pupil_diam_pix: Pupil diameter in samples.
        fpm_sampling_lod: Mask sampling in lambda/D at fpm_lam0_nm.
        fpm_lam0_nm: Wavelength in nanometers that defines the mask sampling.
        lam0_nm: Design wavelength in nanometers defining the source-offset unit.
        primary_diameter_m: Circumscribed primary diameter in meters defining focal
            lambda/D.
        beam_diameter_m: Beam diameter at DM1 in meters.
        dm_separation_m: DM1 to DM2 distance in meters.
        dm1_surface_m: DM1 surface map on (n_small, n_small) in meters, positive into
            the DM (as dm_surface returns it); the reflected wavefront is delayed by
            twice the surface. None for a flat DM.
        dm2_surface_m: DM2 surface map, with the same conventions as dm1_surface_m.
        dm1_wfe_m: Wavefront term in meters applied after the DM1 surface (the flight DM
            model's static and bias-proportional surface errors, reflected at -2x, and
            its residual astigmatism), or None.
        dm2_wfe_m: Wavefront term in meters applied after the DM2 surface, with the same
            conventions as dm1_wfe_m.
    """

    pupil: Array = eqx.field(converter=array_leaf)
    lyot: Array = eqx.field(converter=array_leaf)
    pupil_mask: Array | None = eqx.field(converter=optional_leaf)
    fpm: Array | None = eqx.field(converter=optional_leaf)
    kind: str = eqx.field(static=True)
    n_small: int = eqx.field(static=True)
    n_big: int = eqx.field(static=True)
    pupil_diam_pix: float = eqx.field(converter=float, static=True)
    fpm_sampling_lod: float = eqx.field(converter=float, static=True)
    fpm_lam0_nm: float = eqx.field(converter=float, static=True)
    lam0_nm: float = eqx.field(converter=float, static=True)
    primary_diameter_m: float = eqx.field(converter=float, static=True, default=2.4)
    beam_diameter_m: float = eqx.field(converter=float, static=True, default=0.0463)
    dm_separation_m: float = eqx.field(converter=float, static=True, default=1.0)
    dm1_surface_m: Array | None = eqx.field(default=None, converter=optional_float_leaf)
    dm2_surface_m: Array | None = eqx.field(default=None, converter=optional_float_leaf)
    dm1_wfe_m: Array | None = eqx.field(default=None, converter=optional_float_leaf)
    dm2_wfe_m: Array | None = eqx.field(default=None, converter=optional_float_leaf)

    def __check_init__(self):
        """Validate grid shapes and the mask kind."""
        if self.kind not in ("spc", "hlc"):
            raise ValueError(f"kind must be 'spc' or 'hlc', got {self.kind!r}")
        for name, arr, n in (
            ("pupil", self.pupil, self.n_small),
            ("lyot", self.lyot, self.n_small),
        ):
            if arr.shape != (n, n):
                raise ValueError(f"{name} shape {arr.shape} must be ({n}, {n})")
        if self.pupil_mask is not None and self.pupil_mask.shape != (
            self.n_big,
            self.n_big,
        ):
            raise ValueError(f"pupil_mask shape must be ({self.n_big}, {self.n_big})")
        if self.fpm is not None and (
            self.fpm.shape[0] % 2 == 0 or self.fpm.shape[0] != self.fpm.shape[1]
        ):
            raise ValueError("fpm must be a square array with an odd side")
        if self.kind == "spc" and self.fpm is not None:
            # the mask returns onto a pupil_diam_pix grid; its half-pixel
            # convention cancels the forward transform's only at equal parity
            d = self.pupil_diam_pix
            if d != int(d) or int(d) % 2 != self.n_big % 2:
                raise ValueError(
                    f"pupil_diam_pix {d} must be an integer with the parity of "
                    f"n_big {self.n_big} for a shaped-pupil focal mask"
                )
        for name in ("dm1_surface_m", "dm2_surface_m", "dm1_wfe_m", "dm2_wfe_m"):
            surface = getattr(self, name)
            if surface is not None and jnp.shape(surface) != (
                self.n_small,
                self.n_small,
            ):
                raise ValueError(
                    f"{name} shape {jnp.shape(surface)} must be "
                    f"({self.n_small}, {self.n_small})"
                )

    def _pupil_grid(self, n):
        return PixelGrid.regular((n, n), 1.0 / self.pupil_diam_pix, "pupil_diameter")

    def _as_field(self, data, n):
        return Field(data=data, grid=self._pupil_grid(n), plane=PlaneKind.PUPIL)

    def propagate(self, wavelength_nm, source_x_lod, source_y_lod, *, output_dim):
        """Propagate one monochromatic point source and return every stage.

        Args:
            wavelength_nm: Wavelength (a Python float; each value builds its own
                transforms).
            source_x_lod: Source offset along output x, in lambda0/D.
            source_y_lod: Source offset along output y, in lambda0/D.
            output_dim: Odd image size in pixels, sampled at
                ``pupil_diam_pix / n_small`` lambda/D.

        Returns:
            Dict of stage arrays in prescription units and orientation: ``entrance``,
            ``dm1``, ``dm2``, ``back_to_dm1``, ``pupil_mask`` (shaped pupil only),
            ``fpm`` (field at the mask plane before the mask), ``fpm_exit``,
            ``lyot``, ``image``.
        """
        if output_dim % 2 == 0:
            raise ValueError(
                "output_dim must be odd so output samples match the prescription grid"
            )
        wl = float(wavelength_nm)
        dx = 1.0 / self.pupil_diam_pix
        stages = {}

        field = self._as_field(
            like(self.pupil, (self, source_x_lod, source_y_lod)), self.n_small
        )
        field = Field(
            data=field.data / jnp.sqrt(field.energy()),
            grid=field.grid,
            plane=field.plane,
        )
        scale = self.lam0_nm / wl
        px = like(source_y_lod, field.data) * scale
        py = like(source_x_lod, field.data) * scale
        field = point_source(field, position_lod=(px, py))
        if self.n_small % 2 == 0:
            # the tilt is referenced to half-pixel coordinates; restore the
            # prescription's integer-centered reference (a constant phase)
            field = Field(
                data=field.data * jnp.exp(-1j * jnp.pi * dx * (px + py)),
                grid=field.grid,
                plane=field.plane,
            )
        stages["entrance"] = field.data * dx
        field = self._dm(field, self.dm1_surface_m, wl, self.dm1_wfe_m)
        stages["dm1"] = field.data * dx

        grid = self._pupil_grid(self.n_small)
        relay = Fresnel(
            grid,
            distance_m=self.dm_separation_m,
            beam_diameter_m=self.beam_diameter_m,
            wavelength_nm=wl,
            on_undersampled="record",
        )
        at_dm2 = self._dm(relay.forward(field), self.dm2_surface_m, wl, self.dm2_wfe_m)
        stages["dm2"] = at_dm2.data * dx
        field = relay.backward(at_dm2)

        field = self._as_field(proper_trim(field.data, self.n_big), self.n_big)
        stages["back_to_dm1"] = field.data * dx
        if self.pupil_mask is not None:
            field = self._as_field(field.data * self.pupil_mask, self.n_big)
            stages["pupil_mask"] = field.data * dx

        if self.fpm is not None:
            field = self._focal_mask(field, wl, stages)
        field = self._as_field(proper_trim(field.data, self.n_small), self.n_small)
        stages["fpm_exit"] = field.data * dx

        field = self._as_field(field.data * self.lyot, self.n_small)
        stages["lyot"] = field.data * dx

        du = self.pupil_diam_pix / self.n_small
        to_image = Fraunhofer(
            grid,
            PixelGrid.focal(
                output_dim, du, Frame(wl, self.primary_diameter_m, "circumscribed")
            ),
            plane_in=PlaneKind.PUPIL,
            plane_out=PlaneKind.FOCAL,
            on_undersampled="record",
            dtype=precision_of(field.data),
        )
        image = to_image.forward(field)
        data = image.data * du
        if self.n_small % 2 == 0:
            # on an even grid, physicaloptix pupil samples sit half a pixel from the
            # prescription's integer-centered samples: a known linear image phase
            u = like(grid_axis(to_image.grid_out), data)
            data = data * jnp.exp(1j * jnp.pi * dx * (u[:, None] + u[None, :]))
        stages["image"] = jnp.transpose(data)
        return stages

    def _dm(self, field, surface_m, wl, wfe_m=None):
        data = field.data
        if surface_m is not None:
            data = data * jnp.exp(
                2j * jnp.pi * 2.0 * jnp.asarray(surface_m) / (wl * 1e-9)
            )
        if wfe_m is not None:
            data = data * jnp.exp(2j * jnp.pi * jnp.asarray(wfe_m) / (wl * 1e-9))
        return Field(data=data, grid=field.grid, plane=field.plane)

    @staticmethod
    def _mask_plane_record(at_mask, pupil_grid, dout):
        """Mask-plane field in prescription units, orientation and phase reference."""
        data = (at_mask.data * dout)[::-1, ::-1]
        if pupil_grid.shape[0] % 2 == 0:
            # half-pixel pupil samples on an even grid: remove the known linear phase
            u = like(grid_axis(at_mask.grid), data)
            data = data * jnp.exp(
                -1j * jnp.pi * pupil_grid.step * (u[:, None] + u[None, :])
            )
        return data

    def _focal_mask(self, field, wl, stages):
        assert self.fpm is not None, "fpm must be present when applying a focal mask"
        fpm = like(self.fpm, field.data)
        m = fpm.shape[0]
        dout = self.fpm_sampling_lod * self.fpm_lam0_nm / wl
        focal = PixelGrid.focal(
            m, dout, Frame(wl, self.primary_diameter_m, "circumscribed")
        )
        flipped = fpm[::-1, ::-1]
        if self.kind == "spc":
            fwd = Fraunhofer(
                field.grid,
                focal,
                plane_in=PlaneKind.PUPIL,
                plane_out=PlaneKind.FOCAL,
                on_undersampled="record",
                dtype=precision_of(field.data),
            )
            at_mask = fwd.forward(field)
            stages["fpm"] = self._mask_plane_record(at_mask, field.grid, dout)
            masked = Field(
                data=at_mask.data * flipped, grid=focal, plane=PlaneKind.FOCAL
            )
            back = Fraunhofer(
                self._pupil_grid(int(self.pupil_diam_pix)),
                focal,
                plane_in=PlaneKind.PUPIL,
                plane_out=PlaneKind.FOCAL,
                on_undersampled="record",
                dtype=precision_of(field.data),
            )
            return back.backward(masked)
        clear = fpm[0, 0]
        field = Field(data=field.data * clear, grid=field.grid, plane=field.plane)
        mft = Fraunhofer(
            field.grid,
            focal,
            plane_in=PlaneKind.PUPIL,
            plane_out=PlaneKind.FOCAL,
            on_undersampled="record",
            dtype=precision_of(field.data),
        )
        at_mask = mft.forward(field)
        stages["fpm"] = self._mask_plane_record(at_mask, field.grid, dout)
        region = jnp.real(fpm) != jnp.real(clear)
        correction = jnp.where(region, fpm - 1.0, jnp.zeros((), dtype=fpm.dtype))[
            ::-1, ::-1
        ]
        back = mft.backward(
            Field(data=at_mask.data * correction, grid=focal, plane=PlaneKind.FOCAL)
        )
        return Field(data=field.data + back.data, grid=field.grid, plane=field.plane)
