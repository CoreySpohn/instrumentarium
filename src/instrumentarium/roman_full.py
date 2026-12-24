"""Roman Coronagraph full preflight train on PROPER-style propagation grids.

The full train is described as an ordered list of steps (plain tuples):

- ``("propagate", dz_m, name, to_plane)``: a propagation, tapped as ``name``
  (repeated names get ``#2``, ``#3``...);
- ``("lens", fl_m)``: a thin lens (positive converges);
- ``("multiply", key)``: multiply by ``arrays[key]``;
- ``("wavefront", key)``: add the optical path difference ``arrays[key]`` (m);
- ``("normalize",)``: normalize the field to unit total intensity;
- ``("dm", key, geometry)``: a deformable-mirror surface from the actuator
  heights ``arrays[key]`` and influence function ``arrays[key + "_influence"]``,
  with ``geometry`` the static :func:`~instrumentarium.roman.dm_surface`
  arguments as ``(name, value)`` pairs; the wavefront is delayed by twice it;
- ``("hlc_fpm", fpm_key, mask_key, fpm_sampling_m)``: a hybrid-Lyot focal mask
  applied through matrix Fourier transforms (Babinet form, the correction only
  where ``arrays[mask_key]`` is 1);
- ``("spc_fpm", fpm_key, fpm_sampling_m, n_mft)``: a shaped-pupil focal mask.

:func:`compile_train` walks the steps with a Gaussian pilot beam and fixes every
propagation's array operations and every plane's sample spacing (PROPER's
convention, Krist 2007); :class:`RomanFull` runs the fixed program in JAX. Arrays
that depend on a plane's spacing (surface error maps, a field stop, DM surface
error terms) are built by the caller from the beam ``compile_train`` reports for
their step, with :func:`resample_map`, :func:`ellipse_mask` and :func:`noll_z6`
(PROPER's conventions). Fields and arrays are integer-centered at ``n // 2``.

The schedule is fixed per wavelength, so the model is differentiable with respect
to array values (DM heights, maps, masks) but not wavelength or distances. A DM
wavefront term built from commanded voltages (the bias-proportional map scales with
their median) is an array like any other: it does not follow later changes to the
DM heights.
"""

from collections.abc import Callable, Mapping, Sequence
from typing import NamedTuple

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from hwoutils.constants import nm2m
from hwoutils.leaves import canonical, is_traced
from hwoutils.precision import complex_of, float_dtype, like, precision_of
from jaxtyping import Array, ArrayLike
from physicaloptix.elements import array_leaf, noll_zernike
from physicaloptix.proper import (
    PilotBeam,
    ellipse_mask,
    fft_backward,
    fft_forward,
    mft2,
    noll_z6,
    plan_lens,
    plan_propagate,
    proper_trim,
    resample_map,
    run_ops,
    shift_center,
    szoom_weights,
)

from instrumentarium.roman import _roman_tilt, dm_surface

__all__ = [
    "POLARIZATION_PAIRS",
    "PilotBeam",
    "RomanFull",
    "TrainPlan",
    "compile_train",
    "detector_image",
    "ellipse_mask",
    "noll_z6",
    "plan_lens",
    "plan_propagate",
    "polarization_maps",
    "polarization_pair_maps",
    "resample_map",
    "source_tilt",
    "unpolarized_intensity",
]

POLARIZATION_PAIRS: tuple[int, ...] = (-2, -1, 1, 2)
_WEIGHT_SUM_TOL = 1e-12  # tol: algorithm, host sum-to-one check on four weights


class TrainPlan(NamedTuple):
    """A compiled train.

    Attributes:
        program: The fixed program (static).
        beams: The pilot beam in force when each step runs.
        taps: Unique tap names, one per propagation, in order.
        final: The pilot beam after the last step.
    """

    program: tuple
    beams: tuple
    taps: tuple
    final: PilotBeam


def compile_train(steps, *, lam_m, n, beam_diameter_m, pupil_diam_pix):
    """Resolve a step list into a fixed program on PROPER's grids.

    Args:
        steps: The step list (see the module docstring).
        lam_m: Wavelength.
        n: PixelGrid size (even).
        beam_diameter_m: Entrance beam diameter.
        pupil_diam_pix: Entrance beam diameter in samples.

    Returns:
        The :class:`TrainPlan`.

    Raises:
        ValueError: For an unknown step or an odd grid.
    """
    beam = PilotBeam.begin(beam_diameter_m, lam_m, n, float(pupil_diam_pix) / n)
    program, beams, taps = [], [], []
    for step in steps:
        beams.append(beam)
        kind = step[0]
        if kind == "propagate":
            _, dz, name, to_plane = step
            beam, ops, _ = plan_propagate(beam, dz, to_plane=bool(to_plane))
            base = str(name).strip() or "unnamed"
            key, k = base, 1
            while key == "end" or key in taps:
                k += 1
                key = f"{base}#{k}"
            taps.append(key)
            program += [("ops", ops), ("tap", key)]
        elif kind == "lens":
            beam, op = plan_lens(beam, step[1])
            program.append(("ops", (op,)))
        elif kind in ("multiply", "wavefront", "normalize"):
            program.append(tuple(step))
        elif kind == "dm":
            program.append(("dm", step[1], tuple(step[2]), beam.dx))
        elif kind == "hlc_fpm":
            _, fpm_key, mask_key, fpm_sampling_m = step
            sampling = fpm_sampling_m * (pupil_diam_pix / n) / beam.dx
            program.append(("hlc_fpm", fpm_key, mask_key, float(sampling)))
        elif kind == "spc_fpm":
            _, fpm_key, fpm_sampling_m, n_mft = step
            sampling = fpm_sampling_m * (pupil_diam_pix / n) / beam.dx
            program.append(("spc_fpm", fpm_key, float(sampling), int(n_mft)))
        else:
            raise ValueError(f"unknown step {kind!r}")
    return TrainPlan(tuple(program), tuple(beams), tuple(taps), beam)


def _as_arrays(arrays):
    return {k: array_leaf(v) for k, v in arrays.items()}


class RomanFull(eqx.Module):
    """Monochromatic full Roman train compiled by :func:`compile_train`.

    Attributes:
        arrays: Element arrays by key, centered; DM keys hold actuator heights in
            meters (positive into the DM) beside ``<key>_influence``.
        program: The compiled program.
        n: Even PixelGrid size.
        lam_m: Wavelength in meters.
        pupil_diam_pix: Entrance beam diameter in samples.
        final_dx_m: Sample spacing at the last plane.
    """

    arrays: dict = eqx.field(converter=_as_arrays)
    program: tuple = eqx.field(static=True)
    n: int = eqx.field(static=True)
    lam_m: float = eqx.field(converter=float, static=True)
    pupil_diam_pix: float = eqx.field(converter=float, static=True)
    final_dx_m: float = eqx.field(converter=float, static=True)

    def __check_init__(self):
        """Require self-inverse half-grid shifts between corner and center layouts."""
        if self.n % 2:
            raise ValueError(f"grid size n={self.n} must be an even integer")

    def __call__(self, *, taps=()):
        """Run the train.

        Args:
            taps: Names of the propagations whose arriving fields to return.

        Returns:
            Dict of the requested tap fields and ``"end"``, the field at the last
            plane, all centered.
        """
        a = jnp.ones((self.n, self.n), dtype=complex_of(precision_of(self.arrays)))
        out = {}
        for ins in self.program:
            kind = ins[0]
            if kind == "ops":
                a = run_ops(a, ins[1], self.lam_m)
            elif kind == "tap":
                if ins[1] in taps:
                    out[ins[1]] = shift_center(a)
            elif kind == "multiply":
                a = a * shift_center(self.arrays[ins[1]])
            elif kind == "wavefront":
                opd = shift_center(like(self.arrays[ins[1]], a))
                a = a * jnp.exp(2 * jnp.pi * 1j / self.lam_m * opd)
            elif kind == "normalize":
                a = a / jnp.sqrt(jnp.sum(jnp.abs(a) ** 2))
            elif kind == "dm":
                a = self._dm(a, ins)
            elif kind in ("hlc_fpm", "spc_fpm"):
                pupil = shift_center(fft_backward(a))
                if kind == "hlc_fpm":
                    pupil = self._hlc_fpm(pupil, ins)
                else:
                    pupil = self._spc_fpm(pupil, ins)
                a = fft_forward(shift_center(pupil))
        out["end"] = shift_center(a)
        return out

    def _dm(self, a, ins):
        _, key, geometry, dx = ins
        g = dict(geometry)
        surface = dm_surface(
            self.arrays[key],
            self.arrays[key + "_influence"],
            influence_dx_m=g["influence_dx_m"],
            influence_pitch_m=g["influence_pitch_m"],
            pitch_m=g["pitch_m"],
            center_act=g["center_act"],
            grid_npix=self.n,
            grid_dx_m=dx,
            tilt_deg=g["tilt_deg"],
            flip_lr=g["flip_lr"],
        )
        return a * jnp.exp(2 * jnp.pi * 1j / self.lam_m * shift_center(2 * surface))

    def _hlc_fpm(self, pupil, ins):
        """Apply the Babinet correction between centered pupil fields."""
        _, fpm_key, mask_key, sampling = ins
        fpm = self.arrays[fpm_key]
        incident = pupil * fpm[0, 0]
        wf = mft2(pupil, sampling, self.pupil_diam_pix, fpm.shape[0], -1)
        wf = wf * (self.arrays[mask_key] * (fpm - fpm[0, 0]))
        return incident + mft2(wf, sampling, self.pupil_diam_pix, self.n, +1)

    def _spc_fpm(self, pupil, ins):
        """Apply the shaped-pupil mask between centered pupil fields."""
        _, fpm_key, sampling, n_mft = ins
        fpm = self.arrays[fpm_key]
        trimmed = proper_trim(pupil, n_mft)
        wf = mft2(trimmed, sampling, self.pupil_diam_pix, fpm.shape[1], -1)
        return mft2(wf * fpm, sampling, self.pupil_diam_pix, self.n, +1)


def source_tilt(n, pupil_diam_pix, source_x_lod, source_y_lod, lam0_m, lam_m):
    """Entrance tilt for a source offset in lambda0/D.

    As in the prescription, ``source_x_lod`` tilts rows and ``source_y_lod``
    columns; the detector orientation of :func:`detector_image` puts ``x`` on
    output columns. Offsets may be traced.

    Args:
        n: Pupil grid size in samples.
        pupil_diam_pix: Pupil diameter in samples.
        source_x_lod: Source offset along x in lambda0/D, where lambda0 is the design
            wavelength.
        source_y_lod: Source offset along y in lambda0/D.
        lam0_m: Design wavelength in meters that defines the offset unit.
        lam_m: Wavelength in meters of the field being tilted.

    Returns:
        Complex tilt phasor of shape (n, n) to multiply into the entrance field.
    """
    geometry = (source_x_lod, source_y_lod, lam0_m, lam_m, pupil_diam_pix)
    pupil_diam_pix = like(pupil_diam_pix, geometry)
    lam0_m, lam_m = like(lam0_m, pupil_diam_pix), like(lam_m, pupil_diam_pix)
    xt = like(source_y_lod, pupil_diam_pix) * lam0_m / lam_m
    yt = like(source_x_lod, pupil_diam_pix) * lam0_m / lam_m
    return _roman_tilt(n, pupil_diam_pix, xt, yt)


def detector_image(field, *, dx_m, lam_m, defocus_c, output_dim, mag=None):
    """Detector-frame image field from the last-plane field.

    Applies the prescription's phase term for a pupil not at the lens front focus
    (``defocus_c`` in inverse meters), the CGI orientation (left-right flip, three
    quarter turns, a one-pixel roll), and either a crop to ``output_dim`` or a
    damped-sinc zoom by ``mag`` that conserves amplitude.

    Args:
        field: Centered field at the last plane.
        dx_m: Its sample spacing.
        lam_m: Wavelength.
        defocus_c: Inverse radius of curvature [1/m], zero at focus.
        output_dim: Output size.
        mag: Zoom factor (input spacing over output spacing), or ``None`` to crop.

    Returns:
        Complex detector-frame field of shape (output_dim, output_dim).
    """
    geometry = (field, dx_m, lam_m, defocus_c, mag)
    field = like(canonical(field, precision=precision_of(geometry)), geometry)
    dx_m = like(dx_m, field)
    lam_m, defocus_c = like(lam_m, dx_m), like(defocus_c, dx_m)
    n = field.shape[-1]
    x2 = (jnp.arange(n, dtype=dx_m.dtype) - n // 2) ** 2
    rsqr = (jnp.sqrt(x2[None, :] + x2[:, None]) * dx_m) ** 2
    field = field * jnp.exp((1j * jnp.pi / lam_m * defocus_c) * rsqr)
    field = field * jnp.exp(like(-0.1j, field))
    field = jnp.roll(jnp.rot90(jnp.fliplr(field), 3), (1, 1), axis=(0, 1))
    if mag is None:
        return proper_trim(field, output_dim)
    w = like(szoom_weights(n, output_dim, mag), field)
    return (w @ field @ w.T) / like(mag, field)


def _polarization_basis(pupil_diam_pix):
    """Noll 2 through 22 sampled once on the common polarization grid."""
    n = round(pupil_diam_pix * 1.1)
    n = (n // 2) * 2
    x = (np.arange(n) - n // 2) / (pupil_diam_pix / 2.0)
    xx, yy = np.meshgrid(x, x)
    rho, theta = np.hypot(xx, yy), np.arctan2(yy, xx)
    return np.stack([noll_zernike(j, rho, theta) for j in range(2, 23)])


def _polarization_maps(zamp, zpha, lam_m, pupil_diam_pix, conditions):
    """Evaluate amplitude and phase in the requested polarization pair order."""
    if zamp.shape[2] == 6:
        lams = (np.arange(6) * 100 + 450) * nm2m
    else:
        lams = (np.arange(11) * 50 + 450) * nm2m
    if not lams[0] <= lam_m <= lams[-1]:
        raise ValueError(f"wavelength {lam_m} m is outside the polarization table")

    pairs = np.asarray(conditions, dtype=int)
    dir_out = np.abs(pairs) - 1
    dir_in = (pairs > 0).astype(int)
    k = min(np.searchsorted(lams, lam_m, side="right") - 1, lams.size - 2)

    def coefficients(table):
        """Interpolate the selected pairs at the common wavelength.

        Args:
            table: Coefficients indexed by output, input, wavelength and mode.

        Returns:
            One row of coefficients per requested pair.
        """
        rows = np.asarray(table)[dir_out, dir_in]
        slope = (rows[:, k + 1] - rows[:, k]) / (lams[k + 1] - lams[k])
        return rows[:, k] + slope * (lam_m - lams[k])

    amp = coefficients(zamp)
    pha = coefficients(zpha)
    basis = _polarization_basis(pupil_diam_pix)
    amplitude = amp[:, 0, None, None] + np.einsum("pi,iyx->pyx", amp[:, 1:], basis)
    phase = np.einsum("pi,iyx->pyx", pha[:, 1:], basis)
    return amplitude, phase


def polarization_maps(zamp, zpha, lam_m, pupil_diam_pix, condition):
    """Primary-plane polarization amplitude and phase (m) for one aberration condition.

    Condition 10 is the mean-aberration approximation of the reference;
    :func:`unpolarized_intensity` computes the unpolarized image.

    Args:
        zamp: Tabulated amplitude Zernike coefficients ``[dir_out, dir_in, nlam,
            22]`` (``nlam`` 6 or 11, 450-950 nm).
        zpha: Tabulated phase coefficients (m), same layout.
        lam_m: Wavelength.
        pupil_diam_pix: Pupil diameter in samples.
        condition: -2, -1, 1 or 2 (one input/output polarization pair) or 10 (the
            mean of the four).

    Returns:
        ``(amp, pha_m)`` on an even grid of about 1.1 pupil diameters; trim them
        to the model grid.

    Raises:
        ValueError: For another condition or a wavelength outside the table.
    """
    if condition == 10:
        amp, pha = _polarization_maps(zamp, zpha, lam_m, pupil_diam_pix, (-1, 1, -2, 2))
        return amp.mean(axis=0), pha.mean(axis=0)
    if condition not in POLARIZATION_PAIRS:
        raise ValueError(f"unsupported polarization condition {condition}")
    amp, pha = _polarization_maps(zamp, zpha, lam_m, pupil_diam_pix, (condition,))
    return amp[0], pha[0]


def polarization_pair_maps(zamp, zpha, lam_m, pupil_diam_pix) -> tuple[Array, Array]:
    """Primary-plane amplitude and phase (m) stacked over ``POLARIZATION_PAIRS``.

    Args:
        zamp: Tabulated amplitude Zernike coefficients ``[dir_out, dir_in, nlam,
            22]`` (``nlam`` 6 or 11, 450-950 nm).
        zpha: Tabulated phase coefficients (m), same layout.
        lam_m: Wavelength.
        pupil_diam_pix: Pupil diameter in samples.

    Returns:
        ``(amp, pha_m)`` JAX arrays of shape ``(4, n, n)`` on an even grid of
        about 1.1 pupil diameters. Slice ``c`` equals
        ``polarization_maps(zamp, zpha, lam_m, pupil_diam_pix,
        POLARIZATION_PAIRS[c])``.

    Raises:
        ValueError: For a wavelength outside the table.
    """
    amp, pha = _polarization_maps(zamp, zpha, lam_m, pupil_diam_pix, POLARIZATION_PAIRS)
    dtype = float_dtype()
    return jnp.asarray(amp, dtype=dtype), jnp.asarray(pha, dtype=dtype)


def unpolarized_intensity(
    model: RomanFull,
    pair_arrays: Mapping[str, ArrayLike],
    *,
    image: Callable[[Array], Array] | None = None,
    weights: Sequence[float] | ArrayLike | None = None,
) -> Array:
    """Weighted incoherent sum of intensities over the four polarization pairs.

    The four forward propagations run one at a time through ``jax.lax.map``,
    updating each pair's leaves with ``eqx.tree_at``. The default weights of
    ``1/4`` each assume each pair run is normalized to unit full-beam energy
    (for example via a ``("normalize",)`` step in the train); otherwise pass
    explicit ``weights``. Selecting one output polarization component in
    ``POLARIZATION_PAIRS`` order ``(-2, -1, 1, 2)`` uses ``(0, 1/2, 1/2, 0)`` or
    ``(1/2, 0, 0, 1/2)``.

    Args:
        model: Compiled :class:`RomanFull` train.
        pair_arrays: Mapping from keys in ``model.arrays`` to stacked arrays of
            shape ``(4,) + model.arrays[key].shape``, one slice per pair in
            ``POLARIZATION_PAIRS`` order.
        image: Optional callable mapping the train's ``"end"`` field to the
            detector field. When ``None``, the ``"end"`` field is used directly.
        weights: Four concrete nonnegative weights summing to one within
            ``1e-12``, or ``None`` for equal ``1/4`` weights.

    Returns:
        Real detector intensity array at the model's floating precision.

    Raises:
        ValueError: If a key of ``pair_arrays`` is not in ``model.arrays``, if a
            stack shape does not match ``(4,) + model.arrays[key].shape``, or if
            ``weights`` is traced, complex, not of length four, negative,
            non-finite, or does not sum to one within ``1e-12``.
    """
    n_pairs = len(POLARIZATION_PAIRS)
    keys = tuple(pair_arrays)
    stacks = []
    for key in keys:
        if key not in model.arrays:
            raise ValueError(f"pair_arrays key {key!r} is not in model.arrays")
        stack = like(pair_arrays[key], model.arrays)
        expected_shape = (n_pairs, *model.arrays[key].shape)
        if stack.shape != expected_shape:
            raise ValueError(
                f"pair_arrays[{key!r}] must have shape {expected_shape}, "
                f"got {stack.shape}"
            )
        stacks.append(stack)

    if weights is None:
        host_weights = np.full(n_pairs, 1.0 / n_pairs, dtype=np.float64)
    else:
        if any(is_traced(leaf) for leaf in jax.tree.leaves(weights)):
            raise ValueError("weights must be concrete host values")
        raw_weights = np.asarray(weights)
        if np.iscomplexobj(raw_weights):
            raise ValueError("weights must be real")
        host_weights = np.asarray(raw_weights, dtype=np.float64)
        if host_weights.shape != (n_pairs,):
            raise ValueError(
                f"weights must have shape ({n_pairs},), got {host_weights.shape}"
            )
        if not np.all(np.isfinite(host_weights)) or np.any(host_weights < 0.0):
            raise ValueError("weights must be finite and nonnegative")
        weight_sum = float(np.sum(host_weights))
        if abs(weight_sum - 1.0) > _WEIGHT_SUM_TOL:
            raise ValueError(
                f"weights must sum to 1 within {_WEIGHT_SUM_TOL}, got {weight_sum}"
            )

    weight_array = like(host_weights, model.arrays)
    stack_tuple = tuple(stacks)

    def pair_intensity(item):
        weight, slices = item
        if keys:
            pair_model = eqx.tree_at(
                lambda m: tuple(m.arrays[k] for k in keys),
                model,
                slices,
            )
        else:
            pair_model = model
        field = pair_model()["end"]
        if image is not None:
            field = like(image(field), weight)
        intensity = (
            jnp.real(field) ** 2 + jnp.imag(field) ** 2
            if jnp.iscomplexobj(field)
            else field**2
        )
        return weight * intensity

    return jnp.sum(jax.lax.map(pair_intensity, (weight_array, stack_tuple)), axis=0)
