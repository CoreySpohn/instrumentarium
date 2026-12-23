"""Wavefront-prior content of the JWST NIRCam coronagraph fits.

The telescope (OTE) prior is centered on the measured Wavefront Sensing Subsystem (WSS)
map of the observation epoch, which a prescription bundle already holds as
``NIRCamInputs.ote_opd_nm``, plus a deterministic field term. The generic Gaussian-field
machinery lives in physicaloptix.

- Mean: ``base + field term`` on the pupil support. The WSS map is sensed at a
  short-wave detector point and STPSF's ``load_wss_opd`` already removes that point's
  field dependence to give the global OTE map, so the map at the coronagraph mask point
  is the bundle map plus the field difference at that point. ``field_term_opd_nm``
  uses the same STPSF-to-library OPD conversion as ``NIRCamInputs.from_bundle``.
- ``AlignmentTerm``: the calibration error between the WSS map and the coronagraph, low
  order, in the telescope plane before the mask. Independent Gaussian leaves on Zernike
  Noll 4 to 11, mean zero. The adopted width is 5 nm rms per mode.
- ``SiModePrior`` and ``build_si_mode_prior`` define the science-instrument (SI)
  calibration prior. Leaves on Zernike Noll 4 to 21 over the exit-pupil disk have
  sd ``max(spread over STPSF's field points, floor)``, and a stiff per-pixel remainder.
- ``LagModelRecord``: the WSS drift power of one epoch, from a lag law or a bracketing
  pair. It converts the per-band power into the Fourier gain of the OTE drift prior.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Literal

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from hwoutils.constants import m2nm
from hwoutils.leaves import as_float_leaf
from jaxtyping import Array
from optixstuff.grids import PixelGrid
from physicaloptix.elements.modes import zernike_basis

from instrumentarium.nircam import _stpsf_disk_diameter, _stpsf_opd_m_to_nm

ALIGNMENT_NOLL = tuple(range(4, 12))
# Adopted alignment width in nm rms per mode.
ALIGNMENT_SIGMA_NM = 5.0
# Alignment width in nm rms per mode for the wide arm.
ALIGNMENT_SIGMA_WIDE_NM = 10.0
SI_NOLL = tuple(range(4, 22))
SI_GROUP = "NIRCamLWA"


def field_term_opd_nm(field_difference_m):
    """The field term in this library's OPD convention.

    Args:
        field_difference_m: STPSF's field-dependent OPD at the observation's field
            point, meters, STPSF sign and orientation (the bundle ``ote_opd`` frame).

    Returns:
        ``-1e9 * field_difference_m``, nanometers, the sign of ``ote_opd_nm``.
    """
    return _stpsf_opd_m_to_nm(as_float_leaf(field_difference_m))


def map_agreement(candidate_nm, reference_nm, support):
    """RMS difference and correlation of two OPD maps over a support.

    Args:
        candidate_nm: The map under test, nanometers.
        reference_nm: The reference map on the same grid, nanometers.
        support: Boolean mask of the pixels compared.

    Returns:
        ``(rms_nm, rms_piston_removed_nm, correlation)`` over the support.
        The first value is the RMS of the difference in nanometers, the second
        is its RMS after subtracting its mean, and the third is the Pearson
        correlation of the two maps.
    """
    sel = np.asarray(support, bool)
    a = np.asarray(candidate_nm, float)[sel]
    b = np.asarray(reference_nm, float)[sel]
    diff = a - b
    rms_nm = float(np.sqrt(np.mean(diff**2)))
    rms_piston_removed_nm = float(np.sqrt(np.mean((diff - diff.mean()) ** 2)))
    a0, b0 = a - a.mean(), b - b.mean()
    corr = float(a0 @ b0 / np.sqrt((a0 @ a0) * (b0 @ b0)))
    return rms_nm, rms_piston_removed_nm, corr


def _disk(pupil_amplitude, diameter_samples=None):
    """The grid of a pupil array and the width of the Zernike disk on it.

    The default STPSF disk spans the first and last pixel centers unless
    ``diameter_samples`` (the disk diameter in pixels) is given.
    """
    npup = np.shape(pupil_amplitude)[0]
    if diameter_samples is None:
        return PixelGrid.pupil(npup), _stpsf_disk_diameter(npup)
    return PixelGrid.pupil(npup), diameter_samples / npup


def _zernike_modes(pupil_amplitude, noll, diameter_samples=None):
    """Noll modes in nm on the pupil array, 1 nm rms over the full disk of ``_disk``."""
    if isinstance(pupil_amplitude, jax.core.Tracer):
        raise TypeError("Zernike modes require a concrete pupil_amplitude")
    grid, diameter = _disk(pupil_amplitude, diameter_samples)
    with jax.ensure_compile_time_eval():
        stack = zernike_basis(grid, max(noll), rms_nm=1.0, diameter=diameter).B
        return jnp.take(stack, np.asarray(noll) - 1, axis=0)


class AlignmentTerm(eqx.Module):
    """WSS-to-coronagraph alignment error: Gaussian leaves on low Zernike modes.

    The leaves are the coefficients of Noll modes in the telescope plane before the
    mask, in nanometers rms over the full STPSF disk, without the obstructions of the
    pupil.
    The prior mean is zero. Equal widths on the modes of one azimuthal order make the
    prior invariant to rotation and reflection of the pupil frame.

    Attributes:
        sigma_nm: Prior standard deviation, 5 nm rms per mode by default.
        noll: Noll indices of the leaves (4 to 11 by default: defocus through the
            second-order coma and trefoil).
    """

    sigma_nm: float = eqx.field(static=True, default=ALIGNMENT_SIGMA_NM)
    noll: tuple[int, ...] = eqx.field(static=True, default=ALIGNMENT_NOLL)

    def __check_init__(self):
        """Require a positive width and distinct Noll indices of at least 4."""
        if not self.sigma_nm > 0:
            raise ValueError(f"sigma_nm must be positive, got {self.sigma_nm}")
        if min(self.noll) < 4 or len(set(self.noll)) != len(self.noll):
            raise ValueError(
                f"noll must be distinct indices of at least 4: {self.noll}"
            )

    def basis_nm(self, pupil_amplitude):
        """The mode stack on the pupil array.

        Args:
            pupil_amplitude: Concrete pupil array whose shape sets the disk.
                Inside JIT, close over this array.

        Returns:
            Modes ``(n_modes, n, n)``, nanometers per unit coefficient, held at the
            value of the rim beyond the disk.

        Raises:
            TypeError: The pupil is a JAX tracer.
        """
        return _zernike_modes(pupil_amplitude, self.noll)

    def log_prob(self, coeffs_nm):
        """Log density of the leaves (normalized Gaussian, mean zero).

        Args:
            coeffs_nm: Leaf values, nanometers rms per mode.

        Returns:
            The scalar log density.
        """
        z = jnp.asarray(coeffs_nm) / self.sigma_nm
        return -0.5 * jnp.sum(z**2) - z.size * (
            jnp.log(self.sigma_nm) + 0.5 * jnp.log(2.0 * jnp.pi)
        )

    def opd_nm(self, pupil_amplitude, coeffs_nm):
        """The OPD map of a leaf vector.

        Args:
            pupil_amplitude: Concrete pupil array whose shape sets the disk.
            coeffs_nm: Leaf values, nanometers rms per mode.

        Returns:
            The OPD map, nanometers.
        """
        return jnp.tensordot(jnp.asarray(coeffs_nm), self.basis_nm(pupil_amplitude), 1)


class WssWavefrontPrior(eqx.Module):
    """The OTE prior mean: bundle base plus field term.

    The base is the nearest WSS map, the bundle's ``ote_opd_nm``. The field term is an
    input from STPSF at the observation's field point. Both are on the bundle grid
    in this library's sign.

    Attributes:
        base_nm: The WSS map of the epoch, ``NIRCamInputs.ote_opd_nm``.
        field_nm: The field term, ``field_term_opd_nm`` of the STPSF map.
        support: Optional Boolean pupil mask applied to the mean. The stored maps
            retain their input values.
    """

    base_nm: Array = eqx.field(converter=as_float_leaf)
    field_nm: Array = eqx.field(converter=as_float_leaf)
    support: Array | None = eqx.field(
        default=None, converter=lambda x: None if x is None else jnp.asarray(x, bool)
    )

    def __check_init__(self):
        """Require base, field term, and any pupil mask on the same 2D grid."""
        if self.base_nm.shape != self.field_nm.shape or self.base_nm.ndim != 2:
            raise ValueError(
                f"base {self.base_nm.shape} and field term {self.field_nm.shape} "
                "must be 2D maps on one grid"
            )
        if self.support is not None and self.support.shape != self.base_nm.shape:
            raise ValueError("support must match the base map shape")

    @classmethod
    def from_inputs(cls, inputs, field_difference_m):
        """The prior of a ``NIRCamInputs`` and STPSF's field difference map.

        Args:
            inputs: The prescription with the OTE base map and pupil amplitude.
            field_difference_m: STPSF's field difference, meters, STPSF sign.

        Returns:
            The prior on the grid of the inputs.

        Raises:
            ValueError: The inputs carry no OTE map, or the grids differ.
        """
        if inputs.ote_opd_nm is None:
            raise ValueError("the inputs carry no ote_opd_nm to center the prior on")
        return cls(
            base_nm=inputs.ote_opd_nm,
            field_nm=field_term_opd_nm(field_difference_m),
            support=inputs.pupil_amplitude > 0,
        )

    @property
    def ote_mean_nm(self):
        """Base plus field term, zero outside the pupil support when supplied."""
        mean_nm = self.base_nm + self.field_nm
        if self.support is None:
            return mean_nm
        return jnp.where(self.support, mean_nm, 0)


def _optional_float(x):
    return None if x is None else as_float_leaf(x)


class LagModelRecord(eqx.Module):
    """WSS drift power of one epoch, per radial band.

    In lag mode, a band ``b`` of the pair-difference PSD follows
    ``D_b(tau) = a_b + c_b tau``, with noise and random-walk drift. The random
    error power of the nearest map at lag ``tau`` is ``D_b(tau) - R_b``, where
    ``R_b`` is the measured or assumed retrieval-noise power. Bracket mode
    uses the measured power of the pair that brackets the epoch as an upper
    bound on the random error power.

    Attributes:
        epoch: Label of the epoch the law applies to (the WSS map id).
        band_edges: Radial band edges, cycles per pupil, ``(n_bands + 1,)`` ascending.
        tau_days: Lag at which the lag mode is evaluated, days.
        a_b: Lag intercepts, nm^2 per band, ``(n_bands,)``, optional in bracket mode.
        c_b: Lag slopes, nm^2 per day, ``(n_bands,)``, optional in bracket mode.
        r_b: Retrieval-noise power, nm^2 per band, optional in bracket mode.
        mode: ``"lag"`` (``a_b + c_b tau - r_b``) or ``"bracket"`` (``bracket_nm2``).
        bracket_nm2: Band power of the bracketing pair, nm^2, for ``mode="bracket"``.
        arm: Label of the arm the record represents (free text).
        pairs: Manifest of the fitted pairs, ``(map_a, map_b, gap_days)`` each.
    """

    epoch: str = eqx.field(static=True)
    band_edges: Array = eqx.field(converter=as_float_leaf)
    tau_days: float = eqx.field(static=True)
    a_b: Array | None = eqx.field(default=None, converter=_optional_float)
    c_b: Array | None = eqx.field(default=None, converter=_optional_float)
    r_b: Array | None = eqx.field(default=None, converter=_optional_float)
    mode: Literal["lag", "bracket"] = eqx.field(static=True, default="lag")
    bracket_nm2: Array | None = eqx.field(default=None, converter=_optional_float)
    arm: str = eqx.field(static=True, default="")
    pairs: tuple[tuple[str, str, float], ...] = eqx.field(
        static=True, default=(), converter=lambda p: tuple(tuple(q) for q in p)
    )

    def __check_init__(self):
        """Require consistent bands, a known mode and the data that mode reads."""
        if self.band_edges.ndim != 1 or self.band_edges.size < 2:
            raise ValueError("band_edges must be a 1D array with at least two entries")
        if not bool(jnp.all(jnp.diff(self.band_edges) > 0)):
            raise ValueError("band_edges must be strictly ascending")
        if self.mode not in ("lag", "bracket"):
            raise ValueError(f"mode must be 'lag' or 'bracket', got {self.mode!r}")

        n = self.band_edges.size - 1
        if self.mode == "lag":
            for name in ("a_b", "c_b", "r_b"):
                arr = getattr(self, name)
                if arr is None or arr.shape != (n,):
                    raise ValueError(f"mode 'lag' needs {name} with shape ({n},)")
            if not self.tau_days >= 0:
                raise ValueError(f"tau_days must be non-negative, got {self.tau_days}")
        else:
            if self.bracket_nm2 is None or self.bracket_nm2.shape != (n,):
                raise ValueError(f"mode 'bracket' needs bracket_nm2 with shape ({n},)")
            if not bool(jnp.all(self.bracket_nm2 >= 0)):
                raise ValueError("bracket_nm2 must be non-negative")

    @property
    def band_centres(self):
        """Geometric band centres in cycles per pupil (arithmetic for a zero edge)."""
        lo, hi = self.band_edges[:-1], self.band_edges[1:]
        return jnp.where(lo > 0, jnp.sqrt(lo * hi), 0.5 * hi)

    def random_power_nm2(self, tau_days=None):
        """Random error power per band, nm^2.

        Lag mode: ``max(a_b + c_b tau - R_b, 0)``. Bracket mode: the measured power
        of the bracketing pair.

        Args:
            tau_days: Lag in days for lag mode, defaulting to the record's
                ``tau_days``. Use None in bracket mode.

        Returns:
            Power per band, nm^2.

        Raises:
            ValueError: An explicit lag was supplied in bracket mode.
        """
        if self.mode == "bracket":
            if tau_days is not None:
                raise ValueError("tau_days is only valid in lag mode")
            return self.bracket_nm2
        tau = self.tau_days if tau_days is None else tau_days
        return jnp.maximum(self.a_b + self.c_b * tau - self.r_b, 0.0)

    def fourier_gain_nm(self, tau_days=None):
        """Per-band Fourier gain of the OTE drift prior: the root of the power.

        Args:
            tau_days: Lag in days for lag mode, defaulting to the record's
                ``tau_days``. Use None in bracket mode.

        Returns:
            Gain per band, nm.

        Raises:
            ValueError: An explicit lag was supplied in bracket mode.
        """
        power = self.random_power_nm2(tau_days)
        positive = power > 0
        safe = jnp.where(positive, power, 1.0)
        return jnp.where(positive, jnp.sqrt(safe), 0.0)

    def to_json(self, path):
        """Write the record as JSON (the stored form, by epoch).

        Args:
            path: Destination file.
        """
        body = {
            "epoch": self.epoch,
            "band_edges": np.asarray(self.band_edges, float).tolist(),
            "mode": self.mode,
            "arm": self.arm,
            "tau_days": self.tau_days,
            "pairs": [list(p) for p in self.pairs],
        }
        for name in ("a_b", "c_b", "r_b", "bracket_nm2"):
            arr = getattr(self, name)
            body[name] = None if arr is None else np.asarray(arr, float).tolist()
        Path(path).write_text(json.dumps(body, indent=1))

    @classmethod
    def from_json(cls, path):
        """Read a record written by ``to_json``.

        Args:
            path: The JSON file.

        Returns:
            The record.
        """
        body = json.loads(Path(path).read_text())
        return cls(**body)


def si_sigmas_nm(table_path, noll=SI_NOLL, floor_nm=5.0, group=SI_GROUP):
    """Per-mode SI prior sd (nm): the spread over a group's field points, floored.

    The table's Zernike coefficients are in meters (Noll normalization, RMS).

    Args:
        table_path: STPSF ``si_zernikes_coron_wfe.fits``.
        noll: Noll indices.
        floor_nm: Floor on every width.
        group: The ``instrument`` rows whose spread is taken.

    Returns:
        Prior sd per mode, nanometers, ``(len(noll),)``.
    """
    from astropy.io import fits

    with fits.open(table_path) as hdul:
        t = hdul[1].data
        inst = np.array([str(s).strip() for s in t["instrument"]])
        sel = inst == group
        if not sel.any():
            raise ValueError(f"no {group} rows in {table_path}")
        spread_m = np.array([np.std(t[f"Zernike_{j}"][sel]) for j in noll])
    return np.maximum(spread_m * m2nm, floor_nm)


class SiModePrior(eqx.Module):
    """Log prior of a science-instrument OPD offset map.

    It speaks about the exit-pupil disk only. What a map holds beyond it, such as the
    held values of ``AlignmentTerm.opd_nm``, costs nothing, and a fit of single pixels
    there has no prior.

    Attributes:
        si_index: Flat indices of the exit-pupil disk.
        si_basis: Orthonormal (over the disk) Zernike basis, ``(n_disk, n_modes)``.
        si_sigma: Prior sd of each orthonormal coefficient (meters times
            ``sqrt(n_disk)``: a mode of RMS ``s`` has coefficient ``s sqrt(n_disk)``).
        si_eps: Per-pixel sd on the disk of what the modes leave over (meters).
    """

    si_index: Array
    si_basis: Array
    si_sigma: Array
    si_eps: float = eqx.field(static=True)

    def parts(self, d_si_m):
        """Log-prior terms for the SI modes and the per-pixel remainder.

        Args:
            d_si_m: Science-instrument OPD offset on the pupil grid, in meters.

        Returns:
            ``{"si_modes": ..., "si_rest": ...}``.
        """
        disk = jnp.ravel(d_si_m)[self.si_index]
        # Sum products pairwise across the disk. A single long float32 dot
        # loses accuracy even for a field lying wholly in the mode span.
        coeff = jnp.sum(self.si_basis * disk[:, None], axis=0)
        rest = disk - self.si_basis @ coeff
        return {
            "si_modes": -0.5 * jnp.sum((coeff / self.si_sigma) ** 2),
            "si_rest": -0.5 * jnp.sum((rest / self.si_eps) ** 2),
        }

    def log_prob(self, d_si_m):
        """Sum of the SI log-prior terms.

        Args:
            d_si_m: Science-instrument OPD offset on the pupil grid, in meters.

        Returns:
            The scalar log density.
        """
        p = self.parts(d_si_m)
        return p["si_modes"] + p["si_rest"]


def build_si_mode_prior(
    pupil_amplitude,
    si_table,
    *,
    noll: Sequence[int] = SI_NOLL,
    floor_nm=5.0,
    eps_nm=2.0,
    diameter_samples=None,
    dtype=jnp.float32,
):
    """Build an SI mode prior and its calibration summary.

    Args:
        pupil_amplitude: Pupil array on the STPSF grid.
        si_table: STPSF ``si_zernikes_coron_wfe.fits``.
        noll: SI Noll indices (4 to 21 by default).
        floor_nm: Floor on the SI widths (5 nm).
        eps_nm: Stiff per-pixel sd of the SI remainder (2 nm).
        diameter_samples: Zernike disk diameter in pixels. None uses the STPSF
            diameter of one less than the side length in pixels.
        dtype: Dtype of the stored arrays.

    Returns:
        A ``SiModePrior`` and a dictionary of its calibration settings.
    """
    noll = tuple(noll)
    modes = np.asarray(_zernike_modes(pupil_amplitude, noll, diameter_samples), float)
    grid, diameter = _disk(pupil_amplitude, diameter_samples)
    x, y = np.meshgrid(*grid.regular_axes())
    index = np.flatnonzero(np.hypot(x, y) <= diameter / 2)
    q, _ = np.linalg.qr(modes.reshape(len(noll), -1)[:, index].T)
    sigma_nm = si_sigmas_nm(si_table, noll, floor_nm)
    prior = SiModePrior(
        si_index=jnp.asarray(index),
        si_basis=jnp.asarray(q, dtype),
        si_sigma=jnp.asarray(sigma_nm / m2nm * np.sqrt(index.size), dtype),
        si_eps=float(eps_nm / m2nm),
    )
    summary = {
        "si_table": str(si_table),
        "si_noll": list(noll),
        "si_sigma_nm": [round(float(s), 3) for s in sigma_nm],
        "si_floor_nm": floor_nm,
        "si_eps_nm": eps_nm,
    }
    return prior, summary
