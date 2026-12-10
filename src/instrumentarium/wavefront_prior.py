"""Wavefront-prior content of the JWST NIRCam coronagraph fits.

The telescope (OTE) prior is centred on the measured Wavefront Sensing Subsystem (WSS)
map of the observation epoch, which a prescription bundle already holds as
``NIRCamInputs.ote_opd_nm``, plus a deterministic field term. Everything JWST-specific
the prior needs lives here; the generic Gaussian-field machinery stays in physicaloptix.

- Mean: ``base + field term``, nothing subtracted. The WSS map is sensed at a
  short-wave detector point and STPSF's ``load_wss_opd`` already removes that point's
  field dependence to give the global OTE map, so the map at the coronagraph mask point
  is the bundle map plus the field difference at that point. ``field_term_opd_nm``
  converts STPSF's map (meters, STPSF sign) to this library's convention, the same
  ``-1e9`` factor ``NIRCamInputs.from_bundle`` applies to the bundle map.
- ``AlignmentTerm``: the calibration error between the WSS map and the coronagraph, low
  order, in the telescope plane before the mask. Independent Gaussian leaves on Zernike
  Noll 4 to 11, mean zero. The width is PROVISIONAL (no public figure exists).
- ``si_sigmas_nm``, ``OpdPrior``, ``build_opd_prior``: the science-instrument (SI)
  calibration prior. Leaves on Zernike Noll 4 to 21 over the exit-pupil disk with
  sd ``max(spread over STPSF's field points, floor)``, and a stiff per-pixel remainder.
- ``LagModelRecord``: the lag-conditioned WSS drift law of one epoch, per radial band
  (``D_b(tau) = a_b + c_b tau`` from pair differences, the retrieval noise ``R_b``, the
  pair manifest it was fitted from). It stores numbers produced by a project-side
  estimator and turns them into the per-band Fourier gain of the OTE drift prior.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

import equinox as eqx
import jax.numpy as jnp
import numpy as np
from hwoutils.constants import m2nm
from hwoutils.leaves import as_float_leaf
from jaxtyping import Array
from optixstuff.grids import PixelGrid
from physicaloptix.elements.modes import zernike_basis

ALIGNMENT_NOLL = tuple(range(4, 12))
# PROVISIONAL: no public figure for the WSS-to-coronagraph accuracy exists. One number.
ALIGNMENT_SIGMA_NM = 5.0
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
    return -m2nm * as_float_leaf(field_difference_m)


def map_agreement(candidate_nm, reference_nm, support):
    """RMS difference and correlation of two OPD maps over a support.

    Args:
        candidate_nm: The map under test, nanometers.
        reference_nm: The reference map on the same grid, nanometers.
        support: Boolean mask of the pixels compared.

    Returns:
        ``(rms_nm, correlation)`` of ``candidate - reference`` and of the two maps,
        over the support (piston kept in the difference, removed in the correlation).
    """
    sel = np.asarray(support, bool)
    a = np.asarray(candidate_nm, float)[sel]
    b = np.asarray(reference_nm, float)[sel]
    rms = float(np.sqrt(np.mean((a - b) ** 2)))
    a0, b0 = a - a.mean(), b - b.mean()
    corr = float(a0 @ b0 / np.sqrt((a0 @ a0) * (b0 @ b0)))
    return rms, corr


def _disk_diameter_fraction(pupil_amplitude):
    """Diameter of the circle through the outermost support pixel, in array sides."""
    amp = np.asarray(pupil_amplitude) > 0
    n = amp.shape[0]
    y, x = np.indices(amp.shape)
    c = (n - 1) / 2.0
    radius = np.sqrt((x - c) ** 2 + (y - c) ** 2)[amp].max() + 0.5
    return 2.0 * radius / n


def _zernike_modes(pupil_amplitude, noll, diameter_samples=None):
    """Noll modes (unit rms, nanometers per unit coefficient) on the pupil array.

    The disk is the circle through the support's outermost pixel unless
    ``diameter_samples`` (the disk diameter in pixels) is given.
    """
    npup = np.asarray(pupil_amplitude).shape[0]
    grid = PixelGrid.pupil(npup)
    if diameter_samples is None:
        diameter = _disk_diameter_fraction(pupil_amplitude)
    else:
        diameter = diameter_samples / npup
    stack = zernike_basis(grid, max(noll), rms_nm=1.0, diameter=diameter).B
    return np.asarray(stack, float)[[j - 1 for j in noll]]


class AlignmentTerm(eqx.Module):
    """WSS-to-coronagraph alignment error: Gaussian leaves on low Zernike modes.

    The leaves are the coefficients of unit-rms Noll modes, in nanometers rms, over
    the disk circumscribing the pupil support, in the telescope plane before the mask.
    The prior mean is zero. Equal widths on the modes of one azimuthal order make the
    prior invariant to rotation and reflection of the pupil frame.

    Attributes:
        sigma_nm: Prior sd of every leaf, nanometers rms per mode. PROVISIONAL.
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
            pupil_amplitude: Pupil array; its support sets the disk.

        Returns:
            Modes ``(n_modes, n, n)``, nanometers per unit coefficient.
        """
        return jnp.asarray(_zernike_modes(pupil_amplitude, self.noll))

    def log_prob(self, coeffs_nm):
        """Log density of the leaves (normalised Gaussian, mean zero).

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
            pupil_amplitude: Pupil array; its support sets the disk.
            coeffs_nm: Leaf values, nanometers rms per mode.

        Returns:
            The OPD map, nanometers.
        """
        return jnp.tensordot(jnp.asarray(coeffs_nm), self.basis_nm(pupil_amplitude), 1)


class WssWavefrontPrior(eqx.Module):
    """The OTE prior mean: bundle base plus field term.

    Only the deterministic mean. The alignment term, the OTE drift law and the SI prior
    are separate objects; nothing here fixes how a fit combines them.

    The base is the nearest WSS map, the bundle's ``ote_opd_nm``. The field term is an
    input, the STPSF field difference at the observation's field point; it is not
    shipped with the library. Both are on the bundle grid in this library's sign.

    Attributes:
        base_nm: The WSS map of the epoch, ``NIRCamInputs.ote_opd_nm``.
        field_nm: The field term, ``field_term_opd_nm`` of the STPSF map.
    """

    base_nm: Array = eqx.field(converter=as_float_leaf)
    field_nm: Array = eqx.field(converter=as_float_leaf)

    def __check_init__(self):
        """Require base and field term on one square grid."""
        if self.base_nm.shape != self.field_nm.shape or self.base_nm.ndim != 2:
            raise ValueError(
                f"base {self.base_nm.shape} and field term {self.field_nm.shape} "
                "must be 2D maps on one grid"
            )

    @classmethod
    def from_inputs(cls, inputs, field_difference_m):
        """The prior of a ``NIRCamInputs`` and STPSF's field difference map.

        Args:
            inputs: The prescription whose ``ote_opd_nm`` is the base.
            field_difference_m: STPSF's field difference, meters, STPSF sign.

        Returns:
            The prior on the grid of the inputs.

        Raises:
            ValueError: The inputs carry no OTE map, or the grids differ.
        """
        if inputs.ote_opd_nm is None:
            raise ValueError("the inputs carry no ote_opd_nm to centre the prior on")
        return cls(
            base_nm=inputs.ote_opd_nm,
            field_nm=field_term_opd_nm(field_difference_m),
        )

    @property
    def ote_mean_nm(self):
        """Prior mean of the OTE OPD: base plus field term, nothing subtracted."""
        return self.base_nm + self.field_nm


def _optional_float(x):
    return None if x is None else as_float_leaf(x)


class LagModelRecord(eqx.Module):
    """Lag-conditioned WSS drift law of one epoch, per radial band.

    A band ``b`` of the pair-difference PSD follows ``D_b(tau) = a_b + c_b tau`` (noise
    plus random-walk drift). The random error of the nearest map at lag ``tau`` is
    ``D_b(tau) - R_b`` with ``R_b`` the retrieval-noise power. ``R`` may be
    unidentified (no same-visit repeats): then ``r_b`` is None and the record is read
    in the ``"bracket"`` mode, where the random power is the measured power of the
    pair that brackets the epoch, ``bracket_nm2`` (an upper bound on the random part,
    ``Sigma <= D``). An assumed ``R`` (for example ``a_b / 2``) is stored in ``r_b``
    with ``r_source`` saying so. The numbers come from a project-side estimator.

    Attributes:
        epoch: Label of the epoch the law applies to (the WSS map id).
        band_edges: Radial band edges, cycles per pupil, ``(n_bands + 1,)`` ascending.
        a_b: Intercepts, nm^2 per band, ``(n_bands,)``.
        c_b: Slopes, nm^2 per day, ``(n_bands,)``.
        tau_days: Lag at which the lag mode is evaluated, days.
        r_b: Retrieval-noise power, nm^2 per band, or None when unidentified.
        r_source: Where ``r_b`` comes from: ``"repeats"``, ``"assumed"`` or
            ``"unidentified"`` (the last exactly when ``r_b`` is None).
        mode: ``"lag"`` (``a_b + c_b tau - r_b``) or ``"bracket"`` (``bracket_nm2``).
        bracket_nm2: Band power of the bracketing pair, nm^2, for ``mode="bracket"``.
        arm: Label of the arm the record represents (free text).
        pairs: Manifest of the fitted pairs, ``(map_a, map_b, gap_days)`` each.
    """

    epoch: str = eqx.field(static=True)
    band_edges: Array = eqx.field(converter=as_float_leaf)
    a_b: Array = eqx.field(converter=as_float_leaf)
    c_b: Array = eqx.field(converter=as_float_leaf)
    tau_days: float = eqx.field(static=True)
    r_b: Array | None = eqx.field(default=None, converter=_optional_float)
    r_source: str = eqx.field(static=True, default="unidentified")
    mode: str = eqx.field(static=True, default="lag")
    bracket_nm2: Array | None = eqx.field(default=None, converter=_optional_float)
    arm: str = eqx.field(static=True, default="")
    pairs: tuple[tuple[str, str, float], ...] = eqx.field(
        static=True, default=(), converter=lambda p: tuple(tuple(q) for q in p)
    )

    def __check_init__(self):
        """Require consistent bands, a known mode and the data that mode reads."""
        n = self.a_b.shape[0] if self.a_b.ndim == 1 else -1
        if n < 1 or self.c_b.shape != (n,):
            raise ValueError("a_b and c_b must be 1D arrays of one length")
        for name in ("r_b", "bracket_nm2"):
            arr = getattr(self, name)
            if arr is not None and arr.shape != (n,):
                raise ValueError(f"{name} must have shape ({n},)")
        if self.band_edges.shape != (n + 1,):
            raise ValueError(f"band_edges must have {n + 1} entries")
        if not bool(jnp.all(jnp.diff(self.band_edges) > 0)):
            raise ValueError("band_edges must be strictly ascending")
        if not self.tau_days >= 0:
            raise ValueError(f"tau_days must be non-negative, got {self.tau_days}")
        if self.mode not in ("lag", "bracket"):
            raise ValueError(f"mode must be 'lag' or 'bracket', got {self.mode!r}")
        if (self.r_b is None) != (self.r_source == "unidentified"):
            raise ValueError("r_source is 'unidentified' exactly when r_b is None")
        if self.mode == "lag" and self.r_b is None:
            raise ValueError("mode 'lag' needs r_b (identified or assumed)")
        if self.mode == "bracket" and self.bracket_nm2 is None:
            raise ValueError("mode 'bracket' needs bracket_nm2")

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
            tau_days: Lag in days; None takes the record's ``tau_days``.

        Returns:
            Power per band, nm^2.
        """
        if self.mode == "bracket":
            return self.bracket_nm2
        tau = self.tau_days if tau_days is None else tau_days
        return jnp.maximum(self.a_b + self.c_b * tau - self.r_b, 0.0)

    def fourier_gain_nm(self, tau_days=None):
        """Per-band Fourier gain of the OTE drift prior: the root of the power.

        Args:
            tau_days: Lag in days; None takes the record's ``tau_days``.

        Returns:
            Gain per band, nm.
        """
        return jnp.sqrt(self.random_power_nm2(tau_days))

    def to_json(self, path):
        """Write the record as JSON (the stored form, by epoch).

        Args:
            path: Destination file.
        """
        body = {
            "epoch": self.epoch,
            "band_edges": np.asarray(self.band_edges, float).tolist(),
            "a_b": np.asarray(self.a_b, float).tolist(),
            "c_b": np.asarray(self.c_b, float).tolist(),
            "r_b": None if self.r_b is None else np.asarray(self.r_b, float).tolist(),
            "r_source": self.r_source,
            "mode": self.mode,
            "bracket_nm2": None
            if self.bracket_nm2 is None
            else np.asarray(self.bracket_nm2, float).tolist(),
            "arm": self.arm,
            "tau_days": self.tau_days,
            "pairs": [list(p) for p in self.pairs],
        }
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


class OpdPrior(eqx.Module):
    """Log prior of the two OPD offsets of a fit model (OTE field, SI modes).

    ``parts`` and ``__call__`` read ``model.instrument.d_ote_m`` and ``d_si_m``.

    Attributes:
        ote: The OTE offset law, an object with ``log_prob`` (meters).
        si_index: Flat indices of the exit-pupil disk.
        si_basis: Orthonormal (over the disk) Zernike basis, ``(n_disk, n_modes)``.
        si_sigma: Prior sd of each orthonormal coefficient (meters times
            ``sqrt(n_disk)``: a mode of RMS ``s`` has coefficient ``s sqrt(n_disk)``).
        si_eps: Per-pixel sd of the SI remainder outside the modes (meters).
    """

    ote: eqx.Module
    si_index: Array
    si_basis: Array
    si_sigma: Array
    si_eps: float = eqx.field(static=True)

    def parts(self, model):
        """The log-prior terms.

        Args:
            model: A model whose ``instrument`` has ``d_ote_m`` and ``d_si_m``.

        Returns:
            ``{"ote": ..., "si_modes": ..., "si_rest": ...}``.
        """
        ins = model.instrument
        si = jnp.ravel(ins.d_si_m)
        disk = si[self.si_index]
        coeff = self.si_basis.T @ disk
        rest2 = jnp.sum(si**2) - jnp.sum(coeff**2)
        return {
            "ote": self.ote.log_prob(ins.d_ote_m),
            "si_modes": -0.5 * jnp.sum((coeff / self.si_sigma) ** 2),
            "si_rest": -0.5 * rest2 / self.si_eps**2,
        }

    def __call__(self, model):
        """Total log prior.

        Args:
            model: As for ``parts``.

        Returns:
            The sum of the terms.
        """
        p = self.parts(model)
        return p["ote"] + p["si_modes"] + p["si_rest"]


def build_opd_prior(
    pupil_amplitude,
    ote,
    si_table,
    *,
    noll: Sequence[int] = SI_NOLL,
    floor_nm=5.0,
    eps_nm=2.0,
    diameter_samples=None,
    dtype=jnp.float32,
):
    """The ``OpdPrior`` of a run and a summary dict of its SI half.

    Args:
        pupil_amplitude: Pupil array; its support sets the Zernike disk.
        ote: The OTE offset law (an object with ``log_prob``), built by the caller.
        si_table: STPSF ``si_zernikes_coron_wfe.fits``.
        noll: SI Noll indices (4 to 21 by default).
        floor_nm: Floor on the SI widths (5 nm).
        eps_nm: Stiff per-pixel sd of the SI remainder (2 nm).
        diameter_samples: Zernike disk diameter in pixels; None takes the circle
            through the support's outermost pixel.
        dtype: Dtype of the stored arrays.

    Returns:
        The prior and the summary dict of its SI half.
    """
    noll = tuple(noll)
    modes = _zernike_modes(pupil_amplitude, noll, diameter_samples)
    index = np.flatnonzero(np.any(modes != 0, axis=0).ravel())
    q, _ = np.linalg.qr(modes.reshape(len(noll), -1)[:, index].T)
    sigma_nm = si_sigmas_nm(si_table, noll, floor_nm)
    prior = OpdPrior(
        ote=ote,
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
