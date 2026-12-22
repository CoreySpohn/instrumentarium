"""WSS-centred wavefront prior: mean, alignment term, SI widths and the lag record."""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from astropy.io import fits
from hwoutils.constants import m2nm, nm2m
from hwoutils.testing import ulps
from physicaloptix.elements import noll_zernike
from test_nircam import _write_bundle

from instrumentarium import NIRCamInputs, SiModePrior, build_si_mode_prior
from instrumentarium.wavefront_prior import (
    ALIGNMENT_NOLL,
    ALIGNMENT_SIGMA_NM,
    ALIGNMENT_SIGMA_WIDE_NM,
    SI_NOLL,
    AlignmentTerm,
    LagModelRecord,
    WssWavefrontPrior,
    _zernike_modes,
    field_term_opd_nm,
    map_agreement,
    si_sigmas_nm,
)

N = 48
_yy, _xx = np.indices((N, N))
_R = np.hypot(_xx - (N - 1) / 2, _yy - (N - 1) / 2)
SUPPORT = _R <= N / 2 - 1
AMP = SUPPORT.astype(float)


def _map_m(seed, rms_nm):
    """A smooth random OPD map in meters on the support."""
    rng = np.random.default_rng(seed)
    k = np.hypot(*np.meshgrid(np.fft.fftfreq(N), np.fft.fftfreq(N)))
    spec = np.fft.fft2(rng.normal(size=(N, N))) * np.exp(-((k / 0.12) ** 2))
    m = np.real(np.fft.ifft2(spec)) * SUPPORT
    return m * rms_nm * nm2m / np.sqrt(np.mean(m[SUPPORT] ** 2))


def _inputs(opd_m):
    return NIRCamInputs(
        pupil_amplitude=AMP,
        pupil_diameter_m=6.6,
        ote_opd_nm=-m2nm * opd_m,
    )


EPOCH = _map_m(1, 70.0)
FIELD = _map_m(2, 30.0)
REFERENCE_NM = -m2nm * (EPOCH + FIELD)


def test_field_term_sign_and_mean():
    """The field term is -1e9 times STPSF's map; the mean adds it, removing nothing."""
    assert np.allclose(field_term_opd_nm(FIELD), -m2nm * FIELD, atol=1e-4)
    prior = WssWavefrontPrior.from_inputs(_inputs(EPOCH), FIELD)
    _, rms_piston_removed_nm, corr = map_agreement(
        prior.ote_mean_nm, REFERENCE_NM, SUPPORT
    )
    assert rms_piston_removed_nm < 0.05
    assert corr > 0.9999


def test_bundle_ote_mean_sign_and_support(tmp_path):
    """Convert both STPSF maps and mask the mean using the pupil amplitude."""
    epoch_m = np.where(SUPPORT, EPOCH, 2.0 * nm2m)
    epoch_m[N // 2, N // 2] = 0.0
    field_m = FIELD + 3.0 * nm2m
    inputs = NIRCamInputs.from_bundle(_write_bundle(tmp_path, AMP, epoch_m))
    prior = WssWavefrontPrior.from_inputs(inputs, field_m)
    mean_nm = np.asarray(prior.ote_mean_nm)
    expected_nm = -m2nm * (epoch_m + field_m)
    # One unit conversion per map followed by one addition.
    atol = float(ulps(4, np.abs(mean_nm).max()))
    np.testing.assert_allclose(
        mean_nm[SUPPORT], expected_nm[SUPPORT], rtol=0, atol=atol
    )
    np.testing.assert_array_equal(mean_nm[~SUPPORT], 0)
    np.testing.assert_array_equal(prior.base_nm, inputs.ote_opd_nm)


def test_map_agreement_reports_both_rms_values():
    """A pure piston changes the raw RMS but leaves the centered comparison exact."""
    reference_nm = np.array([[1.0, 3.0], [-1.0, 0.0]])
    support = np.array([[True, True], [False, False]])
    candidate_nm = np.array([[2.0, 4.0], [27.0, -50.0]])
    assert map_agreement(candidate_nm, reference_nm, support) == (1.0, 0.0, 1.0)


def test_inputs_without_ote_map_are_refused():
    inputs = NIRCamInputs(pupil_amplitude=AMP, pupil_diameter_m=6.6)
    with pytest.raises(ValueError, match="ote_opd_nm"):
        WssWavefrontPrior.from_inputs(inputs, FIELD)


def _mutants():
    other = _map_m(3, 70.0)
    pgeo = _map_m(4, 190.0)
    return {
        "y_flip_field": (EPOCH, FIELD[::-1]),
        "y_flip_base": (EPOCH[::-1], FIELD),
        "one_pixel_shift_base": (np.roll(EPOCH, 1, axis=1), FIELD),
        "one_pixel_shift_field": (EPOCH, np.roll(FIELD, 1, axis=0)),
        "other_epoch_map": (other, FIELD),
        "pgeo_map": (pgeo, FIELD),
        "field_omitted": (EPOCH, np.zeros_like(FIELD)),
        "field_subtracted_twice": (EPOCH, -FIELD),
    }


@pytest.mark.parametrize("name", list(_mutants()))
def test_f1_mutants_fail(name):
    """Each mutant of the mean misses the 0.05 nm and 0.9999 limits of F1."""
    base_m, field_m = _mutants()[name]
    prior = WssWavefrontPrior.from_inputs(_inputs(base_m), field_m)
    _, rms_piston_removed_nm, corr = map_agreement(
        prior.ote_mean_nm, REFERENCE_NM, SUPPORT
    )
    assert rms_piston_removed_nm > 0.05 or corr < 0.9999


def test_alignment_term_defaults_and_basis():
    """Noll 4 to 11, 5 nm rms per mode, 1 nm rms over the full disk, and no edge.

    Fails if a mode stops at the disk, because the pupil has light in cells beyond it,
    or if it grows in the corners.
    """
    term = AlignmentTerm()
    assert term.noll == ALIGNMENT_NOLL == tuple(range(4, 12))
    assert term.sigma_nm == ALIGNMENT_SIGMA_NM == 5.0
    pupil = _R < N / 2
    basis = np.asarray(jax.jit(lambda: term.basis_nm(pupil))())
    assert basis.shape == (8, N, N)
    x, y = _xx - (N - 1) / 2, _yy - (N - 1) / 2
    rho = np.minimum(_R, (N - 1) / 2 + np.sqrt(0.5)) / ((N - 1) / 2)
    closed = [noll_zernike(j, rho, np.arctan2(y, x)) for j in term.noll]
    atol = float(ulps(64, np.abs(closed).max()))
    np.testing.assert_allclose(basis, closed, rtol=0, atol=atol)
    disk = _R <= (N - 1) / 2
    gram = basis[:, disk] @ basis[:, disk].T / disk.sum()
    assert np.allclose(gram, np.eye(8), atol=0.05)
    coeffs = np.arange(8.0)
    assert np.allclose(
        jax.jit(lambda c: term.opd_nm(pupil, c))(coeffs),
        np.tensordot(coeffs, basis, 1),
        rtol=1e-4,
        atol=1e-4,
    )
    sigma = ALIGNMENT_SIGMA_WIDE_NM
    assert sigma == 10.0
    wide = AlignmentTerm(sigma_nm=sigma)
    expected = -0.5 * np.sum((coeffs / sigma) ** 2) - 8 * np.log(
        sigma * np.sqrt(2 * np.pi)
    )
    assert float(wide.log_prob(coeffs)) == pytest.approx(expected, rel=1e-5)
    assert float(term.log_prob(np.zeros(8))) > float(term.log_prob(coeffs))


def test_alignment_term_rejects_traced_pupil():
    with pytest.raises(TypeError, match="concrete pupil_amplitude"):
        jax.jit(AlignmentTerm().basis_nm)(AMP)


@pytest.mark.parametrize(
    "kwargs", [{"sigma_nm": 0.0}, {"noll": (3, 4)}, {"noll": (4, 4)}]
)
def test_alignment_term_validation(kwargs):
    with pytest.raises(ValueError):
        AlignmentTerm(**kwargs)


def _si_table(path, spread_nm):
    """A table with LW group spreads set per mode and an unrelated group."""
    rng = np.random.default_rng(0)
    cols = [
        fits.Column(
            name="instrument",
            format="12A",
            array=["NIRCamLWA"] * 40 + ["NIRCamSWA"] * 5,
        )
    ]
    for j, s in zip(SI_NOLL, spread_nm, strict=True):
        z = np.concatenate([rng.normal(0, s * nm2m, 40), np.full(5, 1.0)])
        cols.append(fits.Column(name=f"Zernike_{j}", format="D", array=z))
    fits.HDUList([fits.PrimaryHDU(), fits.BinTableHDU.from_columns(cols)]).writeto(path)
    return path


def test_si_sigmas_floor_and_group(tmp_path):
    """Widths are the group spread, floored; other groups do not enter."""
    spread = np.where(np.arange(len(SI_NOLL)) % 2, 2.0, 12.0)
    table = _si_table(tmp_path / "si.fits", spread)
    sigma = si_sigmas_nm(table)
    assert sigma.shape == (18,)
    assert np.all(sigma[::2] > 8.0) and np.all(sigma[::2] < 16.0)
    assert np.all(sigma[1::2] == 5.0)
    with pytest.raises(ValueError, match="NIRCamLWB"):
        si_sigmas_nm(table, group="NIRCamLWB")


def test_si_mode_prior_terms(tmp_path):
    """One sigma of defocus and one of a pixel on the disk each cost half a nat.

    Fails if a map is charged for what it holds beyond the disk. Of the pixel the modes
    take a share, the square of its row of the basis.
    """
    table = _si_table(tmp_path / "si.fits", np.full(len(SI_NOLL), 9.0))
    dtype = jnp.asarray(1.0).dtype
    prior, summary = build_si_mode_prior(AMP, table, diameter_samples=N, dtype=dtype)
    assert isinstance(prior, SiModePrior)
    assert summary["si_noll"] == list(SI_NOLL)
    sigma_nm = si_sigmas_nm(table)[0]
    # Noll 4 is proportional to 2*rho**2 - 1. It is the first QR column up to
    # sign, so a map with RMS sigma_nm has coefficient +/- sigma_m * sqrt(n_disk).
    rho = _R / (N / 2)
    disk = rho <= 1
    defocus = np.where(disk, 2 * rho**2 - 1, 0)
    defocus_m = jnp.asarray(
        defocus * (sigma_nm * nm2m / np.sqrt(np.mean(defocus[disk] ** 2))), dtype
    )
    on_mode = prior.parts(defocus_m)
    half_nat = jnp.asarray(-0.5, dtype)
    assert float(on_mode["si_modes"]) == pytest.approx(
        -0.5, rel=0, abs=float(ulps(16, half_nat))
    )
    # One squared projection error per pixel, in units of the 2 nm remainder.
    residual_scale = jnp.asarray(0.5 * disk.sum() * (sigma_nm / 2.0) ** 2, dtype)
    assert float(on_mode["si_rest"]) == pytest.approx(
        0.0, rel=0, abs=float(ulps(16, ulps(16, residual_scale)))
    )
    assert prior.log_prob(defocus_m) == on_mode["si_modes"] + on_mode["si_rest"]
    # 5 nm of spherical aberration on the whole array, held beyond the disk.
    held_nm = 5.0 * np.asarray(_zernike_modes(AMP, (11,), N)[0])
    held = prior.parts(jnp.asarray(held_nm * nm2m, dtype))
    residual_scale = jnp.asarray(0.5 * disk.sum() * (5.0 / 2.0) ** 2, dtype)
    assert float(held["si_rest"]) == pytest.approx(
        0.0, rel=0, abs=float(ulps(16, ulps(16, residual_scale)))
    )
    at = (N // 2, N // 2)
    row = np.asarray(prior.si_basis)[
        np.flatnonzero(disk).searchsorted(at[0] * N + at[1])
    ]
    for where, cost in ((at, -0.5 * (1 - row @ row)), ((0, 0), 0.0)):
        rest = np.zeros((N, N))
        rest[where] = 2.0 * nm2m
        parts = prior.parts(jnp.asarray(rest, dtype))
        assert float(parts["si_rest"]) == pytest.approx(
            cost, rel=0, abs=float(ulps(64, half_nat))
        )


@pytest.mark.medium(reason="QR of 18 modes on the native 1023-sample STPSF disk")
def test_si_prior_coma_on_stpsf_disk(tmp_path):
    """Fails if the SI prior uses the entrance support or a 1018-sample disk.

    The synthetic Lyot stop closes one pixel where the coma is near 2 nm.
    On this symmetric disk horizontal coma (Noll 8) is orthogonal by parity to
    modes 4 through 7. Gram-Schmidt therefore assigns it wholly to column 8,
    with zero projection onto the remaining columns through Noll 21.
    """
    n = 1024
    y, x = np.ogrid[:n, :n]
    radius = (n - 1) / 2
    x, y = (x - radius) / radius, (y - radius) / radius
    rho2 = x**2 + y**2
    disk = rho2 <= 1
    assert disk.sum() == 821_904
    pupil = rho2 <= (n / (n - 1)) ** 2
    coma = np.where(disk, (3 * rho2 - 2) * x, 0)
    # An opaque Lyot pixel clips the coma. Scale on the open pixels to 5 nm RMS.
    rms = np.sqrt(np.mean(coma[disk] ** 2))
    missing = np.argmin(np.abs(coma * (5 / rms) - 2))
    field_nm = coma.copy()
    field_nm.flat[missing] = 0
    scale = 5 / np.sqrt(np.sum(field_nm**2) / (disk.sum() - 1))
    field_nm *= scale
    table = _si_table(tmp_path / "si.fits", np.full(len(SI_NOLL), 9.0))
    dtype = jnp.asarray(1.0).dtype
    prior, _ = build_si_mode_prior(pupil, table, dtype=dtype)

    # For the unit pixel e, Q.T @ e is just row e of the calibrated basis.
    # Clipping height h removes h * Q.T @ e from the coma coefficients.
    # Its residual h*(I-Q@Q.T)@e has squared norm h**2*(1-||Q.T@e||**2).
    index = np.flatnonzero(disk)
    row = np.asarray(prior.si_basis)[np.searchsorted(index, missing)].astype(float)
    h = coma.flat[missing] * scale
    coeff_nm = -h * row / np.sqrt(index.size)
    k = SI_NOLL.index(8)
    coeff_nm[k] += np.copysign(rms * scale, row[k] * h)
    expected_modes = -0.5 * np.sum((coeff_nm / si_sigmas_nm(table)) ** 2)
    expected_rest = -0.5 * (h / 2) ** 2 * (1 - row @ row)
    field_m = jnp.asarray(field_nm * nm2m, dtype)
    parts = prior.parts(field_m)
    # Pairwise reduction of n_disk samples plus the 18-column projection.
    n_ops = 2 * int(disk.sum()).bit_length() + len(SI_NOLL)
    atol = float(ulps(n_ops, np.asarray(1, dtype)))
    assert float(parts["si_rest"]) == pytest.approx(expected_rest, rel=0, abs=atol)
    assert float(prior.log_prob(field_m)) == pytest.approx(
        expected_modes + expected_rest, rel=0, abs=atol
    )
    np.testing.assert_array_equal(prior.si_index, index)
    # Every mode on a 1018-sample disk vanishes in this annulus, so this
    # residual cost alone bounds the mutant's entire log density.
    outside = rho2 > (1018 / (n - 1)) ** 2
    assert np.sum((field_nm[outside] / 2) ** 2) / 2 > 100 * abs(
        expected_modes + expected_rest
    )


def _record(**over):
    body = {
        "epoch": "O2022073001",
        "band_edges": [0.0, 2.0, 4.0, 8.0],
        "a_b": [30.0, 20.0, 4.0],
        "c_b": [10.0, 4.0, 1.0],
        "r_b": [15.0, 10.0, 5.0],
        "tau_days": 0.5,
        "pairs": [("R2022072902", "O2022073001", 1.8)],
    }
    body.update(over)
    return LagModelRecord(**body)


def test_lag_record_gain_and_roundtrip(tmp_path):
    """Random power is D(tau) - R clipped at zero; the gain is its root."""
    rec = _record()
    power = np.asarray(rec.random_power_nm2())
    assert np.allclose(power, [30 + 5 - 15, 20 + 2 - 10, 0.0])
    assert np.allclose(np.asarray(rec.fourier_gain_nm(1.0)), np.sqrt([25.0, 14.0, 0.0]))
    assert np.allclose(np.asarray(rec.band_centres), [1.0, np.sqrt(8.0), np.sqrt(32.0)])
    rec.to_json(tmp_path / "lag.json")
    back = LagModelRecord.from_json(tmp_path / "lag.json")
    assert back.epoch == rec.epoch and back.pairs == rec.pairs and back.tau_days == 0.5
    assert np.allclose(
        np.asarray(back.fourier_gain_nm()), np.asarray(rec.fourier_gain_nm())
    )
    np.testing.assert_array_equal(back.r_b, rec.r_b)


def test_lag_record_gain_gradient_at_zero_power():
    rec = _record(tau_days=1.0)

    def gain(c_b):
        return eqx.tree_at(lambda r: r.c_b, rec, c_b).fourier_gain_nm().sum()

    gradient = jax.grad(gain)(rec.c_b)
    assert np.isfinite(gradient).all()
    assert gradient[-1] == 0


def test_lag_record_bracket_mode_without_lag_coefficients(tmp_path):
    """A bracket-only record round-trips with its pair's power and no lag law."""
    rec = LagModelRecord(
        epoch="O2022073001",
        band_edges=[0.0, 2.0, 4.0, 8.0],
        tau_days=0.5,
        mode="bracket",
        arm="C",
        bracket_nm2=[40.0, 16.0, 1.0],
    )
    assert np.allclose(np.asarray(rec.fourier_gain_nm()), [np.sqrt(40.0), 4.0, 1.0])
    for method in (rec.random_power_nm2, rec.fourier_gain_nm):
        with pytest.raises(ValueError, match="tau_days"):
            method(99.0)
    rec.to_json(tmp_path / "c.json")
    back = LagModelRecord.from_json(tmp_path / "c.json")
    assert back.a_b is None and back.c_b is None
    assert back.r_b is None and back.mode == "bracket" and back.arm == "C"
    assert np.allclose(np.asarray(back.bracket_nm2), [40.0, 16.0, 1.0])


@pytest.mark.parametrize(
    ("over", "match"),
    [
        ({"c_b": [1.0, 2.0]}, "c_b"),
        ({"band_edges": [0.0, 2.0, 1.0, 8.0]}, "ascending"),
        ({"band_edges": [0.0, 2.0, 4.0]}, "shape"),
        ({"tau_days": -1.0}, "tau_days"),
        ({"mode": "bracket"}, "bracket_nm2"),
        ({"mode": "bracket", "bracket_nm2": [40.0, 1.0]}, "shape"),
        ({"mode": "bracket", "bracket_nm2": [40.0, -1.0, 1.0]}, "non-negative"),
        ({"a_b": None}, "a_b"),
        ({"r_b": None}, "r_b"),
        ({"mode": "other"}, "mode"),
    ],
)
def test_lag_record_validation(over, match):
    with pytest.raises(ValueError, match=match):
        _record(**over)
