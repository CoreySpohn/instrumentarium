"""WSS-centred wavefront prior: mean, alignment term, SI widths and the lag record."""

import types

import jax.numpy as jnp
import numpy as np
import pytest
from astropy.io import fits

from instrumentarium import NIRCamInputs
from instrumentarium.wavefront_prior import (
    ALIGNMENT_NOLL,
    ALIGNMENT_SIGMA_NM,
    SI_NOLL,
    AlignmentTerm,
    LagModelRecord,
    WssWavefrontPrior,
    build_opd_prior,
    field_term_opd_nm,
    map_agreement,
    si_sigmas_nm,
)

N = 48
_yy, _xx = np.indices((N, N))
_R = np.hypot(_xx - (N - 1) / 2, _yy - (N - 1) / 2)
SUPPORT = _R <= N / 2 - 1
NM = 1e-9


def _map_m(seed, rms_nm):
    """A smooth random OPD map in meters on the support."""
    rng = np.random.default_rng(seed)
    k = np.hypot(*np.meshgrid(np.fft.fftfreq(N), np.fft.fftfreq(N)))
    spec = np.fft.fft2(rng.normal(size=(N, N))) * np.exp(-((k / 0.12) ** 2))
    m = np.real(np.fft.ifft2(spec)) * SUPPORT
    return m * rms_nm * NM / np.sqrt(np.mean(m[SUPPORT] ** 2))


def _inputs(opd_m):
    return NIRCamInputs(
        pupil_amplitude=SUPPORT.astype(float),
        pupil_diameter_m=6.6,
        ote_opd_nm=-1e9 * opd_m,
    )


EPOCH = _map_m(1, 70.0)
FIELD = _map_m(2, 30.0)
REFERENCE_NM = -1e9 * (EPOCH + FIELD)


def test_field_term_sign_and_mean():
    """The field term is -1e9 times STPSF's map; the mean adds it, removing nothing."""
    assert np.allclose(field_term_opd_nm(FIELD), -1e9 * FIELD, atol=1e-4)
    prior = WssWavefrontPrior.from_inputs(_inputs(EPOCH), FIELD)
    rms, corr = map_agreement(prior.ote_mean_nm, REFERENCE_NM, SUPPORT)
    assert rms < 0.05
    assert corr > 0.9999


def test_inputs_without_ote_map_are_refused():
    inputs = NIRCamInputs(pupil_amplitude=SUPPORT.astype(float), pupil_diameter_m=6.6)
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
    rms, corr = map_agreement(prior.ote_mean_nm, REFERENCE_NM, SUPPORT)
    assert rms > 0.05 or corr < 0.9999


def test_alignment_term_defaults_and_basis():
    """Noll 4 to 11, 5 nm provisional width, unit-rms orthogonal modes."""
    term = AlignmentTerm()
    assert term.noll == ALIGNMENT_NOLL == tuple(range(4, 12))
    assert term.sigma_nm == ALIGNMENT_SIGMA_NM == 5.0
    basis = np.asarray(term.basis_nm(SUPPORT.astype(float)))
    assert basis.shape == (8, N, N)
    disk = np.any(basis != 0, axis=0)
    gram = basis[:, disk] @ basis[:, disk].T / disk.sum()
    assert np.allclose(gram, np.eye(8), atol=0.05)
    coeffs = np.arange(8.0)
    assert np.allclose(
        term.opd_nm(SUPPORT.astype(float), coeffs),
        np.tensordot(coeffs, basis, 1),
        rtol=1e-4,
        atol=1e-4,
    )
    sigma = 7.0
    wide = AlignmentTerm(sigma_nm=sigma)
    expected = -0.5 * np.sum((coeffs / sigma) ** 2) - 8 * np.log(
        sigma * np.sqrt(2 * np.pi)
    )
    assert float(wide.log_prob(coeffs)) == pytest.approx(expected, rel=1e-5)
    assert float(term.log_prob(np.zeros(8))) > float(term.log_prob(coeffs))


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
        z = np.concatenate([rng.normal(0, s * NM, 40), np.full(5, 1.0)])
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


def test_opd_prior_si_terms(tmp_path):
    """A mode at its width costs half a nat; a 2 nm pixel remainder costs a quarter."""
    table = _si_table(tmp_path / "si.fits", np.full(len(SI_NOLL), 9.0))
    ote = types.SimpleNamespace(log_prob=lambda d: jnp.zeros(()))
    amp = SUPPORT.astype(float)
    prior, summary = build_opd_prior(amp, ote, table)
    assert summary["si_noll"] == list(SI_NOLL)
    sigma = si_sigmas_nm(table)
    mode = np.asarray(AlignmentTerm(noll=(4,)).basis_nm(amp))[0]

    def parts(si_m):
        model = types.SimpleNamespace(
            instrument=types.SimpleNamespace(
                d_ote_m=jnp.zeros((N, N)), d_si_m=jnp.asarray(si_m)
            )
        )
        return prior.parts(model)

    on_mode = parts(mode * sigma[0] * NM)
    assert float(on_mode["si_modes"]) == pytest.approx(-0.5, rel=0.05)
    assert abs(float(on_mode["si_rest"])) < 0.05
    rest = np.zeros((N, N))
    rest[N // 2, N // 2] = 2.0 * NM
    assert float(parts(rest)["si_rest"]) < -0.25


def _record(**over):
    body = {
        "epoch": "O2022073001",
        "band_edges": [0.0, 2.0, 4.0, 8.0],
        "a_b": [30.0, 20.0, 4.0],
        "c_b": [10.0, 4.0, 1.0],
        "r_b": [15.0, 10.0, 5.0],
        "r_source": "assumed",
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
    assert back.r_source == "assumed"


def test_lag_record_bracket_mode_with_unidentified_r(tmp_path):
    """R unidentified: the record reads the bracketing pair's power."""
    rec = _record(
        r_b=None,
        r_source="unidentified",
        mode="bracket",
        arm="C",
        bracket_nm2=[40.0, 16.0, 1.0],
    )
    assert np.allclose(np.asarray(rec.fourier_gain_nm(99.0)), [np.sqrt(40.0), 4.0, 1.0])
    rec.to_json(tmp_path / "c.json")
    back = LagModelRecord.from_json(tmp_path / "c.json")
    assert back.r_b is None and back.mode == "bracket" and back.arm == "C"
    assert np.allclose(np.asarray(back.bracket_nm2), [40.0, 16.0, 1.0])


@pytest.mark.parametrize(
    "over",
    [
        {"c_b": [1.0, 2.0]},
        {"band_edges": [0.0, 2.0, 1.0, 8.0]},
        {"band_edges": [0.0, 2.0, 4.0]},
        {"tau_days": -1.0},
        {"mode": "bracket"},
        {"r_b": None},
        {"mode": "other"},
    ],
)
def test_lag_record_validation(over):
    with pytest.raises(ValueError):
        _record(**over)
