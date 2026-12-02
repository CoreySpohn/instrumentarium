"""Step compiler and the full-train interpreter on a small synthetic relay."""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from hwoutils.numerics import eps

from instrumentarium.roman_full import (
    RomanFull,
    compile_train,
    detector_image,
    polarization_maps,
    source_tilt,
)

LAM, N, D, DPIX = 550e-9, 64, 0.01, 32.0


def _steps():
    return [
        ("multiply", "tilt"),
        ("multiply", "pupil"),
        ("normalize",),
        ("lens", 0.5),
        ("propagate", 0.5, "focus", True),
        ("propagate", 0.25, "relay", False),
        ("lens", 0.25),
        ("propagate", 0.25, "pupil2", False),
        ("wavefront", "map"),
        ("propagate", 0.1, "pupil2", False),
    ]


def _arrays():
    x = (np.arange(N) - N // 2) / (DPIX / 2)
    pupil = (x[None, :] ** 2 + x[:, None] ** 2 <= 1.0).astype(float)
    return {
        "tilt": source_tilt(N, DPIX, 0.0, 0.0, LAM, LAM),
        "pupil": jnp.asarray(pupil),
        "map": jnp.zeros((N, N)),
    }


def _model():
    plan = compile_train(
        _steps(), lam_m=LAM, n=N, beam_diameter_m=D, pupil_diam_pix=DPIX
    )
    model = RomanFull(
        arrays=_arrays(),
        program=plan.program,
        n=N,
        lam_m=LAM,
        pupil_diam_pix=DPIX,
        final_dx_m=plan.final.dx,
    )
    return plan, model


def test_compile_records_beams_and_unique_taps():
    plan, _ = _model()
    assert plan.taps == ("focus", "relay", "pupil2", "pupil2#2")
    assert len(plan.beams) == len(_steps())
    assert plan.beams[4].dx == plan.beams[0].dx


def test_run_conserves_energy_and_returns_taps():
    """Four FFTs across the relays each span two log2(N) axes before the final
    energy reduction.
    """
    _, model = _model()
    out = eqx.filter_jit(lambda m: m(taps=("focus", "pupil2")))(model)
    assert set(out) == {"focus", "pupil2", "end"}
    for k in out:
        assert float(jnp.sum(jnp.abs(out[k]) ** 2)) == pytest.approx(
            1.0, rel=8 * N.bit_length() * eps(out[k].dtype), abs=0
        )


def test_gradient_through_a_map():
    _, model = _model()

    def loss(opd):
        m = eqx.tree_at(lambda mm: mm.arrays["map"], model, opd)
        return jnp.sum(jnp.abs(m()["end"][:8, :8]) ** 2)

    g = jax.grad(loss)(model.arrays["map"])
    assert bool(jnp.all(jnp.isfinite(g)))


def test_unknown_step_rejected():
    with pytest.raises(ValueError, match="unknown step"):
        compile_train(
            [("bogus",)], lam_m=LAM, n=N, beam_diameter_m=D, pupil_diam_pix=DPIX
        )


@pytest.mark.float32_only(reason="checks complex64 propagation with x64 disabled")
def test_runs_without_x64():
    _, model = _model()
    end = model()["end"]
    assert end.dtype == jnp.complex64
    assert bool(jnp.all(jnp.isfinite(end)))


def test_detector_image_orientation_and_zoom():
    f = jnp.zeros((64, 64), complex).at[32, 40].set(1.0)
    img = detector_image(f, dx_m=1e-5, lam_m=LAM, defocus_c=0.0, output_dim=21, mag=1.0)
    ref = np.roll(np.rot90(np.fliplr(np.asarray(f)), 3), (1, 1), axis=(0, 1))
    ref = ref[32 - 10 : 32 + 11, 32 - 10 : 32 + 11]
    assert np.allclose(np.abs(np.asarray(img)), np.abs(ref), atol=1e-12)


def test_polarization_average_of_unit_piston_is_flat():
    zamp = np.zeros((2, 2, 6, 22))
    zamp[..., 0] = 1.0
    zpha = np.zeros((2, 2, 6, 22))
    amp, pha = polarization_maps(zamp, zpha, 575e-9, 309.0, 10)
    assert amp.shape == (340, 340)
    assert np.allclose(amp, 1.0)
    assert np.allclose(pha, 0.0)


def test_polarization_rejects_unsupported_condition():
    z = np.zeros((2, 2, 6, 22))
    with pytest.raises(ValueError, match="condition"):
        polarization_maps(z, z, 575e-9, 309.0, 5)


def test_build_helpers_are_public_on_roman_full():
    from instrumentarium import roman_full

    for name in (
        "PilotBeam",
        "plan_propagate",
        "plan_lens",
        "resample_map",
        "ellipse_mask",
        "noll_z6",
    ):
        assert name in roman_full.__all__
        assert callable(getattr(roman_full, name))


@pytest.mark.float64_only(
    reason="wavefront command finite differences at a 1e-11 m step"
)
def test_dm_height_jacobian_matches_finite_differences():
    """A directional derivative through one actuator equals central differences."""
    inf_dx, pitch = 0.2e-3, 1e-3
    xi = (np.arange(21) - 10) * inf_dx
    influence = np.exp(-(xi[None, :] ** 2 + xi[:, None] ** 2) / (0.6 * pitch) ** 2)
    geometry = (
        ("influence_dx_m", inf_dx),
        ("influence_pitch_m", pitch),
        ("pitch_m", pitch),
        ("center_act", (3.5, 3.5)),
        ("tilt_deg", (9.65, 0.0, 0.0)),
        ("flip_lr", False),
    )
    steps = [
        ("multiply", "pupil"),
        ("normalize",),
        ("dm", "dm1", geometry),
        ("lens", 0.5),
        ("propagate", 0.5, "focus", True),
    ]
    plan = compile_train(steps, lam_m=LAM, n=N, beam_diameter_m=D, pupil_diam_pix=DPIX)
    arrays = {**_arrays(), "dm1": jnp.zeros((8, 8)), "dm1_influence": influence}
    model = RomanFull(
        arrays=arrays,
        program=plan.program,
        n=N,
        lam_m=LAM,
        pupil_diam_pix=DPIX,
        final_dx_m=plan.final.dx,
    )

    def loss(h):
        m = eqx.tree_at(lambda mm: mm.arrays["dm1"], model, h)
        return jnp.sum(
            jnp.abs(m()["end"][N // 2 - 3 : N // 2 + 4, N // 2 + 2 : N // 2 + 9]) ** 2
        )

    h0 = jnp.asarray(np.random.default_rng(0).normal(0.0, 5e-9, (8, 8)))
    v = jnp.zeros((8, 8)).at[3, 4].set(1.0)
    _, jvp = jax.jvp(loss, (h0,), (v,))
    eps = 1e-11
    fd = (loss(h0 + eps * v) - loss(h0 - eps * v)) / (2 * eps)
    assert float(jvp) == pytest.approx(float(fd), rel=1e-5)
    assert abs(float(jvp)) > 0.0


def _closed_form_terms(x, y):
    """The 22 Noll terms as explicit polynomials (an independent reference)."""
    r2 = x**2 + y**2
    r = np.sqrt(r2)
    r3, r4, r5, r6 = r**3, r**4, r**5, r**6
    t = np.arctan2(y, x)
    return [
        np.ones_like(r),
        2 * x,
        2 * y,
        np.sqrt(3) * (2 * r2 - 1),
        np.sqrt(6) * r2 * np.sin(2 * t),
        np.sqrt(6) * r2 * np.cos(2 * t),
        np.sqrt(8) * (3 * r3 - 2 * r) * np.sin(t),
        np.sqrt(8) * (3 * r3 - 2 * r) * np.cos(t),
        np.sqrt(8) * r3 * np.sin(3 * t),
        np.sqrt(8) * r3 * np.cos(3 * t),
        np.sqrt(5) * (6 * r4 - 6 * r2 + 1),
        np.sqrt(10) * (4 * r4 - 3 * r2) * np.cos(2 * t),
        np.sqrt(10) * (4 * r4 - 3 * r2) * np.sin(2 * t),
        np.sqrt(10) * r4 * np.cos(4 * t),
        np.sqrt(10) * r4 * np.sin(4 * t),
        np.sqrt(12) * (10 * r5 - 12 * r3 + 3 * r) * np.cos(t),
        np.sqrt(12) * (10 * r5 - 12 * r3 + 3 * r) * np.sin(t),
        np.sqrt(12) * (5 * r5 - 4 * r3) * np.cos(3 * t),
        np.sqrt(12) * (5 * r5 - 4 * r3) * np.sin(3 * t),
        np.sqrt(12) * r5 * np.cos(5 * t),
        np.sqrt(12) * r5 * np.sin(5 * t),
        np.sqrt(7) * (20 * r6 - 30 * r4 + 12 * r2 - 1),
    ]


# tol: algorithm, summation order and the owner's radial sums differ from the loop
# and explicit polynomials by a few ULP of the map scale (measured 7e-16; 4x margin
# rounded up)
POLARIZATION_RTOL = 3e-15


@pytest.mark.parametrize(
    ("nlam", "lam_m", "condition"),
    [(6, 575e-9, 1), (6, 950e-9, -2), (11, 460e-9, 2), (11, 925e-9, 10)],
)
def test_polarization_maps_match_explicit_noll_terms(nlam, lam_m, condition):
    """Maps equal a loop over explicit Noll polynomials, to 1.1 pupil diameters."""
    rng = np.random.default_rng(3)
    zamp = rng.normal(size=(2, 2, nlam, 22)) * 1e-2
    zpha = rng.normal(size=(2, 2, nlam, 22)) * 1e-9
    pupil_diam_pix = 64.0
    amp, pha = polarization_maps(zamp, zpha, lam_m, pupil_diam_pix, condition)

    lams = (np.arange(nlam) * (500 // (nlam - 1)) + 450) * 1.0e-9
    n = (round(pupil_diam_pix * 1.1) // 2) * 2
    x = (np.arange(n) - n // 2) / (pupil_diam_pix / 2.0)
    basis = _closed_form_terms(x[None, :], x[:, None])
    conditions = (-1, 1, -2, 2) if condition == 10 else (condition,)
    amp_ref = np.zeros((n, n))
    pha_ref = np.zeros((n, n))
    for c in conditions:
        i, j = (0 if abs(c) == 1 else 1), (0 if c < 0 else 1)
        a = np.zeros((n, n)) + np.interp(lam_m, lams, zamp[i, j, :, 0])
        p = np.zeros((n, n))
        for k in range(1, 22):
            a += np.interp(lam_m, lams, zamp[i, j, :, k]) * basis[k]
            p += np.interp(lam_m, lams, zpha[i, j, :, k]) * basis[k]
        amp_ref += a / len(conditions)
        pha_ref += p / len(conditions)
    assert np.hypot(*np.meshgrid(x, x)).max() > 1.0
    np.testing.assert_allclose(
        amp, amp_ref, rtol=0, atol=POLARIZATION_RTOL * np.abs(amp_ref).max()
    )
    np.testing.assert_allclose(
        pha, pha_ref, rtol=0, atol=POLARIZATION_RTOL * np.abs(pha_ref).max()
    )
