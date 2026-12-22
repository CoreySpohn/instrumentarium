"""Construction-time leaves of the NIRCam and Roman containers are strong arrays."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from instrumentarium import NIRCamBand, NIRCamInputs, RomanCompact, RomanFull

NPIX = 16


def _roman_compact(fpm, cast):
    flat = cast(np.zeros((4, 4)))
    return RomanCompact(
        pupil=flat,
        lyot=flat,
        pupil_mask=flat,
        fpm=cast(fpm),
        kind="hlc",
        n_small=4,
        n_big=4,
        pupil_diam_pix=2.0,
        fpm_sampling_lod=1.0,
        fpm_lam0_nm=500.0,
        lam0_nm=500.0,
        dm1_surface_m=flat,
        dm2_surface_m=flat,
        dm1_wfe_m=flat,
        dm2_wfe_m=flat,
    )


def _leaf_cases(cast):
    flat = cast(np.ones((NPIX, NPIX)))
    return {
        "roman_compact": (
            _roman_compact(np.ones((3, 3)), cast),
            [
                "pupil",
                "lyot",
                "pupil_mask",
                "fpm",
                "dm1_surface_m",
                "dm2_surface_m",
                "dm1_wfe_m",
                "dm2_wfe_m",
            ],
            "float",
        ),
        "roman_compact_complex_mask": (
            _roman_compact(np.ones((3, 3), complex), cast),
            ["fpm"],
            "complex",
        ),
        "nircam_inputs": (
            NIRCamInputs(
                pupil_amplitude=flat,
                pupil_diameter_m=6.5,
                ote_opd_nm=flat,
                lyot_amplitude=flat,
                si_opd_nm=flat,
                si_support=flat,
                si_wavelength_nm=3300.0,
            ),
            [
                "pupil_amplitude",
                "ote_opd_nm",
                "lyot_amplitude",
                "si_opd_nm",
                "si_support",
            ],
            "float",
        ),
        "nircam_band": (
            NIRCamBand(
                wavelengths_nm=(3300.0,),
                weights=(1.0,),
                si_opd_nm=cast(np.zeros((1, 4, 4))),
            ),
            ["si_opd_nm"],
            "float",
        ),
    }


def _narrow(value):
    """NumPy float32 or complex64, the input a float64 build must widen."""
    return np.asarray(value, np.complex64 if np.iscomplexobj(value) else np.float32)


@pytest.mark.parametrize("case", list(_leaf_cases(_narrow)))
def test_converted_fields_are_strong_leaves(case):
    """Host float32 and complex64 values become strong float64 and complex128 leaves."""
    module, names, kind = _leaf_cases(_narrow)[case]
    expected = {"float": jnp.float64, "complex": jnp.complex128}[kind]
    for name in names:
        leaf = getattr(module, name)
        assert isinstance(leaf, jax.Array), name
        assert leaf.dtype == expected, name
        assert not leaf.weak_type, name


def test_roman_full_arrays_are_strong_leaves_of_their_kind():
    """Each array keeps its kind (a phasor stays complex, a mask stays boolean)
    in the active precision. Truth source: the leaf rule; exact dtypes."""
    model = RomanFull(
        arrays={
            "tilt": np.ones((2, 2), complex),
            "map": np.zeros((2, 2)),
            "mask": np.ones((2, 2), bool),
        },
        program=(),
        n=2,
        lam_m=5e-7,
        pupil_diam_pix=1.0,
        final_dx_m=1e-5,
    )
    want = {"tilt": jnp.complex128, "map": jnp.float64, "mask": jnp.bool_}
    for key, dtype in want.items():
        assert isinstance(model.arrays[key], jax.Array)
        assert model.arrays[key].dtype == dtype, key
        assert not model.arrays[key].weak_type, key
