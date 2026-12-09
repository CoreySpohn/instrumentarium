"""``NIRCamConfig.lyot_render``: the Lyot stop rendered bilinearly or from its geometry.

Truth sources and tolerance bases (synthetic inputs only, no instrument bundle):

- The default is today's path: ``"bilinear"`` builds the same ``SampledOptic`` as an
  omitted option, so the models are equal as trees and their images bitwise
  (exact-algebra).
- The geometric render is the sampled stop wherever the stop is at least 3 samples
  from its edge, where the C2 profile is clamped to exactly 0 or 1 (exact-algebra).
- An integer shift of the geometric stop is an exact roll of its zero-shift render
  (exact-algebra), and the band image at that shift equals the band built from the
  rolled stop to round-off (the shift seam moves the stop as moving the input does).
- The shift gradient of a band image loss under ``jit`` against central differences,
  at an integer and a fractional shift (floating-point, truncation).
- The planned band equals the unplanned one in image and shift gradient to round-off.
"""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from hwoutils.testing import ulps
from physicaloptix import GeometricStop
from physicaloptix.elements import SampledOptic
from test_nircam_band_path import NPUP, _band, _config, _pupil, _support
from test_nircam_band_path import _inputs as band_inputs

from instrumentarium import NIRCamConfig, NIRCamInputs, build_nircam_band

X64 = jax.config.jax_enable_x64
# tol: algorithm, central difference truncation and round-off of the band loss: x64 at
# h = 1e-4 and float32 at h = 1e-2, plus a floor of a few ulps of the loss over 2 h.
GRAD_STEP = 1e-4 if X64 else 1e-2
GRAD_RTOL = 1e-6 if X64 else 5e-3
OVERSAMPLE_STOP = 8


def _graded_lyot():
    """A graded Lyot stop (8x8 supersampled disk with a notch), 4.5 opaque samples
    from the array edge."""
    s = (np.arange(NPUP * OVERSAMPLE_STOP) + 0.5) / OVERSAMPLE_STOP - 0.5
    yy, xx = np.meshgrid(s, s, indexing="ij")
    x = (xx - (NPUP - 1) / 2) / NPUP
    y = (yy - (NPUP - 1) / 2) / NPUP
    clear = (x**2 + y**2 <= 0.36**2) & ~((x > 0.25) & (np.abs(y) < 0.05))
    return clear.reshape(NPUP, OVERSAMPLE_STOP, NPUP, OVERSAMPLE_STOP).mean(axis=(1, 3))


def _inputs(lyot=None):
    base = band_inputs()
    lyot = _graded_lyot() if lyot is None else lyot
    return NIRCamInputs(
        pupil_amplitude=base.pupil_amplitude,
        pupil_diameter_m=base.pupil_diameter_m,
        ote_opd_nm=base.ote_opd_nm,
        focal_mask=base.focal_mask,
        lyot_amplitude=jnp.asarray(lyot),
        si_support=base.si_support,
    )


def _shifted(model, shift):
    return eqx.tree_at(
        lambda m: m.path.stage("lyot_stop").shift_px, model, jnp.asarray(shift)
    )


def _image(model, source, shift):
    return _shifted(model, shift).image((source,)).data


def _loss(model, source):
    weight = jnp.asarray(
        np.random.default_rng(1).random(_image(model, source, (0, 0)).shape)
    )

    def loss(shift):
        return jnp.sum(weight * _image(model, source, shift))

    return loss


class TestDefault:
    def test_the_default_is_bilinear(self):
        assert _config().lyot_render == "bilinear"

    def test_bilinear_is_the_path_without_the_option(self):
        """Exact-algebra: the option at its default value builds the same model, a
        ``SampledOptic`` of the Lyot array at shift order 1, and the same image."""
        inputs, band = _inputs(), _band()
        plain, source = build_nircam_band(_config(), inputs, band)
        explicit, _ = build_nircam_band(_config(lyot_render="bilinear"), inputs, band)
        stop = plain.path.stage("lyot_stop")
        assert type(stop) is SampledOptic
        assert stop.shift_order == 1
        np.testing.assert_array_equal(
            np.asarray(stop.transmission), np.asarray(inputs.lyot_amplitude)
        )
        assert eqx.tree_equal(plain, explicit)
        shift = (0.4, -1.3)
        np.testing.assert_array_equal(
            np.asarray(_image(plain, source, shift)),
            np.asarray(_image(explicit, source, shift)),
        )


class TestGeometric:
    def test_the_stage_is_a_geometric_stop_matching_the_input_away_from_edges(self):
        """Exact-algebra: 3 or more samples from the edge the render is exactly the
        stop (0 or 1 there)."""
        lyot = _graded_lyot()
        model, _ = build_nircam_band(
            _config(lyot_render="geometric"), _inputs(lyot), _band()
        )
        stop = model.path.stage("lyot_stop")
        assert isinstance(stop, GeometricStop)
        render = np.asarray(stop.shifted_transmission())
        far = np.abs(np.asarray(stop.signed_distance_px)) >= 3.0
        assert far.sum() > NPUP**2 / 2
        np.testing.assert_array_equal(render[far], lyot[far])

    def test_an_integer_shift_is_an_exact_roll_through_the_build(self):
        """Exact-algebra for the stop render; round-off for the band image against the
        band built from the rolled stop (+x is a larger column, +y a larger row)."""
        lyot = _graded_lyot()
        config = _config(lyot_render="geometric", planned=False)
        model, source = build_nircam_band(config, _inputs(lyot), _band())
        shift = (1.0, -1.0)
        zero = (
            _shifted(model, (0.0, 0.0)).path.stage("lyot_stop").shifted_transmission()
        )
        moved = _shifted(model, shift).path.stage("lyot_stop").shifted_transmission()
        rolled = jnp.roll(zero, (-1, 1), axis=(0, 1))
        np.testing.assert_array_equal(np.asarray(moved), np.asarray(rolled))

        rebuilt, _ = build_nircam_band(
            config, _inputs(np.roll(lyot, (-1, 1), axis=(0, 1))), _band()
        )
        want = _image(rebuilt, source, (0.0, 0.0))
        got = _image(model, source, shift)
        np.testing.assert_allclose(
            np.asarray(got),
            np.asarray(want),
            rtol=0,
            atol=float(ulps(64 * NPUP, jnp.abs(want).max())),
        )

    @pytest.mark.parametrize("shift", [(1.0, 0.0), (0.35, -0.6)])
    def test_the_shift_gradient_under_jit_matches_central_differences(self, shift):
        """Floating-point: the band image loss is C2 in the shift, also at an integer
        shift; the floor is a few ulps of the loss over the difference step."""
        model, source = build_nircam_band(
            _config(lyot_render="geometric", lyot_max_shift_px=2.0), _inputs(), _band()
        )
        loss = _loss(model, source)
        shift = np.asarray(shift)
        got = np.asarray(jax.jit(jax.grad(loss))(jnp.asarray(shift)))
        assert np.all(np.isfinite(got))
        fast = jax.jit(loss)
        want = []
        for axis in range(2):
            step = np.zeros(2)
            step[axis] = GRAD_STEP
            plus = float(fast(jnp.asarray(shift + step)))
            minus = float(fast(jnp.asarray(shift - step)))
            want.append((plus - minus) / (2 * GRAD_STEP))
        value = float(fast(jnp.asarray(shift)))
        floor = 8 * float(jnp.finfo(got.dtype).eps) * value / (2 * GRAD_STEP)
        np.testing.assert_allclose(got, want, rtol=GRAD_RTOL, atol=floor)

    @pytest.mark.parametrize("free", [(), ("lyot_stop",), ("focal_mask", "lyot_stop")])
    def test_the_planned_band_equals_the_unplanned_one(self, free):
        """Round-off: the plan leaves the geometric stop out of the science window,
        so the planned image and shift gradient equal the unplanned ones."""
        inputs, band = _inputs(), _band()
        plain, source = build_nircam_band(
            _config(lyot_render="geometric", planned=False), inputs, band
        )
        planned, _ = build_nircam_band(
            _config(lyot_render="geometric", lyot_max_shift_px=2.0, free_stages=free),
            inputs,
            band,
        )
        shift = jnp.asarray([0.7, -1.2])
        want = _image(plain, source, shift)
        got = jax.jit(lambda s: _image(planned, source, s))(shift)
        np.testing.assert_allclose(
            np.asarray(got),
            np.asarray(want),
            rtol=0,
            atol=float(ulps(64 * NPUP, jnp.abs(want).max())),
        )
        grad_want = jax.grad(_loss(plain, source))(shift)
        grad_got = jax.jit(jax.grad(_loss(planned, source)))(shift)
        np.testing.assert_allclose(
            np.asarray(grad_got),
            np.asarray(grad_want),
            rtol=0,
            atol=float(ulps(64 * NPUP**2, jnp.abs(grad_want).max())),
        )


class TestErrors:
    def test_an_unknown_render_is_refused(self):
        with pytest.raises(ValueError, match="lyot_render must be one of"):
            _config(lyot_render="cubic")

    def test_a_geometric_render_with_the_stop_off_is_refused(self):
        with pytest.raises(ValueError, match="lyot_stop=False"):
            _config(lyot_render="geometric", lyot_stop=False)

    def test_a_geometric_render_without_a_lyot_input_is_refused(self):
        inputs = NIRCamInputs(
            pupil_amplitude=jnp.asarray(_pupil()),
            pupil_diameter_m=6.5,
            si_support=jnp.asarray(_support()),
        )
        config = _config(
            lyot_render="geometric", lyot_stop="auto", ote_opd=False, focal_mask=False
        )
        with pytest.raises(ValueError, match="resolves to absent"):
            build_nircam_band(config, inputs, _band())

    def test_a_complex_lyot_stop_is_refused_by_the_geometric_render(self):
        inputs = _inputs(_graded_lyot() * (1 + 0j))
        with pytest.raises(ValueError, match="real transmission"):
            build_nircam_band(_config(lyot_render="geometric"), inputs, _band())


def test_config_validation_names_the_field():
    """The option is static and checked at construction, like ``mask_transform``."""
    config = NIRCamConfig(
        wavelength_nm=3000.0, pixel_scale_arcsec=0.06, lyot_render="geometric"
    )
    assert config.lyot_render == "geometric"
