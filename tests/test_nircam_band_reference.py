"""Stored outputs of the NIRCam band paths.

Cases: the full band (focal mask, Lyot stop, OTE OPD, SI OPD cube, off-axis
source) and the bare three-node band, each through ``build_nircam_band``; for
the full band also the gradient of the image sum with respect to the two
fitting offsets, and the per-node construction ``nircam_band_image``.

Roundings allowed per float leaf, at the leaf's peak magnitude: 64. Basis: the
stored values are CPU output on one Mac, and a rerun there reproduces them
bitwise; another XLA build vectorizes the FFTs and reductions differently, so 64
roundings is the allowance for that, the same as the other stored pins in this
stack.

Regenerate one lane's values by running this file under that lane with
``INSTRUMENTARIUM_REGEN_GOLDEN=1``.
"""

from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from hwoutils.testing import PeakUlps, stored_reference
from test_band_oracle import nircam_band_image
from test_nircam_band_path import _band, _config, _inputs

from instrumentarium import build_nircam_band

STORED = Path(__file__).parent / "data" / "nircam_band_reference.npz"
_BOUND = PeakUlps(64)
_BARE_NODES = (3000.0, 3300.0, 3600.0)
_BARE_WEIGHTS = (1.0, 3.0, 2.0)


def _loss(offset, shift, model, source, weight):
    model = eqx.tree_at(lambda m: m.path.stage("ote_offset").opd_nm, model, offset)
    model = eqx.tree_at(lambda m: m.path.stage("lyot_stop").shift_px, model, shift)
    return jnp.sum(weight * model.image((source,)).data)


def test_nircam_band_stored_outputs(precision):
    config, inputs, band = _config(), _inputs(), _band()
    model, source = build_nircam_band(config, inputs, band)
    image = np.asarray(model.image((source,)).data)
    weight = jnp.asarray(
        np.random.default_rng(1).uniform(0.5, 1.5, image.shape), dtype=image.dtype
    )
    zeros = jnp.zeros_like(model.entrance.data.real)
    grad_offset, grad_shift = jax.grad(_loss, argnums=(0, 1))(
        zeros, jnp.zeros(2, dtype=zeros.dtype), model, source, weight
    )
    bare_config = _config(
        ote_opd=False, focal_mask=False, lyot_stop=False, si_wfe=False
    )
    bare_model, bare_source = build_nircam_band(
        bare_config, _inputs(), _band(_BARE_NODES, _BARE_WEIGHTS, cube=None)
    )
    values = {
        "full": image,
        "full_oracle": np.asarray(nircam_band_image(config, inputs, band).data),
        "full_grad_offset": np.asarray(grad_offset),
        "full_grad_shift": np.asarray(grad_shift),
        "bare": np.asarray(bare_model.image((bare_source,)).data),
    }
    stored_reference(STORED, precision, values, _BOUND, "INSTRUMENTARIUM_REGEN_GOLDEN")
