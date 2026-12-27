"""Cross-code benchmark: the NIRCam camera against STPSF 2.2.0 references.

Compared is ``nircam_optics``, the live optic that observes, built from an exported
prescription bundle. The library reads only the bundle and never calls STPSF.

Reference-required. The bundle is found through ``INSTRUMENTARIUM_NIRCAM_BUNDLE``
(the bundle directory) and the references through
``INSTRUMENTARIUM_NIRCAM_REFERENCE``. ``make_stpsf_references.py`` beside this file
writes the references from STPSF 2.2.0 and its public data, and says how to run it.
With ``INSTRUMENTARIUM_REQUIRE_REFERENCES=1`` an absent bundle or reference is a
failure and so is a run that executed no case; otherwise it skips with a reason.
Every reference array is checked against its manifest hash first.

Products compared: the ideal optical OVERSAMP image and the matched DET_SAMP
(pixel-integrated once by a 4 x 4 block sum in both codes), normalized once to unit
entrance-pupil energy. ``U`` is the STPSF unocculted peak of the same product and
wavelength set.

Each masked case is compared twice:

- **as built**, with the stop as the outline that the camera draws from the raster of
  the bundle;
- **with the raster** of the bundle in place of that outline. STPSF multiplies by
  this raster, so this holds the mask and the relay to tighter bounds than the
  reconstruction of the stop allows.

Tolerances come from refinement of each side and not from the cross-code residual.
The no-mask cases share the pupil raster, the output samples and the finite sums,
so they must agree to a floating-point floor (1e-12).

With the raster, the masked cases differ only in the sampling of the mask plane.
Their bounds are the mask-pitch envelope of this library plus the reference's own
mask-plane sampling envelope, measured by refining each setting, for c-mask335r at
(0, 0) and (+1.0, +0.5) and c-mask335r-ote-si at (0, 0) (3350 nm) and for a
three-node F335M band of the first two. The remaining masked cases take the bound of
the refined case with the same leakage source (the 0.01 arcsec pointing cases and the
SI-only case take the centered bound, the OTE-only case the OTE + SI bound):
coverage by analogy. These bounds are gates whose containment holds by construction,
since the residual is the sampling difference they are built from.

As built, the bound adds the envelope of the reconstruction of the stop: the change
of the image of this library when the outline is drawn from the raster averaged over
2 x 2 samples instead of the raster itself, rounded up to one figure. It was measured
on every masked case at 3350 nm and on the two masked band cases, without a
reference.

DET_SAMP bounds follow from ``max|d_det| <= 16 max|d_over|``.

Negative controls: the entrance pupil flipped top to bottom, the source displaced by
half an OVERSAMP sample and the mask attenuation applied twice (amplitude
transmission squared) must each exceed the as-built bound.
"""

import dataclasses
import hashlib
import json
import math

import equinox as eqx
import jax.numpy as jnp
import numpy as np
import pytest
from optixstuff.grids import PixelGrid
from optixstuff.spectral import Band
from physicaloptix.core import PlaneKind
from physicaloptix.elements import SampledOptic

from instrumentarium import NIRCamInputs
from instrumentarium.nircam_optics import nircam_optics

pytestmark = [
    pytest.mark.slow,
    pytest.mark.float64_only(reason="sampled light requires double precision"),
]

fits = pytest.importorskip("astropy.io.fits")


def _sum(*bounds):
    return {k: sum(b[k] for b in bounds) for k in bounds[0]}


def _bound(max_abs_diff_over_U, total_rel, peak_rel):
    return {
        "max_abs_diff_over_U": max_abs_diff_over_U,
        "total_rel": total_rel,
        "peak_rel": peak_rel,
    }


NO_MASK = _bound(1e-12, 1e-12, 1e-12)
CENTERED = _bound(3e-9, 5e-4, 6e-4)
OFF_AXIS = _bound(2e-7, 2e-6, 3e-6)
OTE_SI = _bound(6e-9, 2e-5, 2e-4)
BAND_CENTERED = _bound(2e-9, 3e-4, 4e-4)
BAND_OFF_AXIS = _bound(3e-7, 4e-6, 7e-6)

# The envelope of the reconstruction of the stop.
STOP_CENTERED = _bound(2e-8, 3e-3, 4e-3)
STOP_OFF_AXIS = _bound(9e-5, 2e-3, 3e-3)
STOP_OTE = _bound(5e-8, 2e-3, 3e-3)

_STAGES = {
    "a-pupil": (False, False, False),
    "b-pupil-ote": (False, True, False),
    "c-mask335r": (True, False, False),
    "c-mask335r-ote": (True, True, False),
    "c-mask335r-si": (True, False, True),
    "c-mask335r-ote-si": (True, True, True),
}
# (stage, source, bound with the raster, envelope of the stop, band)
MONO_CASES = [
    ("a-pupil", (0.0, 0.0), NO_MASK, None),
    ("a-pupil", (1.0, 0.5), NO_MASK, None),
    ("a-pupil", (0.01, 0.0), NO_MASK, None),
    ("a-pupil", (0.0, 0.01), NO_MASK, None),
    ("b-pupil-ote", (0.0, 0.0), NO_MASK, None),
    ("c-mask335r", (0.0, 0.0), CENTERED, STOP_CENTERED),
    ("c-mask335r", (1.0, 0.5), OFF_AXIS, STOP_OFF_AXIS),
    ("c-mask335r", (0.01, 0.0), CENTERED, STOP_CENTERED),
    ("c-mask335r", (0.0, 0.01), CENTERED, STOP_CENTERED),
    ("c-mask335r-ote", (0.0, 0.0), OTE_SI, STOP_OTE),
    ("c-mask335r-si", (0.0, 0.0), CENTERED, STOP_CENTERED),
    ("c-mask335r-ote-si", (0.0, 0.0), OTE_SI, STOP_OTE),
]
BAND_CASES = [
    ("a-pupil", (0.0, 0.0), NO_MASK, None),
    ("c-mask335r", (0.0, 0.0), BAND_CENTERED, STOP_CENTERED),
    ("c-mask335r", (1.0, 0.5), BAND_OFF_AXIS, STOP_OFF_AXIS),
]
BAND_SUFFIX = "_f335m_n9"


def _case_id(stage, source):
    return f"{stage}_x{source[0]:+.3f}_y{source[1]:+.3f}"


def _runs(cases, suffix):
    """Each case as built, and each masked case with the raster of the stop too."""
    for stage, source, bound, stop in cases:
        name = _case_id(stage, source) + suffix
        yield pytest.param(
            name,
            stage,
            source,
            False,
            bound if stop is None else _sum(bound, stop),
            id=name,
        )
        if stop is not None:
            yield pytest.param(name, stage, source, True, bound, id=f"{name}-raster")


def _sha256_array(arr):
    arr = np.ascontiguousarray(arr)
    h = hashlib.sha256()
    h.update(str(arr.dtype).encode())
    h.update(str(arr.shape).encode())
    h.update(arr.tobytes())
    return h.hexdigest()


@pytest.fixture(scope="module")
def bench(nircam_bundle_dir, nircam_reference_dir):
    configuration = json.loads((nircam_bundle_dir / "manifest.json").read_text())[
        "configuration"
    ]
    references = json.loads((nircam_reference_dir / "manifest.json").read_text())
    assert references["pixelscale_arcsec"] == configuration["pixelscale_arcsec"]
    return {
        # OVERSAMP is the undistorted image before STPSF rotates it.
        "inputs": NIRCamInputs.from_bundle(nircam_bundle_dir, v3_idl_y_angle_deg=0.0),
        "cases": references["cases"],
        "reference_dir": nircam_reference_dir,
        "pixelscale": configuration["pixelscale_arcsec"],
        "fov": configuration["fov_pixels"],
        "oversample": configuration["detector_oversample"],
    }


def _reference(bench, name):
    """OVERSAMP, DET_SAMP and the record of one reference."""
    entry = bench["cases"].get(name)
    assert entry is not None, f"the manifest lists no reference {name}"
    path = bench["reference_dir"] / entry["path"]
    over = np.asarray(fits.getdata(path, extname="OVERSAMP"), dtype=np.float64)
    det = np.asarray(fits.getdata(path, extname="DET_SAMP"), dtype=np.float64)
    found = f"{_sha256_array(over)}:{_sha256_array(det)}"
    assert found == entry["array_sha256"], f"{path} does not match its manifest"
    return over, det, entry


def _stages(inputs, stage):
    """The prescription with only the parts of one stage."""
    masked, ote, si = _STAGES[stage]
    drop = {}
    if not masked:
        drop.update(focal_mask=None, lyot_amplitude=None)
    if not ote:
        drop.update(ote_opd_nm=None)
    if not si:
        drop.update(si_opd_nm=None, si_support=None)
    return dataclasses.replace(inputs, **drop)


@eqx.filter_jit
def _columns(optic, source, nodes, grid):
    return optic.columns(source, None, nodes, grid)


def _image(bench, inputs, source, entry, raster=False):
    """Energy per OVERSAMP sample of the camera over the nodes of a reference."""
    nodes, weights = entry["wavelengths_nm"], np.asarray(entry["weights"])
    scale = bench["pixelscale"]
    optic = nircam_optics(
        inputs,
        Band(min(nodes), max(nodes)),
        ((scale, 0.0), (0.0, scale)),
        si_tilt_reference_nm=None,
        n_ote_modes=0,
        n_si_modes=0,
    )
    if raster:
        stop = SampledOptic(inputs.lyot_amplitude, optic.entrance.grid, PlaneKind.PUPIL)
        optic = eqx.tree_at(lambda o: o.path.stage("lyot_stop"), optic, stop)
    n = bench["fov"] * bench["oversample"]
    grid = PixelGrid.regular((n, n), scale / bench["oversample"], "arcsec")
    out = _columns(optic, jnp.asarray(source, float), jnp.asarray(nodes), grid)
    assert not np.any(out.status)
    data = np.tensordot(weights / weights.sum(), np.asarray(out.data), axes=1)
    return data * float(grid.cell_area("grid"))


def _metric(po, ref, unocculted_peak):
    return {
        "max_abs_diff_over_U": float(np.abs(po - ref).max() / unocculted_peak),
        "total_rel": float(abs(po.sum() / ref.sum() - 1.0)),
        "peak_rel": float(abs(po.max() / ref.max() - 1.0)),
    }


def _det_bound(bound, u_over, u_det):
    scaled = 16 * bound["max_abs_diff_over_U"] * u_over / u_det
    exponent = math.floor(math.log10(scaled))
    return {
        "max_abs_diff_over_U": math.ceil(scaled / 10**exponent - 1e-9) * 10**exponent,
        "total_rel": bound["total_rel"],
    }


def _ratios(metric, bound):
    return {k: metric[k] / bound[k] for k in bound}


@pytest.mark.parametrize(
    ("name", "stage", "source", "raster", "bound"),
    [*_runs(MONO_CASES, ""), *_runs(BAND_CASES, BAND_SUFFIX)],
)
def test_case(bench, name, stage, source, raster, bound, record_case):
    ref_over, ref_det, entry = _reference(bench, name)
    unocculted = _case_id("a-pupil", (0.0, 0.0))
    if name.endswith(BAND_SUFFIX):
        unocculted += BAND_SUFFIX
    u_over, u_det = (float(a.max()) for a in _reference(bench, unocculted)[:2])
    over_po = _image(bench, _stages(bench["inputs"], stage), source, entry, raster)
    k = bench["oversample"]
    n = bench["fov"]
    det_po = over_po.reshape(n, k, n, k).sum((1, 3))
    over = _metric(over_po, ref_over, u_over)
    det = _metric(det_po, ref_det, u_det)
    ratio_over = _ratios(over, bound)
    ratio_det = _ratios(det, _det_bound(bound, u_over, u_det))
    record_case(
        f"{name}{' with the raster' if raster else ''}",
        "max|d|/U {max_abs_diff_over_U:.1e} (bound {m:.1e}), total {total_rel:.1e} "
        "(bound {t:.1e}), peak {peak_rel:.1e} (bound {p:.1e})".format(
            **over,
            m=bound["max_abs_diff_over_U"],
            t=bound["total_rel"],
            p=bound["peak_rel"],
        ),
    )
    for product, ratios in (("OVERSAMP", ratio_over), ("DET_SAMP", ratio_det)):
        assert all(r <= 1.0 for r in ratios.values()), f"{name} {product}: {ratios}"


class _SquaredMask(eqx.Module):
    mask: eqx.Module

    def transmission(self, x_arcsec, y_arcsec):
        return self.mask.transmission(x_arcsec, y_arcsec) ** 2


def _flipped(inputs):
    return dataclasses.replace(inputs, pupil_amplitude=inputs.pupil_amplitude[::-1, :])


def _squared(inputs):
    return dataclasses.replace(inputs, focal_mask=_SquaredMask(inputs.focal_mask))


AS_BUILT = _sum(CENTERED, STOP_CENTERED)
CONTROLS = [
    ("a-pupil", "pupil flipped top-bottom", _flipped, 0.0, NO_MASK),
    ("a-pupil", "source displaced half a sample", None, 0.5, NO_MASK),
    ("c-mask335r", "pupil flipped top-bottom", _flipped, 0.0, AS_BUILT),
    ("c-mask335r", "source displaced half a sample", None, 0.5, AS_BUILT),
    ("c-mask335r", "mask attenuation applied twice", _squared, 0.0, AS_BUILT),
]


@pytest.mark.parametrize(
    ("stage", "name", "edit", "shift_samples", "bound"),
    CONTROLS,
    ids=[f"{s}: {n}" for s, n, *_ in CONTROLS],
)
def test_negative_control_is_detected(
    bench, stage, name, edit, shift_samples, bound, record_case
):
    """A deliberately wrong input must exceed the bound on the correct reference."""
    case = _case_id(stage, (0.0, 0.0))
    ref_over, _, entry = _reference(bench, case)
    u_over = float(_reference(bench, _case_id("a-pupil", (0.0, 0.0)))[0].max())
    source = (shift_samples * bench["pixelscale"] / bench["oversample"], 0.0)
    inputs = _stages(bench["inputs"], stage)
    inputs = inputs if edit is None else edit(inputs)
    po = _image(bench, inputs, source, entry)
    ratios = _ratios(_metric(po, ref_over, u_over), bound)
    worst = max(ratios, key=ratios.get)
    record_case(
        f"control {stage}: {name}",
        f"detected at {ratios[worst]:.2e} x the bound ({worst})",
    )
    assert ratios[worst] > 1.0, f"{stage}: {name} is not detected: {ratios}"
