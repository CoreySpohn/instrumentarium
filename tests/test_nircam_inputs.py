"""``NIRCamInputs``: what it takes, what it refuses and what it reads from a bundle.

The bundles are synthetic. The pupil, the stop and the surfaces are asymmetric in x
and y, so a flip, a transpose or a change of sign in the reader changes an array.
"""

import dataclasses
import hashlib
import json
import os
import re
import subprocess
import sys
from collections import UserDict
from decimal import Decimal

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
import scipy.special
from astropy.io import fits
from hwoutils.files import difference, load, save
from hwoutils.numerics import eps
from hwoutils.testing import ulps
from nircam_prescription import SCALE, _inputs
from optixstuff.grids import PixelGrid
from optixstuff.spectral import Band

from instrumentarium import NIRCamInputs
from instrumentarium.nircam import _Provenance, mask_region
from instrumentarium.nircam_optics import nircam_optics

NM_TO_M = 1e-9
DIAMETER_M = 6.5
WAVELENGTH_NM = 3350.0
NPUP = 64
J1_ZERO2 = 7.015586669815619  # the second zero of J1
CORE_SIGMA = J1_ZERO2 / 0.6  # a core of 0.6 arcsec in radius


def _pupil_coords(npup):
    """Sample centers in pupil diameters, axis at (npup - 1) / 2."""
    return (np.arange(npup) - (npup - 1) / 2) / npup


def _asymmetric_pupil(npup):
    x = _pupil_coords(npup)
    xx, yy = np.meshgrid(x, x)  # rows are y, ascending
    amp = ((xx**2 + yy**2) <= 0.25).astype(float)
    amp[(np.abs(xx) < 0.04) & (yy > 0)] = 0.0  # strut on +y only
    amp[(xx > 0.1) & (yy < -0.1) & (amp > 0)] = 0.5  # gray patch in +x, -y
    return amp


def _asymmetric_opd_nm(npup):
    x = _pupil_coords(npup)
    xx, yy = np.meshgrid(x, x)
    return 300.0 * yy + 500.0 * xx * yy + 800.0 * xx**3


def _reference_mask(x, y, *, center=(0.0, 0.0), regions=()):
    """Independent round band-limited amplitude profile (arcsec in)."""
    xr = np.asarray(x, float) - center[0]
    yr = np.asarray(y, float) - center[1]
    xr, yr = np.broadcast_arrays(xr, yr)
    r = np.hypot(xr, yr)
    s = np.clip(CORE_SIGMA * r, np.finfo(float).tiny, J1_ZERO2)
    t = np.where(r == 0, 0.0, 1.0 - (2.0 * scipy.special.j1(s) / s) ** 2)
    for x_lo, x_hi, y_lo, y_hi, amplitude in regions:
        sel = np.ones(t.shape, bool)
        for value, lo, hi in ((xr, x_lo, x_hi), (yr, y_lo, y_hi)):
            if lo is not None:
                sel &= value > lo
            if hi is not None:
                sel &= value < hi
        t = np.where(sel, amplitude, t)
    return t


def _exit_lyot(npup):
    """Asymmetric Lyot stop in the exit-pupil frame (notch on +x only)."""
    x = _pupil_coords(npup)
    xx, yy = np.meshgrid(x, x)
    lyot = ((xx**2 + yy**2) <= 0.42**2).astype(float)
    lyot[(xx > 0.3) & (np.abs(yy) < 0.05)] = 0.0
    return lyot


def _exit_support(npup):
    """SI support with a stripe removed at -y (exit frame)."""
    x = _pupil_coords(npup)
    _, yy = np.meshgrid(x, x)
    support = np.ones((npup, npup))
    support[(yy < -0.25) & (yy > -0.35)] = 0.0
    return support


def _exit_si_opd_nm(npup):
    x = _pupil_coords(npup)
    xx, yy = np.meshgrid(x, x)
    return 400.0 * xx**2 - 250.0 * xx * yy + 600.0 * yy**3


class _ArrayEqual:
    """Hashable, but compares with an array result, as a NumPy wrapper might."""

    def __hash__(self):
        return 1

    def __eq__(self, other):
        return np.zeros(2)


class TestArguments:
    def test_inputs_reject_mismatched_opd(self):
        with pytest.raises(ValueError, match="shape"):
            NIRCamInputs(
                pupil_amplitude=jnp.ones((8, 8)),
                pupil_diameter_m=DIAMETER_M,
                ote_opd_nm=jnp.zeros((8, 9)),
            )

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"lyot_amplitude": jnp.ones((NPUP, NPUP + 1))},
            {"si_opd_nm": jnp.zeros((NPUP - 1, NPUP)), "si_wavelength_nm": 1.0},
            {"si_opd_nm": jnp.zeros((NPUP, NPUP))},
        ],
    )
    def test_inputs_reject_bad_post_mask_arrays(self, kwargs):
        with pytest.raises(ValueError):
            NIRCamInputs(jnp.ones((NPUP, NPUP)), DIAMETER_M, **kwargs)


class TestProvenance:
    def test_provenance_traces_once_over_equal_content(self):
        """Fails if equal provenance records hash or compare unequal.

        Truth source: a trace counter under ``eqx.filter_jit``. Three records of
        whose records differ only in key order and list versus tuple trace
        once; a record with other content traces again. The record reads by
        key and spreads with ``**``. Counts are exact.
        """
        traces = []

        @eqx.filter_jit
        def total(inputs):
            traces.append(None)
            return inputs.pupil_amplitude.sum()

        def band(provenance):
            return NIRCamInputs(
                pupil_amplitude=jnp.ones((4, 4)),
                pupil_diameter_m=DIAMETER_M,
                provenance=provenance,
            )

        total(band({"k": [1, 2], "s": "x", "files": {"f": {"sha256": "a"}}}))
        total(band({"files": {"f": {"sha256": "a"}}, "s": "x", "k": (1, 2)}))
        total(band({"s": "x", "k": [1, 2], "files": {"f": {"sha256": "a"}}}))
        assert len(traces) == 1
        total(band({"k": [1, 3], "s": "x", "files": {"f": {"sha256": "a"}}}))
        assert len(traces) == 2
        record = band({"s": "x", "files": {"f": {"sha256": "a"}}}).provenance
        assert record["files"]["f"]["sha256"] == "a"
        assert {**record, "t": 1} == {"s": "x", "files": record["files"], "t": 1}

    def test_provenance_equality_hash_and_plain_form(self):
        """Fails if equal records hash or compare unequal, or the plain form
        is not JSON-ready.

        Truth source: the hashing contract of a static field (equal content,
        equal hash and ``==``, from separately built records, so an identity
        hash fails) and the input mapping itself for ``to_dict``. A record is
        never equal to a plain mapping, a ``dict`` or a ``UserDict``, in
        either operand order, so ``{"v": True}`` cannot equal both the ``1``
        record and the ``True`` record (a record that is a ``Mapping``, or
        whose ``__eq__`` defers, fails the ``UserDict`` cases). Scalars of
        different types stay distinct so one record never stands in for
        another under ``jax.jit``. The record still reads by key. Exact
        comparisons, no tolerance.
        """
        content = {"k": [1, 2.5], "s": "x", "n": None, "f": {"b": True, "a": "y"}}
        first = _Provenance(content)
        second = _Provenance(dict(reversed(content.items())))
        assert first is not second
        assert first == second and hash(first) == hash(second)
        assert first != _Provenance({**content, "k": [1, 2.0]})
        for a, b in ((1, 1.0), (1, True), (0.0, -0.0)):
            assert _Provenance({"v": a}) != _Provenance({"v": b})
            # A record equals only a record; a plain mapping compares through
            # to_dict, so no mapping is equal to two records that differ.
            for other in ({"v": b}, UserDict({"v": b})):
                assert _Provenance({"v": a}) != other
                assert other != _Provenance({"v": a})
                assert not other == _Provenance({"v": a})
            assert _Provenance({"v": a}).to_dict() == {"v": a}
        assert first["f"]["a"] == "y" and first.get("absent") is None
        assert "s" in first and list(first.keys()) == sorted(content)
        assert dict(first.items())["s"] == "x" and len(first) == len(content)
        plain = first.to_dict()
        assert plain == content
        assert type(plain["f"]) is dict and type(plain["k"]) is list
        assert json.loads(json.dumps(plain)) == content

    @pytest.mark.parametrize(
        ("provenance", "error", "where"),
        [
            ({"files": {"f": np.arange(3)}}, TypeError, "['files']['f']"),
            ({"check": np.float64(1.0)}, TypeError, "['check']"),
            ({"check": Decimal("NaN")}, TypeError, "['check']"),
            ({"t": [np.datetime64("NaT", "ns")]}, TypeError, "['t'][0]"),
            ({"tags": frozenset({1, 2})}, TypeError, "['tags']"),
            ({"raw": [_ArrayEqual()]}, TypeError, "['raw'][0]"),
            ({"check": {"max": float("nan")}}, ValueError, "['check']['max']"),
            ({"check": {"max": float("inf")}}, ValueError, "['check']['max']"),
            ({"files": {1: "a", "b": "c"}}, TypeError, "['files']"),
        ],
        ids=[
            "ndarray",
            "numpy-scalar",
            "decimal",
            "nat",
            "frozenset",
            "custom-eq",
            "nan",
            "inf",
            "non-str-key",
        ],
    )
    def test_provenance_refuses_values_outside_the_allowlist(
        self, provenance, error, where
    ):
        """Fails if a value outside the allowlist is accepted at construction,
        or the refusal does not name the key path.

        Truth source: the hashing contract of a static field. Only exact
        ``str``, ``bool``, ``int``, finite ``float`` and ``None`` hash and
        compare stably; a NumPy scalar, a ``Decimal``, NaT or a frozenset can
        hold NaN, and a custom ``__eq__`` may not return a bool, so each
        retraces or breaks ``jax.jit``. Keys are strings. The record names
        the key path, and the public constructor reports the same message
        (a non-string key next to a string one must not reach JAX's walk of
        the arguments first, which loses the path). Cases are microsecond
        constructions with no compile. No tolerance.
        """
        where = re.escape("provenance" + where)
        with pytest.raises(error, match=where):
            _Provenance(provenance)
        with pytest.raises(error, match=where):
            NIRCamInputs(
                pupil_amplitude=np.ones((4, 4)),
                pupil_diameter_m=6.5,
                provenance=provenance,
            )


def _sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_array(directory, name, data, *, content, bunit, pixscale, cards=()):
    npix = data.shape[0]
    hdu = fits.PrimaryHDU(np.asarray(data, dtype=float))
    header = hdu.header
    for card, value in cards:
        header[card] = value
    header["CONTENT"] = content
    header["BUNIT"] = bunit
    header["PLANE"] = "entrance_pupil"
    header["PIXSCALE"] = pixscale
    header["PIXUNIT"] = "m/pix"
    header["NPIX"] = npix
    header["CENTERX"] = (npix - 1) / 2
    header["CENTERY"] = (npix - 1) / 2
    header["PHASECNV"] = "exp(+i*2*pi*OPD/lambda)"
    path = directory / name
    hdu.writeto(path)
    return {"file": name, "sha256": _sha256(path)}


def _write_bundle(directory, amp, opd_m, *, opd_bunit="m", pupil_cards=()):
    pixscale = DIAMETER_M / amp.shape[0]
    files = {
        "pupil_amplitude": _write_array(
            directory,
            "pupil_amplitude.fits",
            amp,
            content="amplitude_transmission",
            bunit="",
            pixscale=pixscale,
            cards=pupil_cards,
        ),
        "ote_opd": _write_array(
            directory,
            "ote_opd.fits",
            opd_m,
            content="opd",
            bunit=opd_bunit,
            pixscale=pixscale,
        ),
    }
    manifest = {"bundle_name": "synthetic", "bundle_files": files}
    (directory / "manifest.json").write_text(json.dumps(manifest))
    return directory


_IMAGE_OF_A_FILE = """
import sys
from hwoutils.files import load, save
from instrumentarium.nircam_optics import nircam_optics
inputs, band, basis, grid = load(sys.argv[1])
optic = nircam_optics(inputs, band, basis, si_tilt_reference_nm=None, mask_oversample=2)
save(sys.argv[2], (inputs, optic.columns([0.1, -0.05], None, [3300.0], grid)))
"""


class TestFromBundle:
    @pytest.mark.medium(reason="starts a second interpreter")
    def test_a_file_holds_the_inputs(self, tmp_path):
        """Fails if the inputs cannot be written, or another process differs.

        The other process has to read equal inputs, with the record of the bundle they
        came from, and make the same image from them.
        """
        opd_m = _asymmetric_opd_nm(NPUP) * NM_TO_M
        bundle = _write_bundle(tmp_path, _asymmetric_pupil(NPUP), opd_m)
        read = NIRCamInputs.from_bundle(bundle, header={"V3I_YANG": -0.12})
        inputs = dataclasses.replace(
            _inputs(),
            provenance=read.provenance,
            v3_idl_y_angle_deg=read.v3_idl_y_angle_deg,
        )
        assert inputs.v3_idl_y_angle_deg == -0.12
        band, basis = Band(3000.0, 3600.0), ((SCALE, 0.0), (0.0, SCALE))
        grid = PixelGrid.regular((12, 14), SCALE / 2, "arcsec")
        save(tmp_path / "inputs.fit", (inputs, band, basis, grid))
        x64 = str(int(jax.config.jax_enable_x64))
        subprocess.run(
            [sys.executable, "-c", _IMAGE_OF_A_FILE, "inputs.fit", "image.fit"],
            cwd=tmp_path,
            env=os.environ | {"JAX_ENABLE_X64": x64},
            check=True,
            timeout=300,
        )
        other, image = load(tmp_path / "image.fit")
        assert difference(inputs, other) is None
        optic = nircam_optics(
            inputs, band, basis, si_tilt_reference_nm=None, mask_oversample=2
        )
        here = optic.columns([0.1, -0.05], None, [3300.0], grid)
        assert difference(image, here) is None

    def test_reads_arrays_diameter_and_provenance(self, tmp_path):
        """Fails if a valid optional FITS card stops the bundle from loading.

        A complex card (``COMPNUM = 3+4j``) is recorded as its real and
        imaginary parts and survives ``to_dict`` and JSON exactly.
        """
        amp = _asymmetric_pupil(NPUP)
        opd_m = _asymmetric_opd_nm(NPUP) * NM_TO_M
        bundle = _write_bundle(tmp_path, amp, opd_m, pupil_cards=[("COMPNUM", 3 + 4j)])
        inputs = NIRCamInputs.from_bundle(bundle)
        with pytest.raises(ValueError, match="V3I_YANG"):
            nircam_optics(
                inputs, Band(3000.0, 3600.0), np.eye(2), si_tilt_reference_nm=None
            )
        with pytest.raises(ValueError, match="V3I_YANG"):
            NIRCamInputs.from_bundle(bundle, header={})
        with pytest.raises(ValueError, match="finite"):
            NIRCamInputs.from_bundle(bundle, header={"V3I_YANG": np.nan})
        with pytest.raises(ValueError, match="not both"):
            NIRCamInputs.from_bundle(
                bundle, header={"V3I_YANG": 0.1}, v3_idl_y_angle_deg=0.0
            )
        header = inputs.provenance["files"]["pupil_amplitude"]["header"]
        assert header.to_dict()["COMPNUM"] == {"real": 3.0, "imag": 4.0}
        plain = inputs.provenance.to_dict()
        assert json.loads(json.dumps(plain)) == plain
        np.testing.assert_array_equal(np.asarray(inputs.pupil_amplitude), amp)
        assert inputs.pupil_diameter_m == pytest.approx(DIAMETER_M, rel=1e-15)
        assert inputs.provenance["bundle_name"] == "synthetic"
        assert inputs.provenance["files"]["ote_opd"]["sha256"] == _sha256(
            tmp_path / "ote_opd.fits"
        )
        # Provenance is static metadata: every leaf is an array, the record
        # hashes, and a jit over the module needs no hashing of the arrays.
        leaves = jax.tree_util.tree_leaves(inputs)
        assert all(isinstance(leaf, jax.Array) for leaf in leaves)
        assert isinstance(hash(inputs.provenance), int)
        assert float(eqx.filter_jit(lambda m: m.pupil_amplitude.sum())(inputs)) > 0

    def test_an_stpsf_path_changes_sign_and_unit(self, tmp_path):
        """STPSF's paths are in meters and of the other sign than the builder's.

        Two relative rounding steps cover the meter-to-nanometer conversion and
        storage of the OPD.

        Args:
            tmp_path: Temporary directory for the generated files.
        """
        amp = _asymmetric_pupil(NPUP)
        opd_m = _asymmetric_opd_nm(NPUP) * NM_TO_M
        inputs = NIRCamInputs.from_bundle(_write_bundle(tmp_path, amp, opd_m))
        np.testing.assert_allclose(
            np.asarray(inputs.ote_opd_nm),
            -opd_m / NM_TO_M,
            rtol=2 * eps(inputs.ote_opd_nm.dtype),
            atol=0,
        )

    def test_missing_file_fails_explicitly(self, tmp_path):
        amp = _asymmetric_pupil(NPUP)
        _write_bundle(tmp_path, amp, np.zeros_like(amp))
        (tmp_path / "ote_opd.fits").unlink()
        with pytest.raises(FileNotFoundError, match=r"ote_opd\.fits"):
            NIRCamInputs.from_bundle(tmp_path)

    def test_wrong_opd_unit_fails(self, tmp_path):
        amp = _asymmetric_pupil(NPUP)
        _write_bundle(tmp_path, amp, np.zeros_like(amp), opd_bunit="micron")
        with pytest.raises(ValueError, match="BUNIT"):
            NIRCamInputs.from_bundle(tmp_path)

    @pytest.mark.parametrize("stated", ["0" * 64, None])
    def test_checksum_mismatch_fails(self, tmp_path, stated):
        """Fails if a file is read whose checksum is wrong or was never stated."""
        amp = _asymmetric_pupil(NPUP)
        _write_bundle(tmp_path, amp, np.zeros_like(amp))
        manifest = json.loads((tmp_path / "manifest.json").read_text())
        manifest["bundle_files"]["pupil_amplitude"]["sha256"] = stated
        (tmp_path / "manifest.json").write_text(json.dumps(manifest))
        with pytest.raises(ValueError, match="sha256"):
            NIRCamInputs.from_bundle(tmp_path)

    def test_refusal_messages_are_exact(self, tmp_path):
        amp = _asymmetric_pupil(NPUP)
        with pytest.raises(FileNotFoundError) as info:
            NIRCamInputs.from_bundle(tmp_path)
        assert str(info.value) == f"no manifest.json in bundle directory {tmp_path}"
        _write_bundle(tmp_path, amp, np.zeros_like(amp))
        digest = _sha256(tmp_path / "ote_opd.fits")
        manifest_path = tmp_path / "manifest.json"
        manifest = json.loads(manifest_path.read_text())
        manifest["bundle_files"]["ote_opd"]["sha256"] = "0" * 64
        manifest_path.write_text(json.dumps(manifest))
        with pytest.raises(ValueError) as info:
            NIRCamInputs.from_bundle(tmp_path)
        assert str(info.value) == (
            f"ote_opd.fits: sha256 {digest} does not match the manifest value "
            + "0" * 64
        )
        (tmp_path / "ote_opd.fits").unlink()
        with pytest.raises(FileNotFoundError) as info:
            NIRCamInputs.from_bundle(tmp_path)
        assert str(info.value) == (
            f"bundle file ote_opd.fits listed in {manifest_path} is missing"
        )
        del manifest["bundle_files"]["pupil_amplitude"]
        manifest_path.write_text(json.dumps(manifest))
        with pytest.raises(ValueError) as info:
            NIRCamInputs.from_bundle(tmp_path)
        assert str(info.value) == f"{manifest_path} lists no pupil_amplitude file"


def _write_header_array(path, data, cards, extensions=()):
    hdu = fits.PrimaryHDU(np.asarray(data, dtype=float))
    for key, value in cards.items():
        hdu.header[key] = value
    hdus = [hdu]
    for name, ext_data, ext_cards in extensions:
        ext = fits.ImageHDU(np.asarray(ext_data, dtype=float), name=name)
        for key, value in ext_cards.items():
            ext.header[key] = value
        hdus.append(ext)
    fits.HDUList(hdus).writeto(path)
    return _sha256(path)


def _pupil_cards(npix, *, content, bunit, plane):
    return {
        "CONTENT": content,
        "BUNIT": bunit,
        "PLANE": plane,
        "PIXSCALE": DIAMETER_M / npix,
        "PIXUNIT": "m/pix",
        "NPIX": npix,
        "CENTERX": (npix - 1) / 2,
        "CENTERY": (npix - 1) / 2,
        "PHASECNV": "exp(+i*2*pi*OPD/lambda)",
    }


MASK_NPIX = 64
MASK_PIXSCALE = 0.05
# Region edges of the bundle mask sit between samples (the file samples are multiples
# of MASK_PIXSCALE), where the working-precision profile and the reference agree on
# which side a sample lies.
BUNDLE_BOX = ((0.12, 0.52, 0.22, None, 0.3),)
MASK_CENTER = (0.10, -0.15)  # where the mask was shifted to, arcsec along x and y


def _sampled_mask():
    theta = (np.arange(MASK_NPIX) - MASK_NPIX / 2) * MASK_PIXSCALE
    return _reference_mask(
        theta[np.newaxis, :],
        theta[:, np.newaxis],
        center=MASK_CENTER,
        regions=BUNDLE_BOX,
    )


def _write_masked_bundle(directory, *, sampled_mask=None, stop_scale=1.0):
    amp = _asymmetric_pupil(NPUP)
    _write_bundle(directory, amp, _asymmetric_opd_nm(NPUP) * NM_TO_M)
    manifest = json.loads((directory / "manifest.json").read_text())
    files = manifest["bundle_files"]
    stop_cards = _pupil_cards(
        NPUP, content="amplitude_transmission", bunit="", plane="lyot_pupil"
    )
    stop_cards["PIXSCALE"] *= stop_scale
    files["lyot_stop"] = {
        "file": "lyot_stop.fits",
        "sha256": _write_header_array(
            directory / "lyot_stop.fits", _exit_lyot(NPUP), stop_cards
        ),
    }
    si_cards = _pupil_cards(
        NPUP, content="opd", bunit="m", plane="exit_pupil_post_lyot"
    )
    si_cards["WAVELEN"] = WAVELENGTH_NM * NM_TO_M
    files["si_wfe_opd"] = {
        "file": "si_wfe_opd.fits",
        "sha256": _write_header_array(
            directory / "si_wfe_opd.fits",
            _exit_si_opd_nm(NPUP) * NM_TO_M,
            si_cards,
            extensions=(
                ("SUPPORT", _exit_support(NPUP), {"CONTENT": "amplitude_transmission"}),
            ),
        ),
    }
    mask_cards = {
        "CONTENT": "amplitude_transmission",
        "BUNIT": "",
        "PLANE": "image_plane",
        "PIXSCALE": MASK_PIXSCALE,
        "PIXUNIT": "arcsec/pix",
        "NPIX": MASK_NPIX,
        "CENTERX": MASK_NPIX / 2,
        "CENTERY": MASK_NPIX / 2,
        "SIGMA": CORE_SIGMA,
        "J1ZERO2": J1_ZERO2,
    }
    files["focal_mask"] = {
        "file": "focal_mask.fits",
        "sha256": _write_header_array(
            directory / "focal_mask.fits",
            _sampled_mask() if sampled_mask is None else sampled_mask,
            mask_cards,
        ),
        "analytic": {
            "kind": "nircamcircular",
            "sigma_per_arcsec": CORE_SIGMA,
            "j1_zero2": J1_ZERO2,
            "regions_in_application_order": [
                {
                    "name": "box",
                    "x_range": [0.12, 0.52],
                    "y_range": [0.22, None],
                    "amplitude": 0.3,
                }
            ],
            "shift_x": MASK_CENTER[0],
            "shift_y": MASK_CENTER[1],
            "rotation": None,
        },
    }
    (directory / "manifest.json").write_text(json.dumps(manifest))
    return directory


class TestFromBundleMasked:
    def test_reads_mask_lyot_and_si(self, tmp_path, monkeypatch):
        """Fails if a partial tile resets the optical axis or loses the maximum.

        Two relative rounding steps cover the meter-to-nanometer conversion and
        storage of the OPD.

        Args:
            tmp_path: Temporary directory for the generated files.
            monkeypatch: Force partial tiles on the small mask.
        """
        folder = _write_masked_bundle(tmp_path)
        whole = NIRCamInputs.from_bundle(folder)
        monkeypatch.setattr("instrumentarium.nircam._MASK_TILE", 23)
        inputs = NIRCamInputs.from_bundle(folder)
        assert inputs.provenance == whole.provenance
        np.testing.assert_array_equal(
            np.asarray(inputs.lyot_amplitude), _exit_lyot(NPUP)
        )
        np.testing.assert_allclose(
            np.asarray(inputs.si_opd_nm),
            -_exit_si_opd_nm(NPUP),
            rtol=2 * eps(inputs.si_opd_nm.dtype),
            atol=0,
        )
        np.testing.assert_array_equal(
            np.asarray(inputs.si_support), _exit_support(NPUP)
        )
        assert inputs.si_wavelength_nm == pytest.approx(WAVELENGTH_NM, rel=1e-15)
        mask = inputs.focal_mask
        assert mask.sigma_per_arcsec == CORE_SIGMA
        assert mask.clip == J1_ZERO2
        want = [mask_region(*region) for region in BUNDLE_BOX]
        assert [r.outline.digest for r in mask.regions] == [
            r.outline.digest for r in want
        ]
        assert [float(r.amplitude) for r in mask.regions] == [
            float(r.amplitude) for r in want
        ]
        assert mask.center_arcsec == MASK_CENTER
        check = inputs.provenance["focal_mask_check"]
        assert check["max_abs_diff_analytic_vs_sampled"] <= float(ulps(64, 1.0))

    def test_parts_that_disagree_fail(self, tmp_path, monkeypatch):
        """Fails if a mask beside its record, or a stop on another scale, is taken."""
        monkeypatch.setattr("instrumentarium.nircam._MASK_TILE", 23)
        sampled = _sampled_mask()
        sampled[-2, -3] += 1e-5  # above the float32 profile tolerance, 8e-6
        for changes, why in (
            ({"sampled_mask": sampled}, "analytic"),
            ({"stop_scale": 1.01}, "lyot_stop grid does not match the pupil grid"),
        ):
            folder = tmp_path / why.split()[0]
            folder.mkdir()
            with pytest.raises(ValueError, match=why):
                NIRCamInputs.from_bundle(_write_masked_bundle(folder, **changes))
