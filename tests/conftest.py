"""Shared fixtures for instrumentarium tests."""

import importlib.util
import os
from pathlib import Path

import jax.numpy as jnp
import pytest
from hwoutils import set_platform
from hypothesis import settings
from optixstuff.grids import Image, Measure, PixelGrid

from instrumentarium import NIRCamConfig, NIRCamInputs, build_nircam

# Released hwoutils versions may not include the optional budget plugin yet.
pytest_plugins = []
if importlib.util.find_spec("hwoutils.testbudget") is not None:
    pytest_plugins.append("hwoutils.testbudget.plugin")
if importlib.util.find_spec("hwoutils.internal_refs") is not None:
    pytest_plugins.append("hwoutils.internal_refs")
if importlib.util.find_spec("hwoutils.precision_guard") is not None:
    pytest_plugins.append("hwoutils.precision_guard")
if importlib.util.find_spec("hwoutils.leaves_contract") is not None:
    pytest_plugins.append("hwoutils.leaves_contract")

settings.register_profile("quick", max_examples=25, deadline=None)
settings.register_profile("nightly", max_examples=200, deadline=None)
settings.load_profile(os.environ.get("HYPOTHESIS_PROFILE", "quick"))

# Pin tests to CPU for determinism. Builder runs can opt into GPU separately.
set_platform("cpu")


@pytest.fixture
def record_property(record_property):
    """The built-in fixture with NumPy values as Python ones.

    xdist cannot send a NumPy scalar or array in a test report, so a worker that
    recorded one dies; the values are converted before they are recorded.
    """

    def record(name, value):
        record_property(name, value.tolist() if hasattr(value, "tolist") else value)

    return record


def as_image(data):
    """Per-pixel energy fixture on a declared unit arcsecond grid."""
    data = jnp.asarray(data)
    return Image(
        data,
        PixelGrid.regular(data.shape[-2:], 1.0, "arcsec"),
        (),
        Measure.integral(),
        "stellar_flux_fraction",
    )


def nircam_inputs(pupil, *, diameter_m=6.5, opd_nm=None, **extra):
    """``NIRCamInputs`` on ``pupil`` with an optional OTE OPD in nanometers."""
    return NIRCamInputs(
        pupil_amplitude=jnp.asarray(pupil),
        pupil_diameter_m=diameter_m,
        ote_opd_nm=None if opd_nm is None else jnp.asarray(opd_nm),
        **extra,
    )


def nircam_config(wavelength_nm, pixel_scale_arcsec, det_npix, oversample, **extra):
    """``NIRCamConfig`` from the four sampling numbers plus any other field.

    Every stage toggle is off unless the caller sets it, so a test names the
    stages it exercises whatever arrays its inputs carry.
    """
    for stage in ("ote_opd", "focal_mask", "lyot_stop", "si_wfe"):
        extra.setdefault(stage, False)
    return NIRCamConfig(
        wavelength_nm=wavelength_nm,
        pixel_scale_arcsec=pixel_scale_arcsec,
        detector_npix=det_npix,
        oversample=oversample,
        **extra,
    )


def propagate(config, inputs, taps=()):
    """Build the NIRCam path for ``config`` and ``inputs`` and run it."""
    path, field = build_nircam(config, inputs)
    return path.propagate(field, taps=taps)


# Reference-data gate and executed-case accounting for the benchmark tier.
#
# INSTRUMENTARIUM_REQUIRE_REFERENCES=1 turns every missing reference into a
# failure (not a skip) and makes a run that collected benchmark cases but
# executed none a failure too. Without it, a missing reference skips with a
# reason naming the environment variable to set. When benchmark cases are
# collected, the terminal summary reports how many executed and lists them,
# so a green run that compared nothing is visible. The gate covers only
# tests collected under tests/benchmark/. It lives here, not in a benchmark
# conftest, so that one module named conftest serves the helpers the test
# files import.

REQUIRE_ENV = "INSTRUMENTARIUM_REQUIRE_REFERENCES"
BUNDLE_ENV = "INSTRUMENTARIUM_NIRCAM_BUNDLE"
REFERENCE_ENV = "INSTRUMENTARIUM_NIRCAM_REFERENCE"
EXECUTED = []
BENCHMARK_COLLECTED = []


def references_required():
    return os.environ.get(REQUIRE_ENV, "") == "1"


def require_path(env_name, *, marker):
    """Directory from ``env_name`` containing ``marker``, or skip / fail."""
    raw = os.environ.get(env_name)
    problem = None
    if not raw:
        problem = f"{env_name} is not set"
    elif not (Path(raw).expanduser() / marker).is_file():
        problem = f"{env_name}={raw} has no {marker}"
    if problem is None:
        return Path(raw).expanduser()
    message = f"benchmark reference data absent: {problem}"
    if references_required():
        pytest.fail(f"{message} ({REQUIRE_ENV}=1 requires it)", pytrace=False)
    pytest.skip(f"{message}; set {env_name} (and {REQUIRE_ENV}=1 to require it)")


@pytest.fixture(scope="session")
def nircam_bundle_dir():
    """The exported NIRCam prescription bundle (``manifest.json`` inside)."""
    return require_path(BUNDLE_ENV, marker="manifest.json")


@pytest.fixture(scope="session")
def nircam_reference_dir():
    """The STPSF references: ``<case>.fits`` and ``band/manifest.json``."""
    return require_path(REFERENCE_ENV, marker="band/manifest.json")


@pytest.fixture
def record_case():
    """Record one executed comparison: ``record_case(case_id, summary)``."""

    def record(case_id, summary):
        EXECUTED.append((case_id, summary))

    return record


def pytest_collection_modifyitems(items):
    BENCHMARK_COLLECTED[:] = [
        item for item in items if "benchmark" in Path(str(item.path)).parent.parts
    ]


def pytest_terminal_summary(terminalreporter):
    if not BENCHMARK_COLLECTED:
        return
    gate = "on" if references_required() else "off"
    terminalreporter.write_sep(
        "-", f"benchmark cases executed: {len(EXECUTED)} ({REQUIRE_ENV} {gate})"
    )
    for case_id, summary in EXECUTED:
        terminalreporter.write_line(f"  {case_id}: {summary}")


def pytest_sessionfinish(session, exitstatus):
    if (
        BENCHMARK_COLLECTED
        and references_required()
        and not EXECUTED
        and exitstatus in (0, 5)
    ):
        session.exitstatus = pytest.ExitCode.TESTS_FAILED
        print(f"\n{REQUIRE_ENV}=1 but no benchmark case executed: failing the run")
