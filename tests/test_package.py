"""Package contract: public names, destinations, import hygiene and path binding."""

import ast
import importlib
from pathlib import Path

import pytest

import instrumentarium

SRC = Path(instrumentarium.__file__).parent

# Each former physicaloptix.instruments export and moved name with its destination.
DESTINATIONS = [
    ("instrumentarium", "NIRCamInputs"),
    ("instrumentarium", "RomanCompact"),
    ("instrumentarium", "RomanFull"),
    ("instrumentarium", "compile_train"),
    ("physicaloptix.elements", "BandLimitedRoundMask"),
    ("physicaloptix.elements", "CoordinateInversion"),
    ("physicaloptix.sources", "integrate_detector_pixels"),
    ("physicaloptix.core.grid", "grid_axis"),
    ("physicaloptix.proper", "proper_trim"),
    ("physicaloptix.proper", "ellipse_mask"),
    ("physicaloptix.proper", "noll_z6"),
    ("physicaloptix.proper", "resample_map"),
    ("physicaloptix.proper", "PilotBeam"),
    ("physicaloptix.proper", "plan_lens"),
    ("physicaloptix.proper", "plan_propagate"),
    ("physicaloptix.proper", "run_ops"),
    ("physicaloptix.proper.ops", "shift_center"),
    ("physicaloptix.proper.beam", "Op"),
    ("instrumentarium.roman", "dm_surface"),
    ("instrumentarium.roman_full", "RomanFull"),
]


@pytest.mark.parametrize(("module", "name"), DESTINATIONS)
def test_every_destination_imports(module, name):
    assert hasattr(importlib.import_module(module), name)


def test_public_names_are_the_instrument_exports():
    """The optical models are package exports."""
    assert instrumentarium.__all__ == [
        "NIRCAM_READ_PATTERNS",
        "NIS_AMI1",
        "NIS_CEN",
        "NRCALONG_F444W_MASK335R_HEADER",
        "SUB320A335R",
        "AlignmentTerm",
        "LagModelRecord",
        "NIRCamHeader",
        "NIRCamInputs",
        "NIRCamSubarray",
        "NIRISSAperture",
        "NIRISSInputs",
        "ReadNoiseCalibration",
        "ReadOffsetRms",
        "RomanCompact",
        "RomanFull",
        "SiModePrior",
        "WssComponents",
        "WssWavefront",
        "WssWavefrontPrior",
        "build_si_mode_prior",
        "compile_train",
        "estimate_read_offsets",
        "lyot_outline",
        "map_agreement",
        "mirror_outline",
        "nircam_detector",
        "nircam_dither_offset",
        "nircam_electron_rate_scale",
        "nircam_filter_pose",
        "nircam_pixel_basis",
        "nircam_response",
        "nircam_timing",
        "nircam_zero_point",
        "niriss_detector",
        "niriss_response",
        "open_nircam_file",
        "ramp_readout",
        "read_nircam_frame",
        "read_niriss_inputs",
        "read_wss_wavefront",
        "si_sigmas_nm",
        "wss_components",
    ]
    assert all(hasattr(instrumentarium, name) for name in instrumentarium.__all__)


def _private_physicaloptix_imports(tree):
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.ImportFrom)
            and (node.module or "").split(".")[0] == "physicaloptix"
        ):
            parts = node.module.split(".")
            yield from (
                f"{node.module}.{alias.name}"
                for alias in node.names
                if alias.name.startswith("_") or any(p.startswith("_") for p in parts)
            )
        elif isinstance(node, ast.Import):
            yield from (
                alias.name
                for alias in node.names
                if alias.name.split(".")[0] == "physicaloptix"
                and any(p.startswith("_") for p in alias.name.split("."))
            )


def test_no_private_physicaloptix_name_is_imported():
    """A second library may not reach into physicaloptix privates."""
    found = [
        f"{path.name}: {name}"
        for path in sorted(SRC.rglob("*.py"))
        for name in _private_physicaloptix_imports(ast.parse(path.read_text()))
    ]
    assert found == []


def test_the_private_import_scan_sees_a_violation():
    """The scan flags a private module, a private name and a private import."""
    tree = ast.parse(
        "from physicaloptix.core.grid import _grid_axis\n"
        "from physicaloptix._sky import entrance_energy\n"
        "import physicaloptix._sky\n"
    )
    assert len(list(_private_physicaloptix_imports(tree))) == 3
