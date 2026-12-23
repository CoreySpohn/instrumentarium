"""Package contract: public names, destinations, import hygiene and path binding."""

import ast
import importlib
from pathlib import Path

import jax.numpy as jnp
import numpy as np
import pytest
from optixstuff import (
    IdealDetector,
    Instrument,
    Observatory,
    SimplePupil,
    Telescope,
)
from optixstuff.grids import PixelGrid
from physicaloptix import PathCoronagraph
from physicaloptix.core import Field, PlaneKind
from physicaloptix.elements import SampledOptic
from physicaloptix.path import OpticalPath, Stage

import instrumentarium

SRC = Path(instrumentarium.__file__).parent

# Each former physicaloptix.instruments export and moved name with its destination.
DESTINATIONS = [
    ("instrumentarium", "NIRCamBand"),
    ("instrumentarium", "MaskSampling"),
    ("instrumentarium", "NIRCamInputs"),
    ("instrumentarium", "RomanCompact"),
    ("instrumentarium", "RomanFull"),
    ("instrumentarium", "build_nircam"),
    ("instrumentarium", "compile_train"),
    ("instrumentarium", "mask_plane_field"),
    ("physicaloptix.elements", "BandLimitedRoundMask"),
    ("physicaloptix.elements", "CoordinateInversion"),
    ("physicaloptix.elements", "array_leaf"),
    ("physicaloptix.elements", "optional_leaf"),
    ("physicaloptix.elements", "optional_float_leaf"),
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
    ("instrumentarium.nircam", "build_nircam"),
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
        "NRCALONG_F444W_MASK335R_HEADER",
        "SUB320A335R",
        "AlignmentTerm",
        "LagModelRecord",
        "MaskSampling",
        "NIRCamBand",
        "NIRCamHeader",
        "NIRCamInputs",
        "NIRCamInstrument",
        "NIRCamOptics",
        "NIRCamSubarray",
        "ReadNoiseCalibration",
        "RomanCompact",
        "RomanFull",
        "SiModePrior",
        "WavefrontSurface",
        "WssWavefront",
        "WssWavefrontPrior",
        "build_nircam",
        "build_si_mode_prior",
        "compile_train",
        "estimate_read_offsets",
        "field_term_opd_nm",
        "lyot_outline",
        "map_agreement",
        "mask_plane_field",
        "nircam_dither_offset",
        "nircam_instrument",
        "nircam_offset_detector",
        "nircam_response",
        "ramp_readout",
        "read_wss_wavefront",
        "si_sigmas_nm",
        "validate_read_offsets",
    ]
    assert all(hasattr(instrumentarium, name) for name in instrumentarium.__all__)


def test_no_unvalidated_read_noise():
    """Fails if an unvalidated calibration is published as a default."""
    assert not hasattr(instrumentarium, "NIRCAM_READ_NOISE")
    assert "NIRCAM_READ_NOISE" not in instrumentarium.nircam_readout.__all__
    assert instrumentarium.nircam_readout.NIRCAM_READ_NOISE == {}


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


def test_a_built_path_wraps_and_installs_in_an_observatory():
    """A complete entrance-to-Lyot path wraps with ``from_path`` and installs.

    The wrapped object is served unchanged by ``for_telescope``, and with no
    declared pupil identifier the pupil match is reported unverified.
    """
    pupil = SimplePupil(circumscribed_diameter_m=6.0, collecting_area_m2=np.pi * 9.0)
    grid = PixelGrid.pupil(16)
    stop = SampledOptic(jnp.ones(grid.shape), grid, PlaneKind.PUPIL)
    field = Field(jnp.ones(grid.shape, dtype=complex), grid, PlaneKind.PUPIL)
    coronagraph = PathCoronagraph.from_path(
        OpticalPath((Stage("stop", stop),)),
        field,
        pupil=pupil,
        reference_wavelength_nm=600.0,
        max_separation_lod=2.5,
        pixel_scale_lod=0.25,
        n_sky_screens=4,
        seed=17,
    )
    assert coronagraph.for_telescope(Telescope(pupil)) is coronagraph
    observatory = Observatory(
        Telescope(pupil),
        (
            Instrument(
                "imager",
                coronagraph=coronagraph,
                detector=IdealDetector(pixel_scale_arcsec=0.01, shape=(8, 8)),
            ),
        ),
    )
    assert observatory.select("imager").pupil_match == "unverified"
