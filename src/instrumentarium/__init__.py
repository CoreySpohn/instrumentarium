"""NIRCam and Roman Coronagraph optical-path models built on physicaloptix."""

from instrumentarium import nircam_noise as nircam_noise
from instrumentarium.nircam import (
    NIRCamBand,
    NIRCamConfig,
    NIRCamInputs,
    build_nircam,
    build_nircam_band,
    mask_plane_field,
)
from instrumentarium.nircam_observation import (
    NRCALONG_F444W_HEADER,
    NIRCamHeader,
    NIRCamInstrument,
    NIRCamOptics,
    WavefrontSurface,
    lyot_outline,
    nircam_instrument,
)
from instrumentarium.roman import RomanCompact
from instrumentarium.roman_full import RomanFull, compile_train

__all__ = [
    "NRCALONG_F444W_HEADER",
    "NIRCamBand",
    "NIRCamConfig",
    "NIRCamHeader",
    "NIRCamInputs",
    "NIRCamInstrument",
    "NIRCamOptics",
    "RomanCompact",
    "RomanFull",
    "WavefrontSurface",
    "build_nircam",
    "build_nircam_band",
    "compile_train",
    "lyot_outline",
    "mask_plane_field",
    "nircam_instrument",
]
