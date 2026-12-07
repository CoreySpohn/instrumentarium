"""NIRCam and Roman Coronagraph optical-path models built on physicaloptix."""

from instrumentarium import nircam_noise as nircam_noise
from instrumentarium.nircam import (
    NIRCamBand,
    NIRCamConfig,
    NIRCamInputs,
    NIRCamPixelResponse,
    build_nircam,
    build_nircam_band,
    mask_plane_field,
    nircam_detector_rates,
)
from instrumentarium.roman import RomanCompact
from instrumentarium.roman_full import RomanFull, compile_train

__all__ = [
    "NIRCamBand",
    "NIRCamConfig",
    "NIRCamInputs",
    "NIRCamPixelResponse",
    "RomanCompact",
    "RomanFull",
    "build_nircam",
    "build_nircam_band",
    "compile_train",
    "mask_plane_field",
    "nircam_detector_rates",
]
