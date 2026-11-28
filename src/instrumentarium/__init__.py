"""NIRCam and Roman Coronagraph optical-path models built on physicaloptix."""

from instrumentarium.nircam import (
    NIRCamBand,
    NIRCamConfig,
    NIRCamInputs,
    build_nircam,
    build_nircam_band,
    mask_plane_field,
    nircam_band_image,
)
from instrumentarium.roman import RomanCompact
from instrumentarium.roman_full import RomanFull, compile_train

__all__ = [
    "NIRCamBand",
    "NIRCamConfig",
    "NIRCamInputs",
    "RomanCompact",
    "RomanFull",
    "build_nircam",
    "build_nircam_band",
    "compile_train",
    "mask_plane_field",
    "nircam_band_image",
]
