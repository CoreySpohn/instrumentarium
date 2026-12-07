"""NIRCam and Roman Coronagraph optical-path models built on physicaloptix."""

from instrumentarium import nircam_noise
from instrumentarium.nircam import (
    NIRCamBand,
    NIRCamConfig,
    NIRCamInputs,
    build_nircam,
    build_nircam_band,
    mask_plane_field,
)
from instrumentarium.nircam_noise import *  # noqa: F403
from instrumentarium.roman import RomanCompact
from instrumentarium.roman_full import RomanFull, compile_train

__all__ = [
    "NIRCamBand",
    "NIRCamConfig",
    "NIRCamInputs",
    *nircam_noise.__all__,
    "RomanCompact",
    "RomanFull",
    "build_nircam",
    "build_nircam_band",
    "compile_train",
    "mask_plane_field",
]
