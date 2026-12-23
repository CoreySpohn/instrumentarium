"""NIRCam and Roman Coronagraph optical-path models built on physicaloptix."""

from instrumentarium.nircam import (
    MaskSampling,
    NIRCamBand,
    NIRCamInputs,
    build_nircam,
)
from instrumentarium.nircam_files import (
    WssWavefront,
    nircam_dither_offset,
    nircam_response,
    read_wss_wavefront,
)
from instrumentarium.nircam_frames import (
    NRCALONG_F444W_MASK335R_HEADER,
    NIRCamHeader,
    nircam_detector,
    nircam_filter_pose,
    nircam_pixel_basis,
    nircam_zero_point,
    open_nircam_file,
    read_nircam_frame,
)
from instrumentarium.nircam_optics import lyot_outline
from instrumentarium.nircam_readout import (
    NIRCAM_READ_PATTERNS,
    SUB320A335R,
    NIRCamSubarray,
    ReadNoiseCalibration,
    ReadOffsetRms,
    estimate_read_offsets,
    ramp_readout,
)
from instrumentarium.roman import RomanCompact
from instrumentarium.roman_full import RomanFull, compile_train
from instrumentarium.wavefront_prior import (
    AlignmentTerm,
    LagModelRecord,
    SiModePrior,
    WssWavefrontPrior,
    build_si_mode_prior,
    map_agreement,
    si_sigmas_nm,
)

__all__ = [
    "NIRCAM_READ_PATTERNS",
    "NRCALONG_F444W_MASK335R_HEADER",
    "SUB320A335R",
    "AlignmentTerm",
    "LagModelRecord",
    "MaskSampling",
    "NIRCamBand",
    "NIRCamHeader",
    "NIRCamInputs",
    "NIRCamSubarray",
    "ReadNoiseCalibration",
    "ReadOffsetRms",
    "RomanCompact",
    "RomanFull",
    "SiModePrior",
    "WssWavefront",
    "WssWavefrontPrior",
    "build_nircam",
    "build_si_mode_prior",
    "compile_train",
    "estimate_read_offsets",
    "lyot_outline",
    "map_agreement",
    "nircam_detector",
    "nircam_dither_offset",
    "nircam_filter_pose",
    "nircam_pixel_basis",
    "nircam_response",
    "nircam_zero_point",
    "open_nircam_file",
    "ramp_readout",
    "read_nircam_frame",
    "read_wss_wavefront",
    "si_sigmas_nm",
]
