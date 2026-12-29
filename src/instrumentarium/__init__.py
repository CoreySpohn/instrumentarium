"""NIRCam, NIRISS and Roman Coronagraph optical-path models built on physicaloptix."""

from instrumentarium.jwst_files import WssComponents, wss_components
from instrumentarium.nircam import NIRCamInputs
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
    nircam_electron_rate_scale,
    nircam_filter_pose,
    nircam_pixel_basis,
    nircam_timing,
    nircam_zero_point,
    open_nircam_file,
    read_nircam_frame,
)
from instrumentarium.nircam_optics import lyot_outline, mirror_outline
from instrumentarium.nircam_readout import (
    NIRCAM_READ_PATTERNS,
    SUB320A335R,
    NIRCamSubarray,
    ReadNoiseCalibration,
    ReadOffsetRms,
    estimate_read_offsets,
    ramp_readout,
)
from instrumentarium.niriss_optics import (
    NIRISSInputs,
    niriss_response,
    read_niriss_inputs,
)
from instrumentarium.niriss_readout import (
    NIS_AMI1,
    NIS_CEN,
    NIRISSAperture,
    niriss_detector,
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
