"""NIRCam and Roman Coronagraph optical-path models built on physicaloptix."""

from instrumentarium.nircam import (
    MaskSampling,
    NIRCamBand,
    NIRCamInputs,
    build_nircam,
    mask_plane_field,
)
from instrumentarium.nircam_files import (
    WssWavefront,
    nircam_dither_offset,
    nircam_response,
    read_wss_wavefront,
)
from instrumentarium.nircam_observation import (
    NRCALONG_F444W_MASK335R_HEADER,
    NIRCamHeader,
    NIRCamInstrument,
    NIRCamOptics,
    WavefrontSurface,
    lyot_outline,
    nircam_instrument,
)
from instrumentarium.nircam_readout import (
    NIRCAM_READ_PATTERNS,
    SUB320A335R,
    NIRCamSubarray,
    ReadNoiseCalibration,
    estimate_read_offsets,
    nircam_offset_detector,
    ramp_readout,
    validate_read_offsets,
)
from instrumentarium.roman import RomanCompact
from instrumentarium.roman_full import RomanFull, compile_train
from instrumentarium.wavefront_prior import (
    AlignmentTerm,
    LagModelRecord,
    SiModePrior,
    WssWavefrontPrior,
    build_si_mode_prior,
    field_term_opd_nm,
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
