"""NIRCam and Roman Coronagraph optical-path models built on physicaloptix."""

from instrumentarium import nircam_noise as nircam_noise
from instrumentarium.nircam import (
    MaskSampling,
    NIRCamBand,
    NIRCamInputs,
    build_nircam,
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
    "NRCALONG_F444W_HEADER",
    "AlignmentTerm",
    "LagModelRecord",
    "MaskSampling",
    "NIRCamBand",
    "NIRCamHeader",
    "NIRCamInputs",
    "NIRCamInstrument",
    "NIRCamOptics",
    "RomanCompact",
    "RomanFull",
    "SiModePrior",
    "WavefrontSurface",
    "WssWavefrontPrior",
    "build_nircam",
    "build_si_mode_prior",
    "compile_train",
    "field_term_opd_nm",
    "lyot_outline",
    "map_agreement",
    "mask_plane_field",
    "nircam_instrument",
    "si_sigmas_nm",
]
