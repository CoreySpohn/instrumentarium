"""Quality flags of the JWST pipeline, and which of them make a NIRCam value unknown.

Source:
https://jwst-pipeline.readthedocs.io/en/latest/jwst/references_general/references_general.html
"""

__all__ = ["NIRCAM_FLAGS", "NIRCAM_UNKNOWN_FLAGS"]

NIRCAM_FLAGS = {
    "DO_NOT_USE": 0,
    "SATURATED": 1,
    "JUMP_DET": 2,
    "DROPOUT": 3,
    "OUTLIER": 4,
    "PERSISTENCE": 5,
    "AD_FLOOR": 6,
    "CHARGELOSS": 7,
    "NON_SCIENCE": 9,
    "DEAD": 10,
    "HOT": 11,
    "WARM": 12,
    "LOW_QE": 13,
    "RC": 14,
    "TELEGRAPH": 15,
    "NONLINEAR": 16,
    "BAD_REF_PIXEL": 17,
    "NO_FLAT_FIELD": 18,
    "NO_GAIN_VALUE": 19,
    "NO_LIN_CORR": 20,
    "NO_SAT_CHECK": 21,
    "UNRELIABLE_BIAS": 22,
    "UNRELIABLE_DARK": 23,
    "UNRELIABLE_SLOPE": 24,
    "UNRELIABLE_FLAT": 25,
    "OPEN": 26,
    "ADJ_OPEN": 27,
    "FLUX_ESTIMATED": 28,
    "MSA_FAILED_OPEN": 29,
    "OTHER_BAD_PIXEL": 30,
    "REFERENCE_PIXEL": 31,
}
"""Bit number of each quality flag of the pipeline. Bit 8 is reserved."""

NIRCAM_UNKNOWN_FLAGS = (
    "DO_NOT_USE",
    "DROPOUT",
    "OUTLIER",
    "NON_SCIENCE",
    "DEAD",
    "HOT",
    "RC",
    "TELEGRAPH",
    "BAD_REF_PIXEL",
    "NO_FLAT_FIELD",
    "NO_GAIN_VALUE",
    "UNRELIABLE_SLOPE",
    "OPEN",
    "ADJ_OPEN",
    "FLUX_ESTIMATED",
    "OTHER_BAD_PIXEL",
    "REFERENCE_PIXEL",
)
"""Flags that make a value unknown: it is rejected, is no measurement of the light, or
scatters in a way that no variance in the file describes. All others are reported and
do not stop a read. A jump or saturation is reported: the slope of the groups that are
left is good, and the noise knows how few they are."""
