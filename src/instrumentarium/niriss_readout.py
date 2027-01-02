"""The detector of NIRISS, for simulated ramps of faint to moderate light."""

from dataclasses import dataclass
from math import sqrt
from pathlib import Path

import numpy as np
from chargedup import RampReadout
from chargedup.integration import IntegratingDetector
from coronagraphoto.observatory import ZeroPoint
from jaxtyping import ArrayLike
from optixstuff import Placement
from optixstuff.spectral import Transmission

from instrumentarium.h2rg import PIXEL_PITCH_UM, h2rg_detector, h2rg_zero_point

__all__ = [
    "NIS_AMI1",
    "NIS_CEN",
    "NIRISSAperture",
    "niriss_detector",
    "niriss_ipc_kernel",
    "niriss_zero_point",
]

_REFERENCE_PIXELS = 4  # rows and columns at every edge of the array without light
_ACTIVE = (2040, 2040)
_READS_PER_GROUP = {"NISRAPID": 1, "NIS": 4}
_KERNEL_SUM_ATOL = 2e-7  # tol: algorithm, rounding of the kernels in their files
_LEAST_COUPLING = -1e-5  # tol: physical, scatter of the outermost measured values


@dataclass(frozen=True)
class NIRISSAperture:
    """A reference point of the SIAF, where a star stands, and the pixels around it.

    Attributes:
        crpix: The point in the read window, one-based (column, row).
        basis_arcsec: Steps on the sky of one pixel there, ``((a, b), (c, d))``.
        v2v3_arcsec: The field point.
        v3_idl_y_angle_deg: Angle from V3 to ideal +y.
        window_origin: First (column, row) of the read window in the full array,
            one-based, as SUBSTRT1 and SUBSTRT2.
        window_shape: Rows and columns of the read window.
        frame_time_s: Time to read it once.
    """

    crpix: tuple[float, float]
    basis_arcsec: tuple[tuple[float, float], tuple[float, float]]
    v2v3_arcsec: tuple[float, float]
    v3_idl_y_angle_deg: float
    window_origin: tuple[int, int]
    window_shape: tuple[int, int]
    frame_time_s: float


# SIAF PRDOPSSOC-073: the middle of the full array, and the star in SUB80, both the same
# for every filter.
NIS_CEN = NIRISSAperture(
    crpix=(1024.5, 1024.5),
    basis_arcsec=((0.065324254, 0.0), (-0.000299460, 0.065814938)),
    v2v3_arcsec=(-291.141, -698.015),
    v3_idl_y_angle_deg=0.56126717,
    window_origin=(1, 1),
    window_shape=(2048, 2048),
    frame_time_s=10.73677,
)
NIS_AMI1 = NIRISSAperture(
    crpix=(46.0, 41.0),
    basis_arcsec=((0.065324948, -0.000013784), (-0.000281688, 0.065722612)),
    v2v3_arcsec=(-296.056739, -762.627999),
    v3_idl_y_angle_deg=0.56126717,
    window_origin=(1045, 1),
    window_shape=(80, 80),
    frame_time_s=0.07544,
)


def niriss_ipc_kernel(root, *, amplifier: str, in_void: bool) -> np.ndarray:
    """Read the measured coupling between pixels in one part of the detector.

    Args:
        root: The folder of the STPSF data.
        amplifier: Which quarter of the detector, ``"A"`` to ``"D"``.
        in_void: Whether the pixels lie on a void in the epoxy, where they couple less.

    Returns:
        The kernel ``(5, 5)`` with the sum one, on the axes of the files. Its outermost
        values scatter about zero, and those below it are set to zero.

    Raises:
        ValueError: There is no such file, or it holds something else.
    """
    from astropy.io import fits

    place = "invoid" if in_void else "notvoid"
    path = Path(root) / f"NIRISS/IPC/ipc5by5median_amp{amplifier}_{place}.fits"
    if not path.is_file():
        raise ValueError(f"no coupling was measured there: {path.name}")
    kernel = np.asarray(fits.getdata(path), dtype=float)
    if (
        kernel.shape != (5, 5)
        or not kernel.min() >= _LEAST_COUPLING
        or abs(kernel.sum() - 1) > _KERNEL_SUM_ATOL
    ):
        raise ValueError(f"{path.name} is not a kernel of 5 by 5 pixels")
    kernel = np.maximum(kernel, 0.0)
    return kernel / kernel.sum()


def niriss_detector(
    aperture: NIRISSAperture,
    *,
    n_groups: int,
    pattern: str = "NISRAPID",
    origin_yx: tuple[int, int] | None = None,
    shape: tuple[int, int] | None = None,
    oversample: int = 2,
    in_void: bool = False,
    coupling: ArrayLike | None = None,
    diffusion_sigma_um: float = PIXEL_PITCH_UM * 0.0202 / 0.065657,
    max_diffusion_sigma_um: float | None = None,
    gain_e_per_dn: float = 1.61,
    read_noise_e_rms: float = 16.8 / sqrt(2),
    dark_e_per_read: float | None = None,
    full_well_e: float | None = 23300.0,
) -> IntegratingDetector:
    """Build the detector whose reading is the slope of one ramp, in electrons.

    A frame of a ``FramePlan`` is one ramp, which lasts
    ``hardware.read_time_s * hardware.readout.frames_per_ramp``. The reading is the
    slope times the time from the middle of the first group to that of the last.

    The numbers are the means over the detector that STScI gives from commissioning
    (JDox, NIRISS Detector Performance). The width of the diffusion is that of STPSF
    2.1.0, fitted to stars. All of them can be changed.

    Args:
        aperture: Where the star stands: ``NIS_CEN`` in the middle of the full array,
            ``NIS_AMI1`` in SUB80, or another point of the SIAF.
        n_groups: Groups of one ramp, two or more.
        pattern: READPATT: ``"NISRAPID"`` with one read for a group, or ``"NIS"`` with
            the mean of four.
        origin_yx: First row and column of a stamp in the read window, from zero. None
            starts at the first pixel with light.
        shape: Shape of the stamp. None goes to the last pixel with light.
        oversample: Light samples per pixel side.
        in_void: Take coupling and dark current of the voids in the epoxy.
        coupling: Kernel of the coupling between pixels, such as
            :func:`niriss_ipc_kernel` reads. None couples 0.44 percent to each of the
            four neighbors, or 0.22 percent in a void.
        diffusion_sigma_um: Width of the charge diffusion.
        max_diffusion_sigma_um: Largest width that a fit may try. None allows half more.
        gain_e_per_dn: Electrons for one count.
        read_noise_e_rms: Noise of one read. The difference of two has 16.8 electrons.
        dark_e_per_read: Dark signal in one frame. None takes 0.515 electrons, or 0.279
            in a void.
        full_well_e: A pixel that collects more electrons in a ramp is unknown. Charge
            starts to move to the neighbors at about 23300 electrons, which this model
            does not follow. None keeps every pixel.

    Returns:
        The detector, on the grid of the pixels with light.

    Raises:
        ValueError: The pattern is unknown, or the stamp holds pixels without light.
    """
    if pattern not in _READS_PER_GROUP:
        raise ValueError(f"{pattern!r} is not one of {', '.join(_READS_PER_GROUP)}")
    if dark_e_per_read is None:
        dark_e_per_read = 0.279 if in_void else 0.515
    if coupling is None:
        beside = 0.0022 if in_void else 0.0044
        coupling = beside * np.array([[0.0, 1, 0], [1, 0, 1], [0, 1, 0]])
        coupling[1, 1] = 1 - 4 * beside
    # First pixel of the window, counted from zero in the part of the array with light.
    first = np.array(aperture.window_origin[::-1]) - 1 - _REFERENCE_PIXELS
    lit_from = np.maximum(-first, 0)
    lit_to = np.minimum(_ACTIVE - first, aperture.window_shape)
    start = lit_from if origin_yx is None else np.array(origin_yx)
    size = lit_to - start if shape is None else np.array(shape)
    if np.any(start < lit_from) or np.any(start + size > lit_to) or np.any(size < 1):
        raise ValueError(
            f"rows and columns {lit_from.tolist()} up to {lit_to.tolist()} of the "
            f"window have light, and the stamp goes from {start.tolist()} up to "
            f"{(start + size).tolist()}"
        )
    column, row = aperture.crpix
    return h2rg_detector(
        array_shape=_ACTIVE,
        scale_arcsec=sqrt(np.linalg.det(aperture.basis_arcsec)),
        basis_arcsec=aperture.basis_arcsec,
        crpix=(column + int(first[1]), row + int(first[0])),
        oversample=oversample,
        origin_yx=tuple((first + start).tolist()),
        shape=tuple(size.tolist()),
        diffusion_sigma_um=diffusion_sigma_um,
        max_diffusion_sigma_um=max_diffusion_sigma_um,
        coupling=coupling,
        gain_e_per_dn=gain_e_per_dn,
        readout=RampReadout(n_groups, _READS_PER_GROUP[pattern]),
        read_time_s=aperture.frame_time_s,
        full_well_e=full_well_e,
        read_noise_e_rms=read_noise_e_rms,
        dark_current_e_per_pixel_s=dark_e_per_read / aperture.frame_time_s,
    )


def niriss_zero_point(
    photmjsr: float,
    pixar_sr: float,
    detector: IntegratingDetector,
    relative_response: Transmission,
    *,
    stop_at_calibration: Placement | ArrayLike | None,
) -> ZeroPoint:
    """Return the electrons per second of a source of 1 Jy, all pixels together.

    Args:
        photmjsr: PHOTMJSR of a calibrated file, or of the filter and PUPIL in the
            PHOTOM reference file, in MJy per steradian for one count per second.
        pixar_sr: PIXAR_SR of the same file, in steradians.
        detector: From :func:`niriss_detector`. It holds the gain.
        relative_response: From ``niriss_optics.niriss_response``.
        stop_at_calibration: What the pupil wheel let through of the standard stars.
            With CLEARP that is ``optic.path.stage("pupil_wheel").placement`` of a new
            ``niriss_optics``. None for a filter in the pupil wheel, where nothing
            stands in the light. The PHOTMJSR of NRM was not measured: the PHOTOM file
            takes that of CLEARP times 0.84 / 0.15, the shares of the light that both
            let through. So 0.15 belongs with it, and not the share of the drawn holes.

    Returns:
        The gain of a ``coronagraphoto.observatory.Instrument``.
    """
    return h2rg_zero_point(
        photmjsr, pixar_sr, detector, relative_response, stop_at_calibration
    )
