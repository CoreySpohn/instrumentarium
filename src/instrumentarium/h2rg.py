"""The HAWAII-2RG arrays of JWST, on a pixel grid of straight axes."""

from chargedup import DetectorHardware, InterpixelCapacitance
from chargedup.integration import IntegratingDetector
from chargedup.response import ChargeResponse
from coronagraphoto.observatory import ZeroPoint
from hwoutils.conversions import mjy_per_sr_to_jy

PIXEL_PITCH_UM = 18.0  # of the sensor chip, whatever the camera

# Room for a fit of the diffusion, as a multiple of the width of the calibration.
_DIFFUSION_ROOM = 1.5


def h2rg_detector(
    *,
    array_shape,
    scale_arcsec,
    basis_arcsec,
    crpix,
    oversample,
    origin_yx,
    shape,
    diffusion_sigma_um,
    coupling,
    gain_e_per_dn,
    readout,
    read_time_s,
    full_well_e,
    max_diffusion_sigma_um=None,
    pixel_pitch_um=PIXEL_PITCH_UM,
    **hardware,
) -> IntegratingDetector:
    """Build a detector for light that is already counted in electrons.

    The quantum efficiency is one, because the response of a filter has it. Every number
    of the array comes from the camera, since no two arrays share them.

    Args:
        array_shape: Rows and columns of the array that is read.
        scale_arcsec: Side of a square pixel with the mean area.
        basis_arcsec: Steps on the sky of one pixel.
        crpix: Pixel of the optical axis, one-based (column, row).
        oversample: Light samples per pixel side.
        origin_yx: First row and column of a window, from zero.
        shape: Shape of the window, or None for the whole array.
        diffusion_sigma_um: Width of the charge diffusion.
        coupling: Kernel of the coupling between pixels.
        gain_e_per_dn: Electrons for one count.
        readout: How the groups become one number.
        read_time_s: Time of one frame.
        full_well_e: Electrons in one ramp from which on a pixel is unknown, or None.
        max_diffusion_sigma_um: Largest width that a fit may try. None allows half more
            than ``diffusion_sigma_um``.
        pixel_pitch_um: Side of a pixel on the chip.
        **hardware: Further fields of ``chargedup.DetectorHardware``.

    Returns:
        The detector on its grid.
    """
    if max_diffusion_sigma_um is None:
        max_diffusion_sigma_um = _DIFFUSION_ROOM * diffusion_sigma_um
    array = DetectorHardware(
        pixel_scale_arcsec=scale_arcsec,
        shape=tuple(array_shape),
        qe=1.0,
        response=ChargeResponse(
            diffusion_sigma_um, max_sigma_um=max_diffusion_sigma_um
        ),
        pixel_pitch_um=(pixel_pitch_um, pixel_pitch_um),
        ipc=InterpixelCapacitance.from_kernel(coupling),
        gain_e_per_dn=gain_e_per_dn,
        readout=readout,
        read_time_s=read_time_s,
        full_well_e=full_well_e,
        **hardware,
    )
    return IntegratingDetector(
        array,
        oversample,
        origin_yx=origin_yx,
        shape=shape,
        axis_xy=(crpix[0] - 1, crpix[1] - 1),
        basis_arcsec=basis_arcsec,
    )


def h2rg_zero_point(photmjsr, pixar_sr, detector, relative_response, stop) -> ZeroPoint:
    """Return the electrons per second of 1 Jy from the keywords of the pipeline.

    Args:
        photmjsr: MJy per steradian for one count per second.
        pixar_sr: Solid angle that goes with it, in steradians.
        detector: What holds the gain.
        relative_response: Relative electrons per photon against wavelength.
        stop: ``stop_at_calibration`` of the zero point.
    """
    rate = detector.hardware.gain_e_per_dn / mjy_per_sr_to_jy(photmjsr, pixar_sr)
    return ZeroPoint(rate, relative_response, stop)
