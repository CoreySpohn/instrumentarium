"""Independent oracle for the band relay: one ``build_nircam`` path per node."""

import dataclasses

import jax.numpy as jnp
from conftest import build_case
from hwoutils.precision import like
from optixstuff.grids import Image, Measure, PixelGrid
from physicaloptix.core import ChromaticTable, PlaneKind
from physicaloptix.elements import SampledOptic
from physicaloptix.path import OpticalPath, Stage
from physicaloptix.sources import PointSource

from instrumentarium.nircam import _nircam_relay


def nircam_band_image(config, inputs, band):
    """Photon-weighted band image, each node propagated independently.

    Every node gets its own path from ``build_case``: ``config`` with the
    node wavelength (so the lambda/D scale, the OPD phase, the source tilt
    and the mask sampling all follow the node) and, when the band carries
    SI OPDs, ``inputs`` with the node's SI OPD. All nodes land on the same
    angular output grid (``detector_npix * oversample`` samples at
    ``pixel_scale_arcsec / oversample``), and their energy images are summed
    with the weights normalized to unit sum. This is the independent oracle of the
    band relay: one path per node, no late binding.

    Args:
        config: Everything but the wavelength, which each node replaces.
        inputs: The prescription; its SI OPD is replaced per node when
            ``band.si_opd_nm`` is given (otherwise an SI stage at a node
            other than ``inputs.si_wavelength_nm`` fails at build).
        band: The nodes and weights.

    Returns:
        A cell-integrated stellar_flux_fraction Image on the fixed arcsecond grid;
        data have shape (detector_npix * oversample,) on each spatial axis.
    """
    total_weight = sum(band.weights)
    total = None
    for k, (wavelength_nm, weight) in enumerate(
        zip(band.wavelengths_nm, band.weights, strict=True)
    ):
        node_config = config._replace(wavelength_nm=wavelength_nm)
        node_inputs = inputs
        if band.si_opd_nm is not None:
            node_inputs = dataclasses.replace(
                inputs, si_opd_nm=band.si_opd_nm[k], si_wavelength_nm=wavelength_nm
            )
        path, field = build_case(node_config, node_inputs)
        out, _ = path.propagate(field)
        intensity = out.intensity()
        image = (
            dataclasses.replace(
                intensity, data=(weight / total_weight) * intensity.data
            )
            .integrated()
            .data
        )
        total = image if total is None else total + image
    grid = out.grid.to_arcsec(out.grid.frame.reference_wavelength_nm)
    return Image(
        total,
        grid,
        (),
        Measure.integral(),
        "stellar_flux_fraction",
        reconstruction="band_limited",
    )


def nircam_band_model(case, inputs, band):
    """The band relay of the observation builder with per-node science tables.

    The relay (``_nircam_relay``) takes a sampled Lyot stop from ``inputs`` (a clear
    one when ``case`` drops the stop) and the science stage of each node's
    ``build_case`` path, so the model is the late-bound counterpart of
    ``nircam_band_image``. The OTE baseline stage is not in the relay: use a ``case``
    without ``ote_opd``.

    Returns:
        ``(model, source)``: the ``PolychromaticPath`` and the ``PointSource`` at the
        position of ``case``.
    """
    nodes = band.wavelengths_nm
    amplitude = like(inputs.pupil_amplitude, inputs)
    lyot = (
        like(inputs.lyot_amplitude, amplitude)
        if "lyot_stop" in case.stages
        else jnp.ones_like(amplitude)
    )
    relay = _nircam_relay(
        dataclasses.replace(
            inputs,
            focal_mask=inputs.focal_mask if "focal_mask" in case.stages else None,
        ),
        band,
        case.sampling,
        SampledOptic(
            transmission=lyot,
            grid=PixelGrid.pupil(amplitude.shape[0]),
            plane=PlaneKind.PUPIL,
        ),
    )
    science = []
    for k, wavelength_nm in enumerate(nodes):
        node_inputs = inputs
        if band.si_opd_nm is not None:
            node_inputs = dataclasses.replace(
                inputs, si_opd_nm=band.si_opd_nm[k], si_wavelength_nm=wavelength_nm
            )
        path, _ = build_case(case._replace(wavelength_nm=wavelength_nm), node_inputs)
        science.append(path.stage("science_focal"))
    path = relay.path
    stages = (
        *path.stages,
        Stage("science_focal", ChromaticTable(tuple(science), nodes)),
    )
    model = dataclasses.replace(relay, path=OpticalPath(stages))
    return model, PointSource(
        like(case.source_position_arcsec, amplitude), flux=like(1.0, amplitude)
    )
