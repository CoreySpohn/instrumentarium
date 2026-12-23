"""Band image of the reference path: one ``build_nircam`` path per node."""

import dataclasses

from conftest import build_case
from optixstuff.grids import Image, Measure


def nircam_band_image(config, inputs, band):
    """Photon-weighted band image, each node propagated independently.

    Every node gets its own path from ``build_case``: ``config`` with the
    node wavelength (so the lambda/D scale, the OPD phase, the source tilt
    and the mask sampling all follow the node) and, when the band carries
    SI OPDs, ``inputs`` with the node's SI OPD. All nodes land on the same
    angular output grid (``detector_npix * oversample`` samples at
    ``pixel_scale_arcsec / oversample``), and their energy images are summed
    with the weights normalized to unit sum.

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
