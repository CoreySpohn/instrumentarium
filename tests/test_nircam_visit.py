"""A made-up visit from its files to a law, and the chi square of its frames.

The files are those of ``test_nircam_frames``: ramps drawn read by read and fitted as
the pipeline does, with offsets of every row, every column and every frame. Their
VAR_RNOISE is 8 times too large, so the noise that they state is wrong and the
measured calibration has to say so. Two dithers, four integrations each.
"""

import dataclasses
import itertools

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
import test_nircam_frames as ramps
import test_nircam_optics as optics
from coronagraphoto import visit
from coronagraphoto.observatory import Instrument, Observatory, Telescope
from hwoutils.epoch import Epoch
from optixstuff.light import BandRule
from physicaloptix.path import reference_node_fractions
from test_nircam_files import _camera, _field_table, _wss
from test_nircam_mask_place import _scene

from instrumentarium import nircam_dither_offset, nircam_response, read_wss_wavefront
from instrumentarium.nircam_observation import nircam_zero_point

DITHERS = ({"XOFFSET": 0.0, "YOFFSET": 0.0}, {"XOFFSET": 0.030, "YOFFSET": -0.020})
DRAWS = 200
STAR_JY = 10.0
TOO_LARGE = 8.0
EDGES_PIXELS = (0.0, 2.5, 4.0, 5.5, 12.0)


def _optic(detector):
    """The optic of the made-up camera, on the wavefront of a made-up file."""
    inputs = optics._channel()
    side = inputs.pupil_amplitude.shape[0]
    wavefront = read_wss_wavefront(
        _wss(lambda x, y: 0.004 * x * y),
        camera_at_sensing=_camera(lambda x, y: 0.0 * x),
        field_table=_field_table((5.0, -3.0)),
        v2v3_arcsec=(107.370063, -405.069029),
        n_pupil=side,
        pixel_m=inputs.pupil_diameter_m / side,
    )
    inputs = eqx.tree_at(
        lambda i: i.ote_opd_nm,
        inputs,
        jnp.asarray(wavefront.opd_nm),
        is_leaf=lambda leaf: leaf is None,
    )
    table = np.array([2900.0, 3700.0]), np.array([0.7, 0.4])
    response, _ = nircam_response(
        {"made up": table}, optics.BAND, [optics.BAND.low_nm, optics.BAND.high_nm]
    )
    return optics.nircam_optics(
        inputs,
        optics.BAND,
        detector.grid.basis,
        response=response,
        mask_oversample=2,
        si_tilt_reference_nm=None,
    ), response


def _visit(calibration):
    """Build the law of two files, and return it with what the files are made from."""
    detector = ramps.detector_of(oversample=2)
    optic, response = _optic(detector)
    rule = BandRule.from_band(optics.BAND)  # nodes for every pixel of the frame
    passed = reference_node_fractions(
        optic.path,
        optic.entrance,
        BandRule.from_band(optics.BAND, order=1).nodes_nm,  # the band center
        through="si_support",
        without=("focal_mask",),
    )
    gain = nircam_zero_point(
        ramps.CALIBRATION, detector, response, fraction_passed=passed[0]
    )
    observatory = Observatory(
        Telescope(25.4),
        {"array": detector},
        {"F444W": Instrument(optic, "array", rule, gain)},
    )
    dated = Epoch(2460252.75, scale="tdb")  # the exposures start at dates
    sky = {"star": _scene((0.2, 40.0), sky=False, star=STAR_JY, epoch=dated)}
    exposures = []
    for k, dither in enumerate(DITHERS):
        header = ramps.HEADER | dither | {"EXPSTART": 60252.25 + 0.01 * k}
        ny, nx = ramps.SHAPE
        # The exposure comes with its noise, so a first file has to be read before
        # the law exists. Its light is not used, its read noise is.
        planes = next(
            ramps.files(
                ramps.draw_ramps(np.random.default_rng(1), 1, ramps.light_map()),
                np.zeros((ramps.N_INTS, ramps.N_GROUPS, ny, nx), dtype=int),
            )
        )
        planes["var_rnoise"] = planes["var_rnoise"] * TOO_LARGE
        exposure, _ = ramps.read(
            planes,
            detector,
            header,
            identity=f"dither {k}",
            noise_calibration=calibration,
            pointing_offset_mas=nircam_dither_offset(dither),
        )
        exposures.append((exposure, header))
    law = visit.law(sky, observatory, [e for e, _ in exposures])
    return sky, observatory, detector, exposures, law


def _light(detector, charge_e, time_s):
    """Electrons/s before the flat on the whole subarray, from the charge of a law."""
    (ny, nx), (y, x) = detector.charge_grid.shape, detector.origin_yx
    margin = (ny - detector.grid.shape[0]) // 2
    full = np.pad(ramps.flat_map(), margin)
    image = np.asarray(charge_e) / time_s / full[y : y + ny, x : x + nx]
    light = np.zeros(full.shape)
    light[y : y + ny, x : x + nx] = image
    return light[margin:-margin, margin:-margin] if margin else light


def _draw(rng, detector, exposures, law):
    """``DRAWS`` files of each exposure, their integrations fitted as the pipeline."""
    drawn = []
    flags = np.zeros((ramps.N_INTS, ramps.N_GROUPS, *ramps.SHAPE), dtype=int)
    widths = (*ramps.OFFSETS_E_PER_S, ramps.LEVEL_E_PER_S)
    for (exposure, _), charge in zip(exposures, law.charge, strict=True):
        light = _light(detector, charge, float(exposure.plan.live_time_s))
        groups = ramps.draw_ramps(rng, DRAWS, light, offsets=widths)
        files = []
        for planes in ramps.files(groups, flags):
            planes["var_rnoise"] = planes["var_rnoise"] * TOO_LARGE
            files.append(planes)
        drawn.append(files)
    return drawn


def _chi_square(detector, exposures, law, drawn, calibration):
    """Mean chi square per pixel of the draws in rings about the mask, with its error.

    The noise of a ring is its whole block of the covariance that the law states.
    """
    frames = [
        [
            ramps.read(
                planes,
                detector,
                header,
                identity=exposure.identity,
                noise_calibration=calibration,
                pointing_offset_mas=nircam_dither_offset(header),
            )[1]
            for planes in files
        ]
        for (exposure, header), files in zip(exposures, drawn, strict=True)
    ]
    residual = np.stack(
        [[np.asarray(f.data) for f in each] for each in frames], axis=1
    ) - np.asarray(law.pixels.center)
    n_exposures, ny, nx = law.pixels.center.shape
    size = n_exposures * ny * nx
    basis = jnp.eye(size).reshape(n_exposures, ny, nx, size)
    scored, _ = law.given([each[0] for each in frames])
    inverse = np.asarray(scored.solve(basis)).reshape(size, size)
    covariance = np.linalg.inv(inverse)
    y, x = np.indices((ny, nx))
    (crx, cry), (oy, ox) = ramps.CRPIX, detector.origin_yx
    radius = np.hypot(y + oy + 1 - cry, x + ox + 1 - crx)
    rows = residual.reshape(DRAWS, size)
    out = []
    for low, high in itertools.pairwise(EDGES_PIXELS):
        inside = np.ravel(
            np.tile((radius >= low) & (radius < high), (n_exposures, 1, 1))
        )
        block = covariance[np.ix_(inside, inside)]
        part = rows[:, inside]
        each = np.sum(part * np.linalg.solve(block, part.T).T, axis=1) / inside.sum()
        out.append((each.mean(), np.sqrt(2 / (DRAWS * inside.sum()))))
    return np.array(out)


@pytest.mark.medium(reason="draws 160 files of ramps and fits them")
def test_a_visit_read_from_its_files_has_a_chi_square_of_one():
    """Fails if the files, read into a law, do not scatter as the law says.

    Also if the two faults cannot be seen: the frame level left out, and the read noise
    of the file taken as it is.
    """
    good = dataclasses.replace(ramps.offsets_calibration(), rnoise_scale=1 / TOO_LARGE)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(ramps, "N_INTS", 4)
        patch.setattr(ramps, "HEADER", ramps.HEADER | {"NINTS": 4})
        numbers = {}
        *_, detector, exposures, law = _visit(good)
        drawn = _draw(np.random.default_rng(2), detector, exposures, law)
        numbers["law"] = _chi_square(detector, exposures, law, drawn, good)
        faults = {
            "no level": dataclasses.replace(good, level_rms=None),
            "file read noise": "file",
        }
        for name, calibration in faults.items():
            *_, other, faulty = _visit(calibration)
            numbers[name] = _chi_square(detector, other, faulty, drawn, calibration)
    jax.clear_caches()
    mean, error = numbers["law"].T
    assert np.all(np.abs(mean - 1) < 4 * error), (mean, error)
    for name in faults:
        mean, error = numbers[name].T
        assert np.all(np.abs(mean - 1) > 4 * error), (name, mean, error)
