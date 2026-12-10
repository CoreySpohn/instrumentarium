"""A1: the keyed observation fixture on the real NIRCam instrument.

Four exposures that cross every key (two rolls, two telescope epochs, two stop states,
two instrument epochs, a target with a companion and a reference without, two crops
with fractional mask centres and dithers) go through photomancy's keyed forward with
the NIRCam builder, its detector and its zero point:

- (a) records permuted independently of the exposures, keys remapped, give the same
  prediction per exposure;
- (b) one perturbed record changes only the rows that reference it;
- (c) the signed two-axis companion position at both rolls lands where the exposure
  CD matrix says, against a direct Fourier sum.
"""

import dataclasses
import functools

import equinox as eqx
import ineedvalidation as vv
import keyed_fixture as kf
import numpy as np
import pytest
from hwoutils.conversions import arcsec_to_rad
from hwoutils.testing import ulps
from optixstuff.exposure import Pointing
from photomancy import image
from photomancy.image import ImageModel, ObservationForward, ObservationTable


@functools.cache
def _fixture():
    return kf.rich()


@functools.cache
def _baseline():
    fx = _fixture()
    return kf.images(fx.model, fx.data)


def _peak(images):
    return max(float(np.max(np.abs(i))) for i in images)


def _with(model, **changes):
    return ImageModel(
        **{f.name: getattr(model, f.name) for f in dataclasses.fields(model)} | changes
    )


FAMILIES = ("telescope_epochs", "states", "instrument_epochs", "scenes")


def _permuted(model, families):
    """The model with the named record families reversed, the table rebuilt by name.

    Scenes and their samplings are reversed together: the sampling check couples them.
    """
    keys = model.table
    flip = "scenes" in families

    def order(name):
        records = getattr(model, name)
        return records[::-1] if name in families else records

    rows = [
        dict(
            scene=1 - keys.scene[e] if flip else keys.scene[e],
            sampling=1 - keys.sampling[e] if flip else keys.sampling[e],
            epoch=model.telescope_epochs[keys.epoch[e]].name,
            state=model.states[keys.state[e]].name,
            calibration_state=model.states[keys.calibration_state[e]].name,
            si_epoch=model.instrument_epochs[keys.si_epoch[e]].name,
        )
        for e in range(keys.n_rows)
    ]
    changes = {name: order(name) for name in FAMILIES[:3]}
    changes["scenes"] = model.scenes[::-1] if flip else model.scenes
    changes["samplings"] = model.samplings[::-1] if flip else model.samplings
    table = ObservationTable.from_names(
        rows,
        telescope_epochs=changes["telescope_epochs"],
        states=changes["states"],
        instrument_epochs=changes["instrument_epochs"],
    )
    return _with(model, table=table, **changes)


PERMUTED = [(name,) for name in FAMILIES] + [FAMILIES]


@pytest.mark.float64_only(reason="the permutation bound is 16 ulp of the float64 peak")
@pytest.mark.medium(reason="five permuted models through the NIRCam forward")
@vv.case("scene-fits", "code-verification", basis="floating-point")
@pytest.mark.parametrize("families", PERMUTED, ids="+".join)
def test_permuting_records_independently_of_exposures_changes_nothing(families):
    """A1(a): reversing record families, each alone or all, changes no prediction.

    Truth source: the same model with the named families in reverse order and the
    table rebuilt from names. The instrument epoch of a row differs from its telescope
    epoch (rows read i0, i1, i1, i0 beside t0, t0, t1, t1), so the two keys never
    coincide.
    Tolerance basis: floating-point, ``ulps(16, peak)`` (a gathered record is the same
    value; the stacked and the single scene differ in summation order only). The error
    of the reference is zero by construction; the error of the mutants below is the
    size of the epoch effect, many orders above the bound.
    Fails if: an exposure reads a record by a fixed position, or one family by another
    family's key.
    """
    fx = _fixture()
    want = _baseline()
    got = kf.images(_permuted(fx.model, families), fx.data)
    atol = ulps(16, _peak(want))
    for a, b in zip(want, got, strict=True):
        np.testing.assert_allclose(b, a, rtol=0, atol=atol)


_ORIGINAL_ROW = ObservationForward._row


def _epoch_zero(self, model, row):
    record = _ORIGINAL_ROW(self, model, row)
    return (record[0], record[1], model.telescope_epochs[0].surface, *record[3:])


def _si_by_the_epoch_key(self, model, row):
    record = _ORIGINAL_ROW(self, model, row)
    si = model.instrument_epochs[model.table.epoch[row]].si_coeffs
    return (*record[:5], si, *record[6:])


@pytest.mark.float64_only(reason="the permutation bound is 16 ulp of the float64 peak")
@pytest.mark.medium(reason="a permuted model through the NIRCam forward")
@pytest.mark.parametrize(
    ("mutant", "families"),
    [
        (_epoch_zero, ("telescope_epochs",)),
        (_si_by_the_epoch_key, ("telescope_epochs",)),
        (_si_by_the_epoch_key, ("instrument_epochs",)),
    ],
    ids=["epoch-zero", "si-by-epoch-key-t", "si-by-epoch-key-i"],
)
def test_a_wrong_record_read_fails_the_permutation_test(mutant, families, monkeypatch):
    """The failing mutants of A1(a): a fixed epoch 0, the SI read by the epoch key."""
    fx = _fixture()
    monkeypatch.setattr(ObservationForward, "_row", mutant)
    want = kf.images(fx.model, fx.data)
    got = kf.images(_permuted(fx.model, families), fx.data)
    worst = max(float(np.max(np.abs(a - b))) for a, b in zip(want, got, strict=True))
    assert worst > 1e-3 * _peak(want)


# Each perturbation: the leaf, a change that moves the image by more than the
# threshold below, and the rows that reference the record.
PERTURBATIONS = {
    "telescope_epochs[1].surface.basis.coeffs": (
        lambda m: m.telescope_epochs[1].surface.basis.coeffs,
        lambda v: v * 1.5 + 10.0,
        {2, 3},
    ),
    "states[1].placement.shift_m": (
        lambda m: m.states[1].placement.shift_m,
        lambda v: v + 0.05,
        {1, 3},
    ),
    "instrument_epochs[0].si_coeffs": (
        lambda m: m.instrument_epochs[0].si_coeffs,
        lambda v: v + 3.0,
        {0, 3},
    ),
    "instrument_epochs[1].si_coeffs": (
        lambda m: m.instrument_epochs[1].si_coeffs,
        lambda v: v + 3.0,
        {1, 2},
    ),
    "exposures[0].pointing.offset_mas": (
        lambda m: m.exposures[0].pointing.offset_mas,
        lambda v: v + 20.0,
        {0},
    ),
    "scenes[1].star.flux_scale": (
        lambda m: m.scenes[1].star.flux_scale,
        lambda v: v * 1.5,
        {2, 3},
    ),
}


@pytest.mark.float64_only(reason="unreferenced rows compare bit for bit in float64")
@pytest.mark.medium(reason="a perturbed model through the NIRCam forward")
@vv.case("scene-fits", "code-verification", basis="exact-algebra")
@pytest.mark.parametrize("name", PERTURBATIONS)
def test_perturbing_one_record_changes_only_the_rows_that_reference_it(name):
    """A1(b): one perturbed record moves its rows; the other rows are bit-identical.

    Truth source: the table. Rows 0 to 3 read telescope epochs (t0, t0, t1, t1), stop
    states (s0, s1, s0, s1), instrument epochs (i0, i1, i1, i0) and scenes (target,
    target, reference, reference); each exposure is its own record.
    Tolerance basis: exact-algebra (an unreferenced row compares equal bit for bit; a
    referenced row moves by more than 1e-3 of the peak, the largest perturbation here
    being a wavefront change of a few nanometers).
    Fails if: a row reads a record that the table does not key (the mutant below reads
    stop state 0 for every row, so perturbing state 1 changes nothing).
    """
    getter, bump, rows = PERTURBATIONS[name]
    fx = _fixture()
    before = _baseline()
    bumped = eqx.tree_at(getter, fx.model, bump(getter(fx.model)))
    after = kf.images(bumped, fx.data)
    for row, (a, b) in enumerate(zip(before, after, strict=True)):
        if row in rows:
            assert np.max(np.abs(a - b)) > 1e-3 * _peak(before), row
        else:
            assert np.array_equal(a, b), row


@pytest.mark.float64_only(reason="the mutant is judged against the float64 baseline")
@pytest.mark.medium(reason="a perturbed model through the NIRCam forward")
def test_a_fixed_state_read_fails_the_perturbation_test(monkeypatch):
    """The failing mutant of A1(b): every row reads stop state 0."""
    fx = _fixture()
    original = ObservationForward._row

    def state_zero(self, model, row):
        record = original(self, model, row)
        return (*record[:3], model.states[0], model.states[0], *record[5:])

    monkeypatch.setattr(ObservationForward, "_row", state_zero)
    # The reference fractions are evaluated once per calibration state outside the
    # row map, so the mutant also keys them on state 0.
    monkeypatch.setattr(image, "_calibration_key", lambda table, row: 0)
    getter, bump, _ = PERTURBATIONS["states[1].placement.shift_m"]
    before = kf.images(fx.model, fx.data)
    after = kf.images(eqx.tree_at(getter, fx.model, bump(getter(fx.model))), fx.data)
    assert all(np.array_equal(a, b) for a, b in zip(before, after, strict=True))


# ---------------------------------------------------------------- (c) the position


def _rotation_fits(pa_deg):
    """The FITS rotation of a north-up, east-left detector with +y at position angle.

    Written from the FITS convention, not from ``SkyOrientation``: with the pixel
    offsets ``(dx, dy)`` mapped by the pixel scales, ``(E, N) = R (x, y)`` where
    ``R = [[-cos, sin], [sin, cos]]`` for the position angle of +y.
    """
    c, s = np.cos(np.deg2rad(pa_deg)), np.sin(np.deg2rad(pa_deg))
    return np.array([[-c, s], [s, c]])


def _expected_pixel(grid, roll_deg, dither_mas, east_north_arcsec):
    """Pixel of the companion: the mask centre, plus ``CD^-1 (E, N)``, plus the dither.

    ``CD = R B`` maps pixel offsets to the sky; the dither is a detector-frame
    displacement of the source, positive toward higher columns and rows.
    """
    basis = np.asarray(grid.basis)
    cd = _rotation_fits(roll_deg) @ basis
    centre = np.array([grid.center_x, grid.center_y])
    return (
        centre
        + np.linalg.solve(cd, east_north_arcsec)
        + np.linalg.solve(basis, np.asarray(dither_mas) / 1000.0)
    )


def _direct_image(built, pupil, grid, pixel, oversample=8):
    """Companion image from a direct Fourier sum of the pupil at ``pixel``.

    The intensity of the aperture at each node, summed over ``oversample`` squared
    midpoints of every pixel, with the node weights and responses of the band rule and
    one over the wavelength squared (unit entrance energy per node). The grid basis is
    diagonal, so the pupil axes are the pixel axes and the sum factors by rows and
    columns.
    """
    basis = np.asarray(grid.basis)
    ny, nx = grid.shape
    sub = (np.arange(oversample) + 0.5) / oversample - 0.5
    cols = (np.arange(nx)[:, None] + sub).ravel()
    rows = (np.arange(ny)[:, None] + sub).ravel()
    theta_x = basis[0, 0] * (cols - pixel[0]) * float(arcsec_to_rad(1.0))
    theta_y = basis[1, 1] * (rows - pixel[1]) * float(arcsec_to_rad(1.0))
    xy = np.asarray(built.optics.pupil_xy_m)
    x, y = xy[0][0, :], xy[1][:, 0]
    nodes = np.asarray(built.quadrature.nodes_nm[0])
    weights = np.asarray(built.quadrature.weights_nm[0]) * np.asarray(
        built.optics.response_at(nodes)
    )
    total = 0.0
    for lam, w in zip(nodes, weights, strict=True):
        lam_m = lam * 1e-9
        gx = np.exp(-2j * np.pi * np.outer(theta_x, x) / lam_m)
        gy = np.exp(-2j * np.pi * np.outer(theta_y, y) / lam_m)
        field = gy @ pupil @ gx.T
        total = total + w * np.abs(field) ** 2 / lam**2
    box = total.reshape(ny, oversample, nx, oversample).mean(axis=(1, 3))
    return box


def _centroid(image):
    rows, cols = np.mgrid[: image.shape[0], : image.shape[1]]
    return np.array([(cols * image).sum(), (rows * image).sum()]) / image.sum()


@functools.cache
def _position_fixture():
    return kf.position()


# Basis: spike. The centroid of the forward companion and of the direct sum agree to
# 2.1e-4 px at roll 0 and 1.6e-4 px at roll 30 on this fixture (both crops truncate the
# same wings; the forward adds the 8-neighbour coupling and the charge diffusion, which
# are symmetric; the direct sum moves by 2e-5 px between 8 and 16 sub-samples per
# pixel). The failing mutants move the centroid by 4.0 to 7.7 px (swapped axes 6.2 and
# 6.4, mirrored parity 7.7 and 4.0). The bound is 1e-3 px, the astrometric budget,
# about five times the measured error.
POSITION_ATOL_PX = 1e-3


def _position_errors():
    fx = _position_fixture()
    images = kf.images(fx.model, fx.data)
    errors = []
    for index, (roll, dither) in enumerate(zip(fx.rolls, fx.dithers, strict=True)):
        companion = images[2 * index] - images[2 * index + 1]
        got = _centroid(companion)
        pixel = _expected_pixel(fx.grid, roll, dither, fx.east_north)
        want = _centroid(_direct_image(fx.built, fx.pupil, fx.grid, pixel))
        errors.append(np.abs(got - want).max())
    return errors


@pytest.mark.float64_only(
    reason="the companion is the difference of two float64 images"
)
@pytest.mark.medium(reason="a direct Fourier sum and two forwards")
@vv.case("scene-fits", "code-verification", basis="spike")
@vv.seam("skyscapes", "instrumentarium")
def test_the_companion_lands_where_the_cd_matrix_puts_it_at_both_rolls():
    """A1(c): signed two-axis companion position against the CD matrix and a direct sum.

    Truth source: the companion sky position (E, N) from the scene, the position angle
    and the pixel scales of the exposure through ``CD = R B`` (the FITS rotation for a
    north-up, east-left detector, written here), the dither as a detector-frame
    displacement, and a direct Fourier sum of the round pupil at that pixel on the same
    crop (the image is the target minus the star-only reference, so only the companion
    is left). The centroid is compared on the crop for both, so the truncation of the
    wings is shared.
    Tolerance basis: spike, see ``POSITION_ATOL_PX``.
    Fails if: the axes are swapped, or the parity is mirrored (the separation is kept,
    the position is not).
    """
    errors = _position_errors()
    assert len(errors) == 2
    assert max(errors) < POSITION_ATOL_PX


def _swapped_axes(self, east, north, parity):
    x, y = _ORIGINAL_OFFSETS(self, east, north, parity)
    return y, x


def _mirrored_parity(self, east, north, parity):
    return _ORIGINAL_OFFSETS(self, east, north, -parity)


_ORIGINAL_OFFSETS = Pointing.detector_offsets_arcsec


@pytest.mark.float64_only(
    reason="the companion is the difference of two float64 images"
)
@pytest.mark.medium(reason="a direct Fourier sum and two forwards")
@pytest.mark.parametrize("mutant", [_swapped_axes, _mirrored_parity])
def test_swapped_axes_and_mirrored_parity_fail_the_position_test(mutant, monkeypatch):
    """The failing mutants of A1(c): the position moves by 4 px or more."""
    monkeypatch.setattr(Pointing, "detector_offsets_arcsec", mutant)
    assert min(_position_errors()) > 100 * POSITION_ATOL_PX
