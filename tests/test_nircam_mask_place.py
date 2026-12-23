"""Where the focal-plane mask of NIRCam is on the detector.

The places of the four masks are typed here from the science instrument aperture file
(PRD PRDOPSSOC-072, ``XSciRef`` and ``YSciRef``, one-based), apart from the library's
table. The optics are synthetic and symmetric about the axis, so the light of a star on
the mask and of a planet far from it tells where the detector has put them.
"""

import dataclasses

import equinox as eqx
import ineedvalidation as vv
import jax.numpy as jnp
import numpy as np
import pytest
from coronagraphoto.exposure import Exposure
from coronagraphoto.observation import expected
from coronagraphoto.observatory import Instrument, Observatory, Telescope
from hwoutils.constants import arcsec2rad
from hwoutils.testing import ulps
from optixstuff import FramePlan, Pointing
from optixstuff.grids import PixelGrid
from optixstuff.light import BandRule, Image, Pose
from optixstuff.spectral import Band, Transmission
from physicaloptix.elements import BandLimitedRoundMask
from physicaloptix.path import reference_node_fractions
from skyscapes.physical_model import GridPhysicalModel
from skyscapes.scene import AYOZodi, FlatStar, Planet, Scene
from test_nircam_optics import BAND, RESPONSE, SI_NM, _channel, _images, _si_maps
from test_nircam_relay import CORE_SIGMA, DIAMETER_M

from instrumentarium import (
    NRCALONG_F444W_MASK335R_HEADER,
    SUB320A335R,
    MaskSampling,
    NIRCamInputs,
    nircam_instrument,
)
from instrumentarium.nircam_frames import (
    _check_place,
    nircam_detector,
    nircam_filter_pose,
    nircam_pixel_basis,
)
from instrumentarium.nircam_observation import nircam_zero_point
from instrumentarium.nircam_optics import nircam_optics
from instrumentarium.nircam_readout import (
    NIRCAM_MASK_BASIS_ARCSEC,
    NIRCAM_MASK_CRPIX,
)

pytestmark = pytest.mark.float64_only(reason="sampled light requires double precision")

# Aperture: published (column, row), side of the subarray, pixel matrix in arcsec,
# band. The matrix has x and y in its rows and columns and rows of pixels in its
# columns, and is the linear part of sci_to_idl.
MASKS = {
    "NRCA5_MASK335R": (
        (150.2, 174.6),
        320,
        ((0.062016, 0.0), (-0.000303, 0.062832)),
        Band(3000.0, 3600.0),
    ),
    "NRCA5_MASK430R": (
        (151.3, 175.2),
        320,
        ((0.062055, 0.0), (-0.000062, 0.062887)),
        Band(3000.0, 3600.0),
    ),
    "NRCA5_MASKLWB": (
        (151.7, 176.9),
        320,
        ((0.062355, 0.0), (0.000432, 0.063081)),
        Band(3000.0, 3600.0),
    ),
    "NRCA2_MASK210R": (
        (321.8, 331.5),
        640,
        ((0.030532, 0.0), (-0.000227, 0.030814)),
        Band(1900.0, 2200.0),
    ),
}
# Separation in arcsec and angle east of north of two planets. At this roll they lie
# at 70 and 45 degrees from the rows toward the columns.
PLANETS = ((1.0, -45.0), (5.0, -20.0))
ROLL_DEG = 25.0
# Half of the telescope: the images are wider, so fewer pupil samples reach 5 arcsec.
TEST_DIAMETER_M = DIAMETER_M / 2


def _symmetric_optic(band, basis):
    """A round pupil, round mask and round stop: nothing moves light off the axis."""
    x = (np.arange(128) - 63.5) / 128
    radius = np.hypot(*np.meshgrid(x, x))
    inputs = NIRCamInputs(
        pupil_amplitude=jnp.asarray((radius <= 0.5) * 1.0),
        pupil_diameter_m=TEST_DIAMETER_M,
        focal_mask=BandLimitedRoundMask(sigma_per_arcsec=CORE_SIGMA),
        lyot_amplitude=jnp.asarray((radius <= 0.42) * 1.0),
    )
    return nircam_optics(
        inputs,
        band,
        basis,
        n_ote_modes=0,
        n_si_modes=0,
        mask_oversample=2,
        si_tilt_reference_nm=3350.0,
    )


def _place(image, width, start):
    """The point about which an image is balanced under a Gaussian window."""
    rows, columns = np.indices(image.shape)
    at = np.round(start)
    for _ in range(200):
        window = image * np.exp(
            -((columns - at[0]) ** 2 + (rows - at[1]) ** 2) / (2 * width**2)
        )
        found = np.array([(columns * window).sum(), (rows * window).sum()])
        step = 1.5 * (found / window.sum() - at)
        at = at + step
    assert np.abs(step).max() < 1e-6
    return at


def _on_the_pixels(matrix, separation, angle_deg):
    """Columns and rows from the mask to a place on the sky, at this roll."""
    angle, roll = np.radians(angle_deg), np.radians(ROLL_DEG)
    east, north = separation * np.sin(angle), separation * np.cos(angle)
    ideal = [
        -np.cos(roll) * east + np.sin(roll) * north,
        np.sin(roll) * east + np.cos(roll) * north,
    ]
    return np.linalg.solve(matrix, ideal)


def _scene(*planets, sky=True, star=1e4, epoch=None):
    table = [1800.0, 2500.0, 3700.0], [0.0, 90.0, 180.0]
    model = GridPhysicalModel(
        *map(jnp.array, table), jnp.full((len(planets), 3, 3), 1e-3), held="linear"
    )
    separation, angle = np.array(planets).T
    still = dict.fromkeys(("e", "i_rad", "w_rad", "M0_rad"), jnp.zeros(len(planets)))
    return Scene.from_classical(
        FlatStar(star),
        Planet(jnp.ones(len(planets)), model),
        star_mass_Msun=1.0,
        planet_mass_Msun=jnp.zeros(len(planets)),
        dist_pc=10.0,
        a_AU=jnp.array(10.0 * separation),
        W_rad=jnp.array(np.radians(angle)),
        local_zodi=AYOZodi() if sky else None,
        dust_free=not sky,
        **({} if epoch is None else {"epoch": epoch}),
        **still,
    )


def _expected(detector, optic, band, header, scene, pose=None):
    """Electrons of each source in the recorded pixels."""
    rule = BandRule.from_band(band, order=2)
    passed = reference_node_fractions(
        optic.path,
        optic.entrance,
        rule.nodes_nm[:1],
        through="lyot_stop",
        without=("focal_mask",),
    )
    curve = Transmission([band.low_nm, band.high_nm], [1.0, 1.0])
    gain = nircam_zero_point(header, detector, curve, fraction_passed=passed[0])
    instrument = Instrument(optic, "array", rule, gain, pose)
    observatory = Observatory(
        Telescope(25.4), {"array": detector}, {"filter": instrument}
    )
    exposure = Exposure(
        "one",
        target="star",
        instrument="filter",
        start_s=0.0,
        pointing=Pointing(ROLL_DEG),
        plan=FramePlan(100.0, 4),
    )
    charge = expected({"star": scene}, observatory, exposure)[1].charge
    rim = (detector.charge_grid.shape[0] - detector.grid.shape[0]) // 2
    ny, nx = detector.grid.shape
    return np.asarray(charge.data)[:, rim : rim + ny, rim : rim + nx]


@pytest.mark.medium(reason="compiles the camera for an exposure of each of four masks")
@vv.seam("instrumentarium", "coronagraphoto")
@vv.case("image-radiometry", "code-verification", basis="exact-algebra")
@pytest.mark.parametrize("aperture", MASKS)
def test_an_exposure_is_where_the_mask_is(aperture):
    """Fails if the mask, the star or a planet lands off the published place.

    The star on the mask and planets at 1 and 5 arcsec, seen at a roll of 25 degrees,
    are found to 0.01 pixel of the published linear map. Square pixels miss the planet
    at 5 arcsec by up to 0.8 pixel.
    """
    crpix, side, matrix, band = MASKS[aperture]
    assert NIRCAM_MASK_CRPIX[aperture] == crpix
    assert NIRCAM_MASK_BASIS_ARCSEC[aperture] == matrix
    subarray = dataclasses.replace(
        SUB320A335R,
        name=aperture,
        shape=(side, side),
        mask_crpix=crpix,
        pixel_basis_arcsec=matrix,
    )
    pixel = np.sqrt(abs(np.linalg.det(matrix)))
    header = dataclasses.replace(
        NRCALONG_F444W_MASK335R_HEADER, pixar_sr=(pixel * arcsec2rad) ** 2
    )
    axis = np.array(crpix) - 1
    offsets = [_on_the_pixels(matrix, *planet) for planet in PLANETS]
    # From 16 pixels before the mask to 16 past the far planet.
    margin = 16 if side == 320 else 30
    first = np.round(axis).astype(int) - margin
    size = np.ceil(axis + np.max(offsets, axis=0) - first).astype(int) + margin
    column, row = map(int, first)
    nx, ny = map(int, size)
    detector = nircam_detector(
        header,
        subarray,
        origin_yx=(row, column),
        shape=(ny, nx),
        oversample=2,
    )
    optic = _symmetric_optic(band, detector.grid.basis)
    found = _expected(detector, optic, band, header, _scene(*PLANETS, sky=False))
    star, planets = found[:2]

    in_window = axis - first
    width = band.center_nm * 1e-9 / TEST_DIAMETER_M / arcsec2rad / pixel
    np.testing.assert_allclose(
        _place(star, 2 * width, in_window), in_window, rtol=0, atol=0.01
    )
    for offset in offsets:
        place = in_window + offset
        np.testing.assert_allclose(
            _place(planets, width, place), place, rtol=0, atol=0.01
        )


@vv.case("image-radiometry", "code-verification", basis="exact-algebra")
def test_the_sky_is_darkest_where_the_mask_is():
    """Fails if an even sky does not show the mask in the pixel that holds its place."""
    crpix, _, _, band = MASKS["NRCA5_MASK335R"]
    axis = np.array(crpix) - 1
    # The mask is not in the middle of these seven rows of six pixels.
    column, row = map(int, np.round(axis) - (3, 4))
    detector = nircam_detector(
        NRCALONG_F444W_MASK335R_HEADER,
        SUB320A335R,
        origin_yx=(row, column),
        shape=(7, 6),
    )
    optic = _symmetric_optic(band, detector.grid.basis)
    even = jnp.ones((1, *optic.lattice(detector.grid).grid.shape))
    sky = optic.apply(even, jnp.array([band.center_nm]), detector.grid).data
    darkest = np.unravel_index(np.argmin(sky), sky.shape)
    np.testing.assert_array_equal(darkest, (4, 3))


@vv.seam("instrumentarium", "chargedup")
@vv.case("detector-pixel-scale", "code-verification", basis="exact-algebra")
def test_the_light_and_the_noise_keep_their_sums():
    """Fails if the shape of a pixel makes or loses light of a source.

    A round spot has the electrons and the photon variance that it has on square pixels
    of the mean area, to the 1e-6 that the window cuts off. The even sky in a pixel is
    that of its own area: 0.55 percent under the mean area of the calibration for the
    mask 335R.
    """
    header = NRCALONG_F444W_MASK335R_HEADER
    crpix, _, matrix, _ = MASKS["NRCA5_MASK335R"]
    mean = np.sqrt(header.pixar_sr) / arcsec2rad
    column, row = map(int, np.round(np.array(crpix) - 1) - 12)
    detector = nircam_detector(
        header, SUB320A335R, origin_yx=(row, column), shape=(25, 25), oversample=2
    )
    plan, found = FramePlan(100.0, 4), []
    for basis in (matrix, ((mean, 0.0), (0.0, mean))):
        camera = dataclasses.replace(detector, basis_arcsec=basis)
        cells = camera.cells()
        x, y = cells.coordinates()
        spot = 1e4 * jnp.exp(-(x**2 + y**2) / (2 * 0.12**2))
        light, sky = (
            camera.gather(Image(data, 0, cells, (), "density", 4.0)).data
            for data in (spot, jnp.ones(cells.shape))
        )
        photon = camera.variance(light, plan) - camera.variance(0 * light, plan)
        found.append((float(light.sum()), float(photon.sum()), np.asarray(sky)))
    (light, noise, sky), (light_sq, noise_sq, sky_sq) = found
    np.testing.assert_allclose(light, light_sq, rtol=1e-6, atol=0)
    np.testing.assert_allclose(noise, noise_sq, rtol=1e-6, atol=0)
    np.testing.assert_allclose(sky / sky_sq, 0.994492, rtol=0, atol=1e-6)


def _sky(angle_deg):
    """Turn x and y of the camera into east and north. East is left of north."""
    c, s = np.cos(np.radians(angle_deg)), np.sin(np.radians(angle_deg))
    return np.array([[-c, s], [s, c]])


def _numbered(name, matrix):
    return {f"{name}{i + 1}_{j + 1}": matrix[i][j] for i in (0, 1) for j in (0, 1)}


def _fitted(matrix, angle_deg):
    """World coordinates of a file after the pipeline has fitted the distortion."""
    return _numbered("CD", _sky(angle_deg) @ np.asarray(matrix) / 3600)


def _unfitted(matrix, angle_deg):
    """The same before: ``set_telescope_pointing`` writes a rotation and two scales."""
    steps = np.linalg.norm(matrix, axis=0) / 3600
    return _numbered("PC", _sky(angle_deg)) | dict(CDELT1=steps[0], CDELT2=steps[1])


@pytest.mark.parametrize("aperture", MASKS)
def test_the_pixel_of_a_file_is_the_published_one(aperture):
    """Fails if the rotation of a file, or a way to write it, changes the pixel.

    The published matrix comes back to 1e-10, also from the matrix written as PC with
    steps of one degree, and without the entry that is zero. A file whose distortion is
    not fitted gives None, so the published pixel is kept.
    """
    matrix = MASKS[aperture][2]
    for angle in (0.0, 33.0, 201.0, 284.0):
        fitted = _fitted(matrix, angle)
        in_pc = {key.replace("CD", "PC"): value for key, value in fitted.items()}
        for keywords in (fitted, in_pc | dict(CDELT1=1.0, CDELT2=1.0)):
            read = nircam_pixel_basis(keywords)
            np.testing.assert_allclose(read, matrix, rtol=0, atol=1e-10)
        assert nircam_pixel_basis(_unfitted(matrix, angle)) is None
    upright = {key: value for key, value in _fitted(matrix, 0.0).items() if value}
    assert len(upright) == 3
    np.testing.assert_allclose(nircam_pixel_basis(upright), matrix, rtol=0, atol=1e-10)
    with pytest.raises(ValueError, match="singular"):
        nircam_pixel_basis(dict.fromkeys(fitted, 0.0))


@pytest.mark.parametrize(
    "crpix",
    [
        (174.6, 150.2),  # column and row exchanged
        (149.2, 173.6),  # counted from zero
        (150.7, 174.6),  # half a pixel
        (150.2, 174.1),
        (160.5, 160.5),  # the middle of the array
    ],
)
def test_a_wrong_place_is_refused(crpix):
    """Fails if a file may put the mask where the published geometry does not."""
    with pytest.raises(ValueError, match="pixels from the published"):
        nircam_detector(NRCALONG_F444W_MASK335R_HEADER, SUB320A335R, crpix=crpix)


def test_a_wrong_pixel_is_refused():
    """Fails if a square pixel of the mean area passes for the published one."""
    square = ((0.062595, 0.0), (0.0, 0.062595))
    with pytest.raises(ValueError, match="not the published"):
        nircam_detector(
            NRCALONG_F444W_MASK335R_HEADER, SUB320A335R, basis_arcsec=square
        )
    with pytest.raises(ValueError, match="what a pixel"):
        nircam_detector(
            NRCALONG_F444W_MASK335R_HEADER,
            dataclasses.replace(SUB320A335R, pixel_basis_arcsec=None),
        )


def test_the_file_places_the_mask():
    """Fails if a file without CRPIX is read, or one that the detector is not built for.

    A measured place a quarter pixel from the published one builds the detector, and
    the files of that place are then read by it and by no other.
    """
    header, subarray = NRCALONG_F444W_MASK335R_HEADER, SUB320A335R
    published = nircam_detector(header, subarray)
    assert published.axis_xy == pytest.approx((149.2, 173.6))
    moved = (150.38, 174.39)
    detector = nircam_detector(header, subarray, crpix=moved)
    assert detector.axis_xy == pytest.approx((149.38, 173.39))
    _check_place(dict(CRPIX1=moved[0], CRPIX2=moved[1]), detector)
    with pytest.raises(ValueError, match="no CRPIX1 and CRPIX2"):
        _check_place({}, detector)
    for wrong in ((150.2, 174.6), (174.39, 150.38), (149.38, 173.39)):
        with pytest.raises(ValueError, match="build it with crpix"):
            _check_place(dict(CRPIX1=wrong[0], CRPIX2=wrong[1]), detector)
    with pytest.raises(ValueError, match="nothing says where the mask is"):
        nircam_detector(header, dataclasses.replace(subarray, mask_crpix=None))


def test_a_file_has_the_pixels_and_the_roll_of_its_header():
    """Fails if a file is refused at some roll, or read after it was turned or mirrored.

    Files as the pipeline writes them are read before and after the distortion is
    fitted, at rolls that mix the two axes. One that another tool has turned by a
    degree, or mirrored, keeps ROLL_REF and VPARITY and would put a planet elsewhere.
    """
    matrix = np.array(MASKS["NRCA5_MASK335R"][2])
    detector = nircam_detector(NRCALONG_F444W_MASK335R_HEADER, SUB320A335R)

    def check(keywords, roll_deg):
        place = dict(CRPIX1=150.2, CRPIX2=174.6, ROLL_REF=roll_deg, V3I_YANG=0.08)
        _check_place(place | keywords, detector)

    for roll in (1.0, 45.0, 133.0, 284.0, 359.9):
        for write in (_fitted, _unfitted):
            check(write(matrix, roll + 0.08), roll)
            for turn in (-1.0, 1.0, 180.0):
                with pytest.raises(ValueError, match="it was rotated"):
                    check(write(matrix, roll + turn), roll)
    for mirror in (np.diag([-1.0, 1.0]), np.diag([1.0, -1.0])):
        with pytest.raises(ValueError, match="right of north"):
            check(_fitted(matrix @ mirror, 25.08), 25.0)
    square, sheared_wrongly = np.eye(2) * 0.062595, matrix * [[1, 1], [-1, 1]]
    for wrong in (square, sheared_wrongly):
        with pytest.raises(ValueError, match="a pixel of the file"):
            check(_fitted(wrong, 71.08), 71.0)


@pytest.mark.medium(reason="compiles the camera for two exposures of a star and planet")
@vv.seam("instrumentarium", "coronagraphoto")
@vv.case("image-radiometry", "code-verification", basis="floating-point")
def test_a_filter_moves_the_image_and_not_the_star_on_the_mask():
    """Fails if the shift of a filter has another sign, axis, unit or a pointing in it.

    The table of spaceKLIP adds (0.177, -0.205) pixels for F444W to CRPIX, in columns
    and rows. With that pose the star and a planet have the electrons of a detector
    whose axis is put there by hand, in every pixel, so both move by the shift and the
    light that leaks past the mask is that of a star on it.
    """
    shift = np.array([0.177, -0.205])
    header, (crpix, _, _, band) = (
        NRCALONG_F444W_MASK335R_HEADER,
        MASKS["NRCA5_MASK335R"],
    )
    column, row = map(int, np.round(np.array(crpix) - 1) - 14)
    detector = nircam_detector(
        header, SUB320A335R, origin_yx=(row, column), shape=(29, 29), oversample=2
    )
    by_hand = dataclasses.replace(detector, axis_xy=np.array(crpix) - 1 + shift)
    optic = _symmetric_optic(band, detector.grid.basis)
    pose = nircam_filter_pose("F444W", SUB320A335R)
    rest = optic, band, header, _scene((0.6, 40.0), sky=False)
    moved = _expected(detector, *rest, pose)[:2]
    wanted = _expected(by_hand, *rest, Pose([0.0, 0.0]))[:2]
    for image, target in zip(moved, wanted, strict=True):
        atol = float(ulps(256, target.max()))
        np.testing.assert_allclose(image, target, rtol=0, atol=atol)


def test_a_filter_of_the_other_channel_is_refused():
    """Fails if a shift of the short channel is used on the long one, or a name lost."""
    short = dataclasses.replace(SUB320A335R, detector="NRCA2")
    np.testing.assert_array_equal(
        nircam_filter_pose("F210M", short).shift_arcsec, [0.0, 0.0]
    )
    for name, subarray in (("F200W", SUB320A335R), ("F444W", short), ("F444", short)):
        with pytest.raises(ValueError, match="no shift is known"):
            nircam_filter_pose(name, subarray)


def test_the_diffusion_width_has_room():
    """Fails if a fit cannot raise the width by half, or the light is not spread by it.

    The variance of a round spot in pixels is its own, that of the pixel box, 1/12, and
    that of the diffusion, the same in columns and rows although a pixel is not square.
    """
    header = NRCALONG_F444W_MASK335R_HEADER
    detector = nircam_detector(
        header, SUB320A335R, origin_yx=(161, 137), shape=(25, 25), oversample=2
    )
    width_um = 1.5 * header.diffusion_sigma_um
    detector = eqx.tree_at(
        lambda d: d.hardware.response.diffusion_sigma_um,
        detector,
        jnp.asarray(width_um),
    )
    cells = detector.cells()
    x, y = cells.coordinates()
    spot = Image(jnp.exp(-(x**2 + y**2) / (2 * 0.1**2)), 0, cells, (), "density", 4.0)
    light = np.asarray(eqx.filter_jit(detector.gather)(spot).data)
    share, at = light / light.sum(), np.indices(light.shape)[::-1]
    away = at - np.sum(share * at, axis=(1, 2), keepdims=True)
    found = np.einsum("yx,iyx,jyx->ij", share, away, away)
    inverse = np.linalg.inv(MASKS["NRCA5_MASK335R"][2])
    wanted = 0.1**2 * inverse @ inverse.T
    wanted += np.eye(2) * (1 / 12 + (width_um / header.pixel_pitch_um) ** 2)
    np.testing.assert_allclose(found, wanted, rtol=0, atol=1e-5)


def test_the_caller_gives_the_room_for_diffusion():
    """Fails if a fit cannot take the width beyond half more when it was asked to."""
    header = NRCALONG_F444W_MASK335R_HEADER
    window = dict(origin_yx=(161, 137), shape=(9, 9))
    wide = 3 * header.diffusion_sigma_um
    detector = nircam_detector(
        header, SUB320A335R, max_diffusion_sigma_um=wide, **window
    )
    usual = nircam_detector(header, SUB320A335R, **window)
    assert detector.margin_px > usual.margin_px
    for camera, refused in ((detector, False), (usual, True)):
        moved = eqx.tree_at(
            lambda d: d.hardware.response.diffusion_sigma_um,
            camera,
            jnp.asarray(wide),
        )
        cells = moved.cells()
        spot = Image(jnp.ones(cells.shape), 0, cells, (), "density", 4.0)
        if refused:
            with pytest.raises(Exception, match="max_sigma_um"):
                eqx.filter_jit(moved.gather)(spot)
        else:
            assert np.isfinite(eqx.filter_jit(moved.gather)(spot).data).all()


@pytest.mark.medium(reason="builds the older model of the observation and its images")
@vv.seam("instrumentarium", "chargedup")
@vv.case("airy-fraunhofer", "code-verification", basis="floating-point")
def test_the_older_reader_agrees_pixel_by_pixel():
    """Fails if the two readers of one header place the mask differently.

    The older model takes a crop whose center the caller sets from CRPIX. The detector
    here takes CRPIX itself. A star on the mask and one beside it agree in every pixel
    to 256 ULPs of each peak.
    """
    header = dict(CRPIX1=150.38, CRPIX2=174.39)
    row, column, side = 163, 139, 21
    detector = nircam_detector(
        NRCALONG_F444W_MASK335R_HEADER,
        SUB320A335R,
        crpix=(header["CRPIX1"], header["CRPIX2"]),
        origin_yx=(row, column),
        shape=(side, side),
        oversample=2,
    )
    basis = detector.grid.basis
    theirs = PixelGrid(
        (side, side),
        header["CRPIX1"] - 1 - column,
        header["CRPIX2"] - 1 - row,
        basis,
        "arcsec",
    )
    assert detector.grid.same_registration(theirs)

    built = nircam_instrument(
        _channel(),
        BAND,
        header=NRCALONG_F444W_MASK335R_HEADER,
        lyot_amplitude=np.asarray(_channel().lyot_amplitude),
        sampling=MaskSampling(2),
        throughput=RESPONSE,
        basis_arcsec=basis,
        detector_shape=(24, 24),
        si_map=(SI_NM, _si_maps()),
        order=3,
        si_tilt_reference_nm=3350.0,
    )
    optic = nircam_optics(
        _channel(),
        BAND,
        basis,
        si_map=(SI_NM, _si_maps()),
        response=Transmission(*RESPONSE),
        mask_oversample=2,
        si_tilt_reference_nm=3350.0,
    )
    keyed, nodes = built.optics, built.quadrature.nodes_nm[0]
    margin = detector.margin_px
    cells = theirs.refined(2, margin)
    places = jnp.array([[0.0, 0.0], [0.35, -0.2]])
    old = keyed.node_fractions(
        nodes_nm=nodes,
        offsets_arcsec=places,
        registration_arcsec=jnp.zeros(2),
        grid=theirs,
        margin_px=margin,
        opd_nm=built.baseline_opd_nm,
        si_coeffs=jnp.zeros(keyed.n_si_coeffs),
        si_drift_coeffs=jnp.zeros(0),
        state=keyed.nominal_state(),
    ).data / cells.cell_area("grid")
    ours = detector.grid.refined(2, margin)
    new = _images(optic, places, nodes, ours, pose=Pose([0.0, 0.0])).data
    for image, target in zip(new, np.asarray(old), strict=True):
        atol = float(ulps(256, target.max()))
        np.testing.assert_allclose(image, target, rtol=0, atol=atol)
