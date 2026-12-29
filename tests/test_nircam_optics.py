"""``nircam_optics``: the relay of NIRCam as a live optic."""

import dataclasses
import functools
import inspect
import math

import equinox as eqx
import ineedvalidation as vv
import jax
import jax.numpy as jnp
import numpy as np
import pytest
import scipy.linalg
from coronagraphoto.exposure import Exposure
from coronagraphoto.observation import expected
from coronagraphoto.observatory import Instrument, Observatory, Telescope
from hwoutils.constants import deg2rad, rad2deg
from hwoutils.conversions import jy_to_photons_per_nm_per_m2
from hwoutils.planck import planck_photon_radiance
from hwoutils.testing import ulps
from nircam_prescription import (
    CORE_SIGMA,
    DIAMETER_M,
    NPUP,
    SCALE,
    _inputs,
    _lyot,
    _si_cube,
)
from nircam_sum import image_per_arcsec2
from optixstuff import Arc, FramePlan, Outline, Pointing
from optixstuff.grids import PixelGrid
from optixstuff.light import BandRule, Pose, Wavefront
from optixstuff.spectral import Band, Transmission
from optixstuff.testing_optics import check_optics
from physicaloptix import remainder_bound, zernike_basis
from physicaloptix.core import Field, PlaneKind
from physicaloptix.elements import (
    BandLimitedRoundMask,
    ModeBasis,
    SampledOptic,
    SampledPhaseScreen,
)
from physicaloptix.path import reference_node_fractions
from physicaloptix.sources import PointSource
from physicaloptix.transforms import AffineFraunhofer
from skyscapes.physical_model import GridPhysicalModel
from skyscapes.scene import FlatStar, Planet, Scene

from instrumentarium import (
    NRCALONG_F444W_MASK335R_HEADER,
    SUB320A335R,
    NIRCamInputs,
)
from instrumentarium.nircam import mask_region
from instrumentarium.nircam_frames import nircam_detector, nircam_zero_point
from instrumentarium.nircam_optics import (
    lyot_outline,
    mirror_outline,
    nircam_optics,
)
from instrumentarium.nircam_readout import (
    NIRCAM_MASK_BASIS_ARCSEC,
    NIRCAM_MASK_V3_IDL_Y_ANGLE_DEG,
)

pytestmark = pytest.mark.float64_only(reason="sampled light requires double precision")

BAND = Band(3000.0, 3600.0)
# Width of lambda/D at the blue edge, in arcsec.
LOD = float(np.degrees(BAND.low_nm * 1e-9 / DIAMETER_M) * 3600)
# A detector rolled by 0.3 rad, with a shear and unequal pixels.
ROLLED = tuple(
    map(
        tuple,
        SCALE
        * np.array([[math.cos(0.3), -math.sin(0.3)], [math.sin(0.3), math.cos(0.3)]])
        @ np.array([[1.0, 0.02], [0.0, 0.97]]),
    )
)
SQUARE = ((SCALE, 0.0), (0.0, SCALE))
RESPONSE = ((2900.0, 3700.0), (0.7, 0.4))
# A path that bends inside the band, at 3200 nm.
SI_NM = (2900.0, 3200.0, 3700.0)
AT = jnp.array([[0.0, 0.0], [0.35, -0.2], [-0.4, 0.3]])


def _si_maps():
    first, second = np.asarray(_si_cube())
    return np.stack([first, second, 0.5 * first])


def _channel():
    """The synthetic prescription, with a stop that no reflection leaves as it is."""
    stop = _lyot()
    stop[22:26, 9:13] = 0.0
    return dataclasses.replace(_inputs(), lyot_amplitude=jnp.asarray(stop))


@functools.cache
def _optic(basis=SQUARE):
    return nircam_optics(
        _channel(),
        BAND,
        basis,
        si_map=(SI_NM, _si_maps()),
        response=Transmission(*RESPONSE),
        mask_oversample=2,
        si_tilt_reference_nm=3350.0,
    )


def _si_coeffs(optic):
    return optic.path.stage("si_modes").basis.coeffs


def _stop_shift(optic):
    return optic.path.stage("lyot_stop").placement.shift_m


def _images(optic, places, nodes, grid, wavefront=None, pose=None):
    @eqx.filter_jit
    def read(optic, places, nodes, wavefront, pose):
        def one(at):
            return optic.columns(at, None, nodes, grid, wavefront, pose)

        return jax.vmap(one)(places)

    return read(optic, places, jnp.asarray(nodes), wavefront, pose)


@vv.case("airy-fraunhofer", "code-verification", basis="floating-point")
def test_images_equal_one_sum_per_wavelength():
    """Fails if a frame, a sign, the mask, the stop or the color of a surface changes.

    ``nircam_sum`` writes the relay out as Fourier sums at one wavelength, with the
    mask and the lambda/D scale of that wavelength. The mask is off the axis of the
    pupil and has a square above it. The star, two planets and both wavefronts agree at
    three wavelengths to 256 ULPs of each peak, and so does the light that the stop
    passes. The stop is the raster, and the maps are taken without the tilt of the
    wedge.
    """
    center, box = (0.07, -0.05), (0.1, 0.5, 0.2, None, 0.3)
    mask = BandLimitedRoundMask(
        sigma_per_arcsec=CORE_SIGMA,
        center_arcsec=center,
        regions=(mask_region(*box),),
    )
    channel = dataclasses.replace(_channel(), focal_mask=mask)
    optic = nircam_optics(
        channel,
        BAND,
        SQUARE,
        si_map=(SI_NM, _si_maps()),
        mask_oversample=2,
        si_tilt_reference_nm=None,
    )
    rng = np.random.default_rng(0)
    ote, si = 10 * rng.normal(size=8), 8 * rng.normal(size=8)
    raster = SampledOptic(channel.lyot_amplitude, optic.entrance.grid, PlaneKind.PUPIL)
    moved = eqx.tree_at(
        lambda o: (o.path.stage("lyot_stop"), _si_coeffs(o)),
        optic,
        (raster, jnp.asarray(si)),
    )
    # The telescope's modes are held as the detector sees them, mirrored in y.
    ote_nm = np.tensordot(ote, np.asarray(optic.modes.B)[:, ::-1], axes=1)
    si_nm = np.tensordot(si, np.asarray(optic.path.stage("si_modes").basis.B), axes=1)
    grid = PixelGrid.regular((42, 42), SCALE / 2, "arcsec")
    nodes = (3000.0, 3300.0, 3600.0)
    images = _images(moved, AT, nodes, grid, Wavefront(optic.modes.names, ote))
    assert not np.any(images.status)
    columns = _si_maps().reshape(len(SI_NM), -1).T
    for k, nm in enumerate(nodes):
        surface = np.stack([np.interp(nm, SI_NM, column) for column in columns])
        for image, place in zip(images.data, np.asarray(AT), strict=True):
            target = image_per_arcsec2(
                np.asarray(channel.pupil_amplitude),
                DIAMETER_M,
                nm,
                place,
                SCALE / 2,
                42,
                ote_opd_nm=np.asarray(channel.ote_opd_nm) + ote_nm,
                mask_sigma_per_arcsec=CORE_SIGMA,
                mask_center_arcsec=center,
                mask_regions=(box,),
                mask_oversample=2,
                lyot=np.asarray(channel.lyot_amplitude),
                support=np.asarray(channel.si_support),
                si_opd_nm=surface.reshape(NPUP, NPUP) + si_nm,
            )
            atol = float(ulps(256, target.max()))
            np.testing.assert_allclose(image[k], target, rtol=0, atol=atol)

    # What a zero point needs: the light that the stop passes without the mask.
    passed = reference_node_fractions(
        moved.path,
        moved.entrance,
        nodes,
        through="si_support",
        without=("focal_mask",),
    )
    amplitude = np.asarray(channel.pupil_amplitude)
    behind = amplitude[::-1] * np.asarray(channel.lyot_amplitude * channel.si_support)
    share = np.sum(behind**2) / np.sum(amplitude**2)
    np.testing.assert_allclose(passed, share, rtol=float(ulps(64, 1.0)), atol=0)


@vv.case("lyot-coronagraph", "code-verification", basis="mutation")
def test_a_pointing_moves_the_star_on_the_mask():
    """Fails if the sign of a pointing turns, in the image or on the mask.

    The mask has a square of amplitude 0.3 in x from 0.1 to 0.5 and y above 0.2 arcsec,
    and the occulter ends at 0.6 arcsec. A star at (0.3, 0.8) loses 91 percent of its
    light there, and one at each of the mirrored places loses little. The square is four
    lambda/D wide, so a tenth of the light is allowed to leave it. Each image peaks
    where the star is, to one sample.
    """
    optic = _optic()
    grid = PixelGrid.regular((61, 61), SCALE / 2, "arcsec")
    signs = jnp.array([[1.0, 1.0], [-1.0, 1.0], [1.0, -1.0], [-1.0, -1.0]])
    places = signs * jnp.array([0.3, 0.8])
    images = _images(optic, places, [3000.0], grid).data[:, 0]
    light = images.sum(axis=(1, 2))
    np.testing.assert_allclose(light[0] / light[1:], 0.3**2, rtol=0, atol=0.1)
    assert light[0] < 0.2 * light[1:].min()
    x, y = (np.asarray(axis).ravel() for axis in grid.coordinates())
    for image, place in zip(images, places, strict=True):
        peak = int(jnp.argmax(image))
        assert np.hypot(x[peak] - place[0], y[peak] - place[1]) < SCALE / math.sqrt(2)


@vv.case("lyot-coronagraph", "code-verification", basis="exact-algebra")
def test_a_pose_moves_the_image_and_not_the_star():
    """Fails if the sign of a detector shift turns, or if it moves the star on the mask.

    A shift by three columns and minus two rows gives the same samples three columns
    and minus two rows further on. A pointing of the same size changes the star's leak
    by many times that, and a planet's image by little. Sums round at 64 ULPs.
    """
    optic = _optic()
    step = SCALE / 2
    grid = PixelGrid.regular((41, 41), step, "arcsec")
    move = step * jnp.array([3.0, -2.0])
    places = jnp.array([[0.0, 0.0], [-0.3, -0.75]])
    still = _images(optic, places, [3300.0], grid).data[:, 0]
    shifted = _images(optic, places, [3300.0], grid, pose=Pose(move)).data[:, 0]
    pointed = _images(optic, places + move, [3300.0], grid).data[:, 0]
    np.testing.assert_allclose(
        shifted[:, :-2, 3:],
        still[:, 2:, :-3],
        rtol=0,
        atol=float(ulps(64, still.max())),
    )
    apart = np.abs(pointed - shifted).max(axis=(1, 2)) / shifted.max(axis=(1, 2))
    assert apart[0] > 0.5
    assert apart[1] < 0.05


@vv.case("airy-fraunhofer", "code-verification", basis="floating-point")
def test_a_tilt_counts_by_the_side_of_the_mask():
    """Fails if a tilt turns its sign, or acts on the wrong side of the mask.

    In front of the mask a tilt is a pointing, behind it a shift of the detector. A path
    of ``diameter * angle`` across the pupil is that angle, whatever the wavelength. The
    telescope's modes have the signs of the detector, and its measured path the frame
    of V2 and V3, in which a path that rises along V3 moves the image toward -y. The
    detector is rolled, and the tilts are those of its axes. Allow 256 ULPs.
    """
    optic = _optic(ROLLED)
    pupil = optic.entrance.grid
    x, y = pupil.coordinates()
    names = ("tilt_x", "tilt_y")
    optic = dataclasses.replace(
        optic, modes=ModeBasis(jnp.stack([x, y]), jnp.zeros(2), names=names)
    )
    grid = PixelGrid((25, 25), 12, 12, ROLLED, "arcsec").refined(2)
    clocked = jnp.array([0.09, -0.06])
    c, s = math.cos(optic.clock_rad), math.sin(optic.clock_rad)
    move = jnp.array([[c, -s], [s, c]]) @ clocked
    size_nm = jnp.radians(clocked / 3600) * DIAMETER_M * 1e9
    nodes, place = [3000.0, 3500.0], jnp.array([[0.1, -0.2]])

    def read(optic, at=place, wavefront=None, pose=None):
        return _images(optic, at, nodes, grid, wavefront, pose).data

    pointed = read(optic, place + move)
    shifted = read(optic, pose=Pose(move))
    front = read(optic, wavefront=Wavefront(names, size_nm))
    measured = eqx.tree_at(
        lambda o: o.path.stage("ote_opd").opd_nm,
        optic,
        replace_fn=lambda opd: opd + size_nm[0] * x - size_nm[1] * y,
    )
    behind = eqx.tree_at(
        lambda o: o.path.stage("si_opd").opd_nm,
        optic,
        replace_fn=lambda opd: opd + size_nm[0] * x + size_nm[1] * y,
    )
    atol = float(ulps(256, 1 / LOD**2))
    for image, target in (
        (front, pointed),
        (read(measured), pointed),
        (read(behind), shifted),
    ):
        np.testing.assert_allclose(image, target, rtol=0, atol=atol)
    assert np.abs(pointed - shifted).max() > 0.1 * pointed.max()


@vv.case("airy-fraunhofer", "code-verification", basis="exact-algebra")
def test_a_wavefront_reaches_the_instrument_modes():
    """Fails if a wavefront misses a named mode behind the mask, or replaces it."""
    optic = eqx.tree_at(_si_coeffs, _optic(), jnp.arange(8.0))
    held = eqx.tree_at(_si_coeffs, _optic(), jnp.arange(8.0).at[1].add(20.0))
    grid = PixelGrid.regular((21, 21), SCALE / 2, "arcsec")
    image = _images(optic, AT, [3300.0], grid, Wavefront(("si_z5",), [20.0])).data
    expected = _images(held, AT, [3300.0], grid).data
    np.testing.assert_allclose(
        image, expected, rtol=0, atol=float(ulps(64, expected.max()))
    )


@vv.case("lyot-coronagraph", "solution-verification", basis="spike")
def test_what_a_roll_pair_tells_apart():
    """Fails if a pointing and a shift do the same to the star, or differ on a planet.

    Two exposures at rolls of -5 and 5 degrees hold a star of 1e7 photons and a planet
    at 0.9 arcsec with a thousandth of it, over noise of 3 photons rms per sample. Each
    has its own pointing and its own shift. The errors follow from the slopes of the
    optic, for photon noise.

    On the planet the slopes of the two are alike to 2e-6, and on the star to 0.04. With
    a known image of the star every one of them is found to 0.6 mas or better. With an
    image that is unknown and shared by the two, a pixel holds only the difference of
    the exposures. The change of the pointing between the rolls and the change of the
    shift are still found apart, as well as before. A pointing and a shift that both
    rolls share are not: the planet gives their sum to 21 mas, and their difference is
    open (1.7 arcsec).
    """
    optic = _optic()
    grid = PixelGrid.regular((61, 61), SCALE / 2, "arcsec")
    nodes, area = jnp.array([3300.0]), grid.cell_area("grid")
    counts = jnp.array([1e7, 1e4]) * area
    rolls = jnp.radians(jnp.array([-5.0, 5.0]))
    turn = jnp.stack(
        [
            jnp.stack([jnp.cos(rolls), -jnp.sin(rolls)], axis=-1),
            jnp.stack([jnp.sin(rolls), jnp.cos(rolls)], axis=-1),
        ],
        axis=-2,
    )

    def sources(z):
        """Images of star and planet for two pointings, two shifts, a place, a flux."""
        pointing, shift, planet = z[:4].reshape(2, 2), z[4:8].reshape(2, 2), z[8:10]

        def exposure(turn, pointing, shift):
            at = jnp.stack([pointing, pointing + turn @ (planet + jnp.array([0.9, 0]))])
            read = lambda p: optic.columns(p, None, nodes, grid, None, Pose(shift))  # noqa: E731
            return jax.vmap(read)(at).data[:, 0]

        images = jax.vmap(exposure)(turn, pointing, shift)
        return images * (counts * jnp.array([1.0, 1 + z[10]]))[None, :, None, None]

    zero = jnp.zeros(11)
    images = np.asarray(eqx.filter_jit(sources)(zero)).reshape(2, 2, -1)
    slopes = np.asarray(eqx.filter_jit(jax.jacfwd(sources))(zero)).reshape(2, 2, -1, 11)
    variance = images.sum(axis=1) + 9.0

    def alike(source):
        one, other = slopes[0, source, :, 0], slopes[0, source, :, 4]
        return one @ other / np.linalg.norm(one) / np.linalg.norm(other)

    assert alike(1) > 0.9999
    assert alike(0) < 0.97

    total = slopes.sum(axis=1)
    known = sum(total[k].T @ (total[k] / variance[k][:, None]) for k in range(2))
    change = total[0] - total[1]
    shared = change.T @ (change / variance.sum(axis=0)[:, None])

    def sigma(information, direction):
        """Error in mas along a direction of the pointings and shifts in x."""
        values, vectors = np.linalg.eigh(information)
        # A direction that the data leave open has no error, up to roundoff.
        values = np.maximum(values, 1e-14 * values.max())
        full = np.zeros(11)
        full[[0, 2, 4, 6]] = direction
        return 1e3 * np.linalg.norm(vectors.T @ full / np.sqrt(values))

    changed = {"pointing": (1, -1, 0, 0), "shift": (0, 0, 1, -1)}
    common = {"sum": (0.5, 0.5, 0.5, 0.5), "difference": (0.5, 0.5, -0.5, -0.5)}
    errors = {
        name: (sigma(known, way), sigma(shared, way))
        for name, way in (changed | common).items()
    }
    for name, (with_known, with_shared) in errors.items():
        assert with_known < 1, name
        if name in changed:
            assert with_shared < 1.1 * with_known, name
    assert errors["sum"][1] < 30
    assert errors["difference"][1] > 50 * errors["sum"][1]


@pytest.mark.medium(reason="forward and reverse products of everything a fit moves")
@vv.case("linearization", "code-verification", basis="spike")
def test_slopes():
    """Fails if something a fit moves has no slope, or a wrong one.

    Each parameter is compared with a central difference on its own, with a step of
    1e-5 in scaled values. The reverse product is the transpose of the forward one.
    The stop comes from a raster of zeros and ones, so its edges lie on the sides of the
    samples, where the slope to the right is not that to the left. The one that is asked
    for is their mean, and a central difference reaches it in proportion to its step.
    """
    optic = _optic(ROLLED)
    grid = PixelGrid((9, 9), 4.2, 3.7, ROLLED, "arcsec").refined(2)
    rng = np.random.default_rng(0)
    pattern = jnp.asarray(rng.normal(size=(NPUP, NPUP)))
    ote, si = jnp.asarray(rng.normal(size=(2, 8)))
    names = (
        "pointing x, pointing y, shift x, shift y, stop x, stop y, telescope modes, "
        "telescope map, instrument modes, instrument map, square, spread"
    ).split(", ")

    def leaves(o):
        square = o.path.stage("focal_mask").profile.regions[0]
        surface = o.path.stage("si_opd").opd_nm
        ote_opd = o.path.stage("ote_opd").opd_nm
        return _stop_shift(o), _si_coeffs(o), ote_opd, surface, square.amplitude

    def image(z):
        stop, modes, ote_opd, surface, amplitude = leaves(optic)
        trial = eqx.tree_at(
            leaves,
            optic,
            (
                stop + 0.1 * z[4:6],
                modes + 100 * z[8] * si,
                ote_opd + 100 * z[7] * pattern,
                surface + 100 * z[9] * pattern,
                amplitude + z[10],
            ),
        )
        wave = Wavefront(
            optic.modes.names, 100 * z[6] * ote, (30 + 100 * z[11]) * si[:, None]
        )
        place = jnp.array([0.21, 0.35]) + LOD * z[:2]
        pose = Pose(LOD * z[2:4])
        return trial.columns(place, None, jnp.array([3100.0]), grid, wave, pose).data[0]

    evaluate = eqx.filter_jit(image)
    zero, step = jnp.zeros(len(names)), 1e-5
    slopes = jnp.moveaxis(eqx.filter_jit(jax.jacfwd(image))(zero), -1, 0)
    for name, slope, way in zip(names, slopes, step * jnp.eye(len(names)), strict=True):
        difference = (evaluate(way) - evaluate(-way)) / (2 * step)
        error = jnp.linalg.norm(slope - difference) / jnp.linalg.norm(difference)
        assert error < 1e-6, f"{name}: {error}"
    weights = jnp.asarray(rng.normal(size=grid.shape))
    back = eqx.filter_jit(lambda z: jax.vjp(image, z)[1](weights)[0])(zero)
    expected = jnp.tensordot(slopes, weights, axes=2)
    atol = float(ulps(1024, jnp.abs(expected).max()))
    np.testing.assert_allclose(back, expected, rtol=0, atol=atol)


@pytest.mark.slow(reason="the shared contract compiles all reads and their derivatives")
@pytest.mark.parametrize("basis", (SQUARE, ROLLED), ids=("square", "rolled"))
@vv.seam("instrumentarium", "optixstuff")
@vv.case("lyot-coronagraph", "code-verification", basis="spike")
def test_contract_of_an_optic(basis):
    """Fails if NIRCam breaks the contract that every optic keeps.

    A tilt joins the telescope modes, to show their sign and scale. The share of light
    that passes comes from the pupil alone. The struts and the surfaces scatter light
    widely, so a fifth of the source may miss the grid. Behind this mask the cells of a
    32-sample pupil miss a tenth of an even sky, which ``uniform`` has.
    """
    optic = _optic(basis)
    x, _ = optic.entrance.grid.coordinates()
    own = optic.modes
    modes = ModeBasis(
        jnp.concatenate([own.B, 4 * x[None]]),
        jnp.linspace(-3.0, 4.0, own.n_modes + 1),
        names=(*own.names, "tilt"),
    )
    # The contract draws disks, and these optics take a small star as one point.
    optic = dataclasses.replace(optic, modes=modes, point_star_arcsec=None)
    step = 0.45 * LOD / SCALE
    scaled = tuple(tuple(step * v for v in row) for row in basis)
    grid = PixelGrid((25, 25), 12.3, 11.6, scaled, "arcsec")
    rule = BandRule.from_band(BAND, order=2)
    at = jnp.array([3.75, -1.55]) * LOD
    science = AffineFraunhofer(optic.entrance.grid, grid, DIAMETER_M)
    source = PointSource(science.to_clocked(at) * jnp.array([1.0, -1.0]))
    power = []
    for nm in rule.nodes_nm:
        field = source.entrance_field(optic.entrance, nm, DIAMETER_M)
        # The path has the frame of V2 and V3 in front of the reflection.
        opd = SampledPhaseScreen(modes.opd()[::-1], field.grid)
        out, _ = optic.path.at_wavelength(nm).propagate(opd.at_wavelength(nm)(field))
        power.append(out.energy() / field.energy())
    clock, reach = optic.clock_rad, optic.reach_arcsec
    pose = Pose(jnp.array([0.5, -0.3]) * LOD)
    edge = clock + 3 * np.pi / 4
    corner = jnp.array(grid.pixel_to_unit(0, 24)) - pose.shift_arcsec
    rng = np.random.default_rng(0)
    check_optics(
        optic,
        grid,
        rule,
        offset_arcsec=at,
        edge_arcsec=reach * jnp.array([np.cos(edge), np.sin(edge)]),
        beyond_arcsec=corner * (1.01 * reach / jnp.linalg.norm(corner)),
        refused_nm=BAND.high_nm + 1,
        throughput=power,
        diameter_arcsec=0.1 * LOD,
        wavefront=Wavefront(
            modes.names, 5 * rng.normal(size=9), 0.5 * rng.normal(size=(9, 1))
        ),
        pose=pose,
        tilt=("tilt", 4 * LOD / BAND.low_nm * np.array([np.cos(clock), np.sin(clock)])),
        spilled=0.2,
        sky_rtol=0.15,
    )


@pytest.mark.medium(reason="compiles the camera with a star and a planet")
@vv.seam("instrumentarium", "coronagraphoto")
@vv.case("image-radiometry", "code-verification", basis="spike")
def test_the_common_camera_reads_it():
    """Fails if the camera of every other design cannot read NIRCam, or loses light.

    A planet at 0.5 arcsec has a thousandth of its star. Its electrons are its photons
    times the calibrated area and the share of light that the optic puts on the charge
    grid, summed over samples of half a pixel. What diffuses over the edge of the grid
    is a share of 1e-4. A pose of one pixel moves the star by one column, and a pointing
    of one pixel makes another image of it. The star is drawn as one point: one of 5 mas
    is refused, and so is a fit of the diameter.
    """
    detector = nircam_detector(
        NRCALONG_F444W_MASK335R_HEADER,
        SUB320A335R,
        origin_yx=(162, 137),  # the mask of 335R in the middle
        shape=(25, 25),
        oversample=2,
    )
    optic, rule = _optic(detector.grid.basis), BandRule.from_band(BAND, order=2)
    curve = Transmission([BAND.low_nm, BAND.high_nm], [0.7, 0.4])
    gain = nircam_zero_point(
        NRCALONG_F444W_MASK335R_HEADER,
        detector,
        curve,
        stop_at_calibration=optic.path.stage("lyot_stop").placement,
    )
    flux, contrast, plan = 1e4, 1e-3, FramePlan(100.0, 4)
    table = [2900.0, 3200.0, 3500.0, 3700.0], [0.0, 90.0, 180.0]
    model = GridPhysicalModel(
        *map(jnp.array, table), jnp.full((1, 4, 3), contrast), held="linear"
    )
    still = dict.fromkeys(("e", "i_rad", "W_rad", "w_rad", "M0_rad"), 0.0)
    scene = Scene.from_classical(
        FlatStar(flux),
        Planet(jnp.ones(1), model),
        star_mass_Msun=1.0,
        planet_mass_Msun=0.0,
        dist_pc=10.0,
        a_AU=jnp.array([5.0]),
        dust_free=True,
        **still,
    )
    # One column of pixels in arcsec; it leans, because a pixel is no square.
    column = np.array(detector.grid.basis)[:, 0]

    def look(offset=(0.0, 0.0), shift=(0.0, 0.0), scene=scene):
        instrument = Instrument(optic, "long wave", rule, gain, Pose(list(shift)))
        observatory = Observatory(
            Telescope(25.4), {"long wave": detector}, {"F335M": instrument}
        )
        exposure = Exposure(
            "one",
            target="star",
            instrument="F335M",
            start_s=0.0,
            pointing=Pointing(0.0, [1e3 * v for v in offset]),
            plan=plan,
        )
        return expected({"star": scene}, observatory, exposure)[1].charge

    charge = look()
    star, planet = np.asarray(charge.data)[:2]
    north = jnp.array([0.0, 0.5])
    fine = charge.grid.refined(2)
    light = _images(optic, north[None], rule.nodes_nm, fine).data[0]
    share = light.sum(axis=(1, 2)) * fine.cell_area("grid")
    per_node = share * gain.electrons_per_photon_m2(rule, optic) * rule.weights_nm
    electrons = float(per_node.sum()) * flux * contrast * plan.live_time_s
    np.testing.assert_allclose(planet.sum(), electrons, rtol=5e-4)

    shifted = np.asarray(look(shift=column).data)[0]
    pointed = np.asarray(look(offset=column).data)[0]
    np.testing.assert_allclose(
        shifted[:, 1:], star[:, :-1], rtol=0, atol=1e-8 * star.max()
    )
    assert np.abs(pointed - shifted).max() > star.max()

    def leak(diameter_arcsec):
        star = FlatStar(flux, diameter_arcsec)
        wide = eqx.tree_at(lambda s: s.star, scene, star)
        return look(scene=wide).data[0].sum()

    np.testing.assert_allclose(leak(1e-3), star.sum(), rtol=1e-12)
    with pytest.raises(RuntimeError, match="up to 1 mas"):
        leak(5e-3)
    with pytest.raises(ValueError, match="as one point"):
        jax.grad(leak)(1e-3)


@vv.seam("instrumentarium", "coronagraphoto")
@vv.case("image-radiometry", "code-verification", basis="exact-algebra")
def test_the_standard_star_saw_the_same_mirror():
    """Fails if a mirror that a fit makes uneven changes the calibrated rate.

    A source of 1 Jy beside the mask gives PHOTMJSR's electrons behind the stop where it
    is drawn, however uneven the mirror is. The light is summed by hand in the pupil. A
    stop that a fit has moved passes another share of it, and that is in the count. The
    share as a fixed number would make this mirror 8 percent fainter.
    """
    detector = nircam_detector(
        NRCALONG_F444W_MASK335R_HEADER, SUB320A335R, shape=(25, 25), oversample=2
    )
    even, rule = _optic(detector.grid.basis), BandRule.from_band(BAND, order=2)
    maps = zernike_basis(even.entrance.grid, 6).B[1:]
    tilts = ModeBasis(
        maps, jnp.zeros(5), kind="amplitude", names=tuple(f"a{j}" for j in range(5))
    )
    even = dataclasses.replace(even, amplitude_modes=tilts)

    def stop(optic):
        return optic.path.stage("lyot_stop")

    curve = Transmission([BAND.low_nm, BAND.high_nm], [0.7, 0.4])
    header = NRCALONG_F444W_MASK335R_HEADER
    gain = nircam_zero_point(
        header, detector, curve, stop_at_calibration=stop(even).placement
    )
    pupil = np.asarray(even.entrance.data).real ** 2
    support = np.asarray(_channel().si_support)

    def counted(optic, gain):
        """Electrons per second behind the stop, from the pupil itself."""
        camera = Instrument(optic, "array", rule, gain)
        jansky = camera.passband(detector).moments(
            functools.partial(jy_to_photons_per_nm_per_m2, 1.0)
        )
        each = jansky * camera.response(Telescope(25.4), detector)
        field = 1 + np.tensordot(optic.amplitude_modes.coeffs, maps, axes=1)
        light = pupil[::-1] * (support * field) ** 2
        share = np.sum(light * np.asarray(stop(optic).transmission())) / pupil.sum()
        return float(rule.weights_nm @ each) * share

    rate = float(gain.electrons_per_s_per_jy)
    values = jnp.array([0.04, -0.03, 0.05, 0.02, -0.04])
    uneven = eqx.tree_at(lambda o: o.amplitude_modes.coeffs, even, values)
    for optic in (even, uneven):
        np.testing.assert_allclose(counted(optic, gain), rate, rtol=1e-11)
    fixed = dataclasses.replace(
        gain, stop_at_calibration=even.passed_share(stop(even).placement)
    )
    np.testing.assert_allclose(counted(even, fixed), rate, rtol=1e-11)
    assert abs(counted(uneven, fixed) / rate - 1) > 0.01
    away = eqx.tree_at(_stop_shift, uneven, jnp.array([0.4, 0.0]))
    passes = float(away.passed_share(stop(away).placement))
    passed = float(away.passed_share(stop(even).placement))
    np.testing.assert_allclose(counted(away, gain), rate * passes / passed, rtol=1e-11)
    assert abs(passes / passed - 1) > 0.01


@vv.case("airy-fraunhofer", "code-verification", basis="exact-algebra")
def test_the_wedge_belongs_to_the_stop_and_the_channel():
    """Fails if a channel gets the wedge of the other one, or the mask takes it along.

    The published curves are 3240.7584 - 1620.3792 um in the short channel and a cubic
    in the long one, in nm of Noll mode 3. That mode rises by four times its size over
    the telescope's circle of 6.603464 m. The mean of a flat response is the middle of
    the band, at 2050 and 4400 nm: -1620.3792 (2.05 - 2.1) nm, and 351.8354 - 112.9989
    nm."""
    short = Band(1900.0, 2200.0), dict(si_tilt_reference_nm=2100.0), 81.01896
    long = Band(3900.0, 4900.0), dict(si_tilt_reference_nm=3350.0), 238.83650
    # A response that rises linearly from 1 to 2 puts the mean 5/9 across the band, at
    # 4454.5 nm: 381.80383 - 112.99891 nm.
    sloped = Band(4204.5, 4654.5), dict(si_tilt_reference_nm=3350.0), 268.80491
    whole = _channel()
    camera = dataclasses.replace(whole, focal_mask=None, lyot_amplitude=None)
    # The wedge is in the stop, so it stays when only the mask is taken out.
    unmasked = dataclasses.replace(whole, focal_mask=None)
    maps = np.stack([_si_maps()[0]] * 2)

    def path(inputs, band, response=(1.0, 1.0), **options):
        edges = [band.low_nm, band.high_nm]
        optic = nircam_optics(
            inputs,
            band,
            SQUARE,
            si_map=(edges, maps),
            response=Transmission(edges, list(response)),
            mask_oversample=2,
            **options,
        )
        return np.asarray(optic.path.stage("si_opd").opd_nm) - maps

    y_m = DIAMETER_M * np.asarray(PixelGrid.pupil(NPUP).coordinates()[1])
    for band, options, size_nm in (short, long):
        expected = np.broadcast_to(size_nm * 4 * y_m / 6.603464, maps.shape)
        for inputs in (whole, unmasked):
            np.testing.assert_allclose(
                path(inputs, band, **options), expected, rtol=0, atol=1e-3
            )
        np.testing.assert_array_equal(path(camera, band, **options), 0)
    # The one map of the inputs gets the same tilt as a table of maps.
    band, options, size_nm = long
    single = dataclasses.replace(
        whole, si_opd_nm=jnp.asarray(maps[0]), si_wavelength_nm=band.center_nm
    )
    optic = nircam_optics(
        single,
        band,
        SQUARE,
        response=Transmission([band.low_nm, band.high_nm], [1.0, 1.0]),
        mask_oversample=2,
        **options,
    )
    added = np.asarray(optic.path.stage("si_opd").opd_nm) - maps[0]
    expected = size_nm * 4 * y_m / 6.603464
    np.testing.assert_allclose(added, expected, rtol=0, atol=1e-3)
    band, options, size_nm = sloped
    expected = np.broadcast_to(size_nm * 4 * y_m / 6.603464, maps.shape)
    np.testing.assert_allclose(
        path(whole, band, (1.0, 2.0), **options), expected, rtol=0, atol=1e-3
    )
    for band, options in (
        (short[0], long[1]),
        (long[0], short[1]),
        (Band(5000.0, 5200.0), long[1]),
    ):
        with pytest.raises(ValueError, match="no curve of the wedge"):
            path(whole, band, **options)


def test_what_a_channel_has():
    """Fails if a part that the inputs lack leaves a stage, or a misfit is silent.

    Without mask, stop and surface the optic images through the open pupil.
    """
    whole = _channel()
    # The stop keeps the side of its notch.
    stop = _optic().path.stage("lyot_stop").outline
    drawn = stop.shares(PixelGrid.pupil(NPUP), pupil_diameter_m=DIAMETER_M)
    assert drawn[22:26, 9:13].mean() < 0.3
    assert drawn[22:26, 19:23].mean() > 0.7
    assert [stage.name for stage in _optic().path.stages] == [
        "ote_opd",
        "inversion",
        "focal_mask",
        "lyot_stop",
        "si_support",
        "si_opd",
        "si_modes",
    ]
    bare = dict.fromkeys(("ote_opd_nm", "focal_mask", "lyot_amplitude", "si_support"))
    camera = nircam_optics(
        dataclasses.replace(whole, **bare),
        BAND,
        SQUARE,
        n_si_modes=0,
        si_tilt_reference_nm=3350.0,
    )
    assert [stage.name for stage in camera.path.stages] == ["inversion"]
    grid = PixelGrid.regular((41, 41), SCALE / 2, "arcsec")
    image = camera.columns(jnp.zeros(2), None, [3000.0], grid)
    assert float(image.data.sum() * grid.cell_area("grid")) > 0.8

    surface = dict(si_map=(SI_NM, _si_maps()))
    with pytest.raises(ValueError, match="response"):
        nircam_optics(whole, BAND, SQUARE, **surface, si_tilt_reference_nm=3350.0)
    with pytest.raises(ValueError, match="not extended"):
        nircam_optics(
            whole, Band(2800.0, 3600.0), SQUARE, si_tilt_reference_nm=None, **surface
        )
    # The response of another filter: beyond the band, inside it, and zero over it.
    for table in (
        ([3650.0, 3700.0], [0.8, 0.5]),
        ([3100.0, 3700.0], [0.8, 0.5]),
        ([2500.0, 2900.0, 3700.0], [1.0, 0.0, 0.0]),
    ):
        with pytest.raises(ValueError, match="response"):
            nircam_optics(
                whole,
                BAND,
                SQUARE,
                response=Transmission(*table),
                **surface,
                si_tilt_reference_nm=3350.0,
            )
    single = dataclasses.replace(
        whole, si_opd_nm=jnp.asarray(_si_maps()[0]), si_wavelength_nm=2100.0
    )
    with pytest.raises(ValueError, match="measured at 2100"):
        nircam_optics(single, BAND, SQUARE, si_tilt_reference_nm=None)
    # One wavelength, as a header in meters rounds it.
    line = Band(2100.0 * (1 + 1e-15), 2100.0 * (1 + 1e-15))
    nircam_optics(single, line, SQUARE, si_tilt_reference_nm=None)
    with pytest.raises(ValueError, match="parity of the pointing"):
        nircam_optics(
            whole, BAND, ((-SCALE, 0.0), (0.0, SCALE)), si_tilt_reference_nm=3350.0
        )
    other = nircam_optics(
        whole, BAND, SQUARE, n_si_modes=5, si_prefix="lw", si_tilt_reference_nm=3350.0
    )
    assert other.path.stage("si_modes").basis.names == ("lw_z4", "lw_z5")


def test_the_tilt_of_the_wedge_has_no_default():
    """Fails if a table of the instrument is taken to hold the tilt without a word."""
    parameter = inspect.signature(nircam_optics).parameters["si_tilt_reference_nm"]
    assert parameter.default is inspect.Parameter.empty


@pytest.mark.parametrize("aperture", sorted(NIRCAM_MASK_BASIS_ARCSEC))
def test_the_instrument_follows_the_rows_of_slanted_pixels(aperture):
    """Fails if the mask follows the first pixel axis or turns with the telescope.

    The SIAF gives the ideal y axis of each aperture along the second pixel axis, so
    pixels in that frame have no turn at all, and a rolled frame has the roll.
    """
    basis = np.asarray(NIRCAM_MASK_BASIS_ARCSEC[aperture])
    angle = NIRCAM_MASK_V3_IDL_Y_ANGLE_DEG[aperture]
    fine = basis * SCALE / 2 / basis[1, 1]  # the same shape, sampled finely enough
    assert basis[0, 1] == 0 and basis[1, 0] != 0
    for roll in (0.0, 0.3):
        c, s = np.cos(roll), np.sin(roll)
        turned = np.array([[c, -s], [s, c]]) @ fine
        optic = nircam_optics(
            dataclasses.replace(_channel(), v3_idl_y_angle_deg=angle),
            BAND,
            turned,
            si_map=(SI_NM, _si_maps()),
            si_tilt_reference_nm=None,
            mask_oversample=2,
        )
        np.testing.assert_allclose(optic.clock_rad, roll, rtol=0, atol=1e-12)
        np.testing.assert_array_equal(optic.path.stage("si_opd").opd_nm, _si_maps())
        # Z6 is x^2 - y^2. In the detector frame its xy term has the
        # opposite sign to the entrance pupil's. Curvature removes any tilt.
        z6 = np.asarray(optic.modes.B[optic.modes.names.index("ote_z6")])
        patch = z6[14:17, 14:17]
        xy = (patch[2, 2] - patch[2, 0] - patch[0, 2] + patch[0, 0]) / 4
        xx = patch[1, 2] - 2 * patch[1, 1] + patch[1, 0]
        assert xy / xx == pytest.approx(-math.tan(2 * angle * deg2rad), abs=1e-12)
        seen = PixelGrid((5, 5), 2.0, 2.0, tuple(map(tuple, turned.tolist())), "arcsec")
        image = optic.columns(jnp.zeros(2), None, [BAND.low_nm], seen)
        assert np.isfinite(image.data).all()


def test_v3_turns_the_stellar_image_clockwise():
    """The centroid from a telescope tilt turns with the pupil, including its sign.

    No instrument optics break rotation symmetry. A Gaussian taper keeps light
    away from the cropped edges of both grids. Allow 0.001 degree for sampling,
    well below the 0.078 degree turn of MASK335R.
    """
    x, y = PixelGrid.pupil(64).coordinates()
    inputs = NIRCamInputs(
        jnp.exp(-50 * (x**2 + y**2)),
        DIAMETER_M,
        ote_opd_nm=BAND.low_nm * (3 * x + y),
        v3_idl_y_angle_deg=0.0,
    )
    grid = PixelGrid.regular((65, 65), 0.3 * LOD, "arcsec")
    u, v = np.asarray(grid.coordinates())

    def centroid(channel):
        optic = nircam_optics(
            channel,
            BAND,
            SQUARE,
            si_tilt_reference_nm=None,
            n_si_modes=0,
            n_ote_modes=0,
        )
        image = np.asarray(optic.columns(AT[0], None, [BAND.low_nm], grid).data[0])
        return np.sum(image * (u + 1j * v)) / image.sum()

    angle = SUB320A335R.v3_idl_y_angle_deg
    turned = dataclasses.replace(inputs, v3_idl_y_angle_deg=angle)
    ratio = centroid(turned) / centroid(inputs)
    assert np.angle(ratio, deg=True) == pytest.approx(-0.07757957, abs=0.001)
    assert abs(ratio) == pytest.approx(1.0, abs=1e-5)


def test_strut_spike_points_where_the_header_puts_it():
    """Project V3 by hand through a synthetic square-pixel WCS, then fit the spike.

    PA_V3 is at the boresight. At the aperture the roll of V3 is ROLL_REF.
    The second PC column points atan2(0.6, 0.8) = 36.86989765 degrees east
    of north, the local roll plus V3I_YANG. Equal scales cancel. The inverse
    PC is PC itself, so V3 in pixels is (0.003092, 0.999995). A strut
    parallel to it gives a spike perpendicular to it, down toward the right.
    """
    header = dict(
        PA_V3=36.64,
        ROLL_REF=36.69275957,
        V3I_YANG=0.17713808,
        PC1_1=-0.8,
        PC1_2=0.6,
        PC2_1=0.6,
        PC2_2=0.8,
    )
    roll = header["ROLL_REF"] * deg2rad
    east, north = math.sin(roll), math.cos(roll)
    column = header["PC1_1"] * east + header["PC1_2"] * north
    row = header["PC2_1"] * east + header["PC2_2"] * north
    expected_deg = rad2deg * math.atan2(-column, row)

    # A soft vertical strut in a tapered pupil isolates one diffraction spike.
    x, y = PixelGrid.pupil(64).coordinates()
    amplitude = jnp.exp(-32 * (x**2 + y**2)) * (1 - jnp.exp(-600 * x**2))
    inputs = NIRCamInputs(amplitude, DIAMETER_M, v3_idl_y_angle_deg=header["V3I_YANG"])
    optic = nircam_optics(
        inputs, BAND, SQUARE, si_tilt_reference_nm=None, n_si_modes=0, n_ote_modes=0
    )
    grid = PixelGrid.regular((65, 65), 0.3 * LOD, "arcsec")
    u, v = np.asarray(grid.coordinates())
    image = np.asarray(optic.columns(AT[0], None, [BAND.low_nm], grid).data[0])
    # Fit the major axis outside the core, inside a circle to avoid crop bias.
    radius = np.hypot(u, v) / LOD
    spike = image * ((radius > 4) & (radius < 9))
    measured_deg = 0.5 * np.angle(np.sum(spike * (u + 1j * v) ** 2), deg=True)
    # Bilinear sampling of this narrow strut biases the fit by 0.008 degree.
    assert measured_deg == pytest.approx(expected_deg, abs=0.01)


# ---------------------------------------------------------------- the stop outline


def _drawn(outline, n):
    """The open share of each of n by n samples."""
    return np.asarray(outline.shares(PixelGrid.pupil(n), pupil_diameter_m=DIAMETER_M))


def test_lyot_outline_finds_a_disk_and_moves_its_edge():
    """Fails if the contour of a raster has another level, or lies half a sample off.

    A disk of 13 samples radius, drawn in open shares. The outline from it draws them
    again to 0.03, where a disk half a sample beside it differs by 0.5. An offset of
    its edge adds that much of a ring, to 0.2 percent.
    """
    n, radius_m = 64, 13 / 64 * DIAMETER_M
    start = (0.3 + radius_m, -0.2)
    circle = [Arc(start, start, (0.3, -0.2))]
    raster = _drawn(Outline.from_loops([circle], unit="m", frame="lyot_exit"), n)
    outline = lyot_outline(raster, DIAMETER_M)
    assert outline.frame == "lyot_exit"
    assert np.abs(_drawn(outline, n) - raster).max() < 0.03
    grid, cell = PixelGrid.pupil(n), (DIAMETER_M / n) ** 2
    more = outline.shares(grid, None, 0.01, pupil_diameter_m=DIAMETER_M).sum()
    ring = np.pi * ((radius_m + 0.01) ** 2 - radius_m**2)
    np.testing.assert_allclose(
        (more - _drawn(outline, n).sum()) * cell, ring, rtol=2e-3
    )
    slope = jax.grad(
        lambda d: outline.shares(grid, None, d, pupil_diameter_m=DIAMETER_M).sum()
    )(0.0)
    np.testing.assert_allclose(slope * cell, 2 * np.pi * radius_m, rtol=2e-3)


def test_lyot_outline_reproduces_the_public_raster():
    """Rasterized back, the outline of the shipped raster matches it.

    The shipped raster is binary, so its contour cuts each corner by up to a quarter
    sample: the area-weighted match is bounded by the boundary fraction.
    Tolerance basis: spike. Fails if: the outline is taken from another raster (the
    mutant flips the raster in y) or its orientation is reversed.
    """
    raster = _lyot()
    back = _drawn(lyot_outline(raster, DIAMETER_M), NPUP)
    assert np.abs(back - raster).mean() < 0.02
    assert np.abs(back.sum() - raster.sum()) < 0.01 * raster.sum()
    flipped = _drawn(lyot_outline(raster[:, ::-1], DIAMETER_M), NPUP)
    assert np.abs(flipped - raster).mean() > 3 * np.abs(back - raster).mean()


GAP_M, STRUT_M, SIDE_M = 0.02, 0.15, 1.6


@functools.cache
def _mirror():
    """Four square segments, and a strut across one of them."""
    x = (np.arange(1024) - 511.5) / 1024 * DIAMETER_M
    lit = (np.abs(x) > GAP_M / 2) & (np.abs(x) < GAP_M / 2 + SIDE_M)
    raster = lit[:, None] & lit
    raster &= (x[None] < 0) | (np.abs(x[:, None] - 0.9) > STRUT_M / 2)
    return mirror_outline(raster, DIAMETER_M)


def test_mirror_outline_names_the_edges():
    """Fails if an edge gets the name of another, or a name moves other edges.

    The lengths are those of the drawing: a sample is 6 mm, and the corners lie within
    half of one. An offset of the gaps alone darkens a strip along each of them.
    """
    outline = _mirror()
    way = np.concatenate(
        [np.roll(np.asarray(p), -1, axis=0) - p for p in outline.boundary()]
    )
    length = np.hypot(*way.T)
    # The strut takes its width from one edge on a gap and from one on the rim.
    sides = 8 * SIDE_M - STRUT_M
    want = {"gap": sides, "strut": 2 * SIDE_M, "rim": sides}
    names = np.array(outline.names)
    assert set(outline.names) == set(want)
    for name, total in want.items():
        assert abs(length[names == name].sum() - total) < 0.06
    grid, cell = PixelGrid.pupil(64), (DIAMETER_M / 64) ** 2
    lost = _drawn(outline, 64) - outline.shares(
        grid, None, {"gap": -2e-3}, pupil_diameter_m=DIAMETER_M
    )
    np.testing.assert_allclose(lost.sum() * cell, 2e-3 * want["gap"], rtol=0.01)
    x = np.abs((np.arange(64) - 31.5) / 64 * DIAMETER_M)
    near = (x[:, None] < 0.11) | (x < 0.11)
    assert np.abs(np.where(near, 0.0, lost)).max() < 1e-12


def test_the_edges_of_mirror_and_stop_are_free():
    """Fails if an outline is not what the optic draws, or an offset does not reach it.

    The image with the two outlines is that with their samples as arrays, but for its
    light: that of an array is the sum of squares, and that of a mirror its open
    shares. Its slopes in the offset of the gaps and in that of the stop are those of
    differences.
    """
    mirror, stop = _mirror(), lyot_outline(_lyot(), DIAMETER_M)
    channel = _channel()
    options = dict(si_tilt_reference_nm=None, mask_oversample=2)
    options |= dict(n_ote_modes=0, n_si_modes=0)
    optic = nircam_optics(channel, BAND, SQUARE, mirror=mirror, stop=stop, **options)
    assert set(optic.entrance.edge_offset_m) == {"gap", "strut", "rim"}
    angle = SUB320A335R.v3_idl_y_angle_deg
    turned = nircam_optics(
        dataclasses.replace(channel, v3_idl_y_angle_deg=angle),
        BAND,
        SQUARE,
        mirror=mirror,
        stop=stop,
        **options,
    )
    # An entrance point at +x moves toward +y before the relay reflection.
    point = [1.0, 0.0]
    placed = turned.entrance.placement.apply(point)
    assert placed[1] == pytest.approx(math.sin(angle * deg2rad), abs=1e-12)
    np.testing.assert_array_equal(
        turned.path.stage("lyot_stop").placement.apply(point), point
    )
    shares = optic.entrance.transmission()
    drawn = dataclasses.replace(channel, pupil_amplitude=shares, lyot_amplitude=None)
    held = nircam_optics(drawn, BAND, SQUARE, stop=stop, **options)
    grid = PixelGrid.regular((9, 9), 0.4 * LOD, "arcsec")

    def edges(o):
        stage = o.path.stage("lyot_stop")
        return o.entrance.edge_offset_m["gap"], stage.edge_offset_m

    @jax.jit
    def image(offsets_m):
        moved = eqx.tree_at(edges, optic, tuple(offsets_m))
        return moved.columns(AT[1], None, [BAND.center_nm], grid).data

    want = held.columns(AT[1], None, [BAND.center_nm], grid).data
    want = want * jnp.sum(shares**2) / jnp.sum(shares)
    still = jnp.zeros(2)
    np.testing.assert_allclose(image(still), want, rtol=0, atol=1e-10 * want.max())
    slopes = np.asarray(jax.jit(jax.jacfwd(image))(still - 1e-3))
    for k, step in enumerate(1e-5 * np.eye(2)):
        each = (image(still - 1e-3 + step) - image(still - 1e-3 - step)) / 2e-5
        size = np.abs(each).max()
        assert size > 1e-3 * want.max()
        np.testing.assert_allclose(slopes[..., k], each, rtol=0, atol=1e-6 * size)


def test_a_pupil_wider_than_the_disk_gets_no_tilt_among_its_modes():
    """Fails if tip and tilt, which are no planes beyond the disk, stay as modes."""
    inputs = dataclasses.replace(_channel(), pupil_amplitude=jnp.ones((NPUP, NPUP)))
    optic = nircam_optics(inputs, BAND, SQUARE, si_tilt_reference_nm=None)
    assert optic.modes.n_modes == 11 - 3


# ----------------------------------------------------------------------- the gauge


def _largest_cosine(maps, weight):
    """Largest weighted cosine of a map with piston, tip or tilt."""
    x, y = (np.asarray(a) for a in PixelGrid.pupil(NPUP).coordinates())
    frame = np.stack([np.ones_like(x), x, y]).reshape(3, -1)
    flat = np.asarray(maps, dtype=np.float64).reshape(len(maps), -1)
    w = np.asarray(weight, dtype=np.float64).ravel()
    unit_frame = np.sqrt(np.einsum("ip,p,ip->i", frame, w, frame))
    unit_maps = np.sqrt(np.einsum("ip,p,ip->i", flat, w, flat))
    return np.abs((frame * w) @ flat.T / unit_frame[:, None] / unit_maps).max()


@pytest.mark.parametrize("name", ["ote", "si", "si without a stop"])
@vv.case("scene-fits", "code-verification", basis="floating-point")
def test_the_modes_are_free_of_piston_tip_and_tilt(name):
    """Fails if a named mode holds a piston or a tilt under the light it acts on.

    The telescope's modes act on the pupil, the instrument's on what the stop and the
    support pass, or without them on the pupil as the reflection leaves it. A true tilt
    added to each basis is seen.
    """
    channel = _channel()
    amplitude = np.asarray(channel.pupil_amplitude)
    if name == "ote":
        maps, weight = np.asarray(_optic().modes.B)[:, ::-1], amplitude
    elif name == "si without a stop":
        camera = dataclasses.replace(channel, lyot_amplitude=None, si_support=None)
        camera = dataclasses.replace(camera, focal_mask=None, si_opd_nm=None)
        optic = nircam_optics(camera, BAND, SQUARE, si_tilt_reference_nm=None)
        maps, weight = optic.path.stage("si_modes").basis.B, amplitude[::-1]
    else:
        maps = np.asarray(_optic().path.stage("si_modes").basis.B)
        weight = np.asarray(channel.lyot_amplitude * channel.si_support)
    assert _largest_cosine(maps, weight) < float(ulps(64, 1.0))
    x = np.asarray(PixelGrid.pupil(NPUP).coordinates()[0])
    assert _largest_cosine(np.concatenate([maps, x[None]]), weight) > 0.1


def _least_observable(block, others):
    """Sine of the smallest angle between the columns of a block and those of others."""
    residual = block - others @ np.linalg.lstsq(others, block, rcond=None)[0]
    values = scipy.linalg.eigh(
        residual.T @ residual, block.T @ block, eigvals_only=True
    )
    return float(np.sqrt(max(values.min(), 0.0)))


def _whitened_slopes(optic):
    """Slopes of two exposures, whitened, by what moves.

    Two exposures at rolls of -5 and 5 degrees hold a star and a planet with a
    hundredth of it. Each has its own pointing (20 mas); the modes of both surfaces,
    the stop, the flux of the star and the place of the detector are shared. The noise
    is a floor of 1e-3 of the peak and a shot term of the same size at the peak.
    """
    grid = PixelGrid.regular((41, 41), SCALE / 2, "arcsec")
    nodes = jnp.array([3000.0, 3500.0])
    rolls = np.radians([-5.0, 5.0])
    planets = jnp.array([[0.6 * np.cos(r), 0.6 * np.sin(r)] for r in rolls])
    n_ote = optic.modes.n_modes
    sizes = dict(point=4, ote=n_ote, si=8, stop=2, flux=1, pose=2)

    def images(z):
        parts = dict(
            zip(sizes, jnp.split(z, np.cumsum(list(sizes.values()))[:-1]), strict=True)
        )
        moved = eqx.tree_at(
            lambda o: (_stop_shift(o), _si_coeffs(o)),
            optic,
            (0.03 * parts["stop"], 4.0 * parts["si"]),
        )
        wave = Wavefront(optic.modes.names, 20.0 * parts["ote"])
        pose = Pose(0.005 * parts["pose"])
        out = []
        for point, planet in zip(parts["point"].reshape(2, 2), planets, strict=True):
            at = 0.02 * (1 + point) + jnp.stack([jnp.zeros(2), planet])
            light = jax.vmap(
                lambda p: moved.columns(p, None, nodes, grid, wave, pose).data
            )(at)
            flux = jnp.array([1 + 0.05 * parts["flux"][0], 0.01])
            out.append(jnp.tensordot(flux, light, axes=1).ravel())
        return jnp.concatenate(out)

    zero = jnp.zeros(sum(sizes.values()))
    nominal = np.asarray(eqx.filter_jit(images)(zero))
    slopes = np.asarray(eqx.filter_jit(jax.jacfwd(images))(zero))
    peak = np.abs(nominal).max()
    slopes = (
        slopes / np.sqrt((1e-3 * peak) ** 2 + 1e-3 * peak * np.abs(nominal))[:, None]
    )
    ends = np.cumsum(list(sizes.values()))[:-1]
    return dict(zip(sizes, np.split(slopes, ends, axis=1), strict=True))


@pytest.mark.medium(reason="forward slopes of two exposures, two optics")
@vv.case("scene-fits", "code-verification", basis="spike")
def test_a_pointing_is_observable_beside_the_wavefront_and_the_stop():
    """Fails if a fit cannot tell a pointing or a detector place from its nuisances.

    The pointing keeps at least 0.3 of its length outside what the modes, the stop and
    the flux can do, and the place of the detector at least 0.1 outside those and the
    pointing. A telescope basis with a true tilt absorbs the pointing.
    """
    optic = _optic()
    columns = _whitened_slopes(optic)
    nuisance = np.hstack([columns[k] for k in ("ote", "si", "stop", "flux")])
    assert _least_observable(columns["point"], nuisance) >= 0.3
    others = np.hstack([nuisance, columns["point"]])
    assert _least_observable(columns["pose"], others) >= 0.1

    x, _ = optic.entrance.grid.coordinates()
    own = optic.modes
    tilted = ModeBasis(
        jnp.concatenate([own.B, 40 * x[None]]),
        jnp.zeros(own.n_modes + 1),
        names=(*own.names, "tilt"),
    )
    columns = _whitened_slopes(dataclasses.replace(optic, modes=tilted))
    nuisance = np.hstack([columns[k] for k in ("ote", "si", "stop", "flux")])
    assert _least_observable(columns["point"], nuisance) < 1e-3


# ------------------------------------------------------------------- the band rule


@pytest.mark.medium(reason="images at the nodes of three band rules")
@vv.case("airy-fraunhofer", "solution-verification", basis="spike")
def test_the_default_band_rule_holds_the_image():
    """Fails if a rule of five nodes misses the rate or a bright pixel of the band.

    The star on the axis is summed over the band with the response of the optic's
    detector flat, for a blackbody, a steep and a flat spectrum, against a rule of
    order 12. A rule that leaves out one percent of the band at each end is seen.
    """
    optic = _optic()
    grid = PixelGrid.regular((42, 42), SCALE / 2, "arcsec")

    def band_image(rule, kind):
        nodes = np.asarray(rule.nodes_nm)
        x = (nodes - BAND.low_nm) / (BAND.high_nm - BAND.low_nm)
        spectrum = {
            "blackbody": np.asarray(planck_photon_radiance(nodes, 3000.0)),
            "steep": np.exp(-6.0 * x),
            "flat": np.ones_like(x),
        }[kind]
        images = np.asarray(_images(optic, jnp.zeros((1, 2)), nodes, grid).data[0])
        return np.tensordot(np.asarray(rule.weights_nm) * spectrum, images, axes=1)

    edge = 0.01 * (BAND.high_nm - BAND.low_nm)
    inside = Band(BAND.low_nm + edge, BAND.high_nm - edge)
    # The path of the instrument bends at its middle wavelength, so the rule does too.
    five, dense, shrunk = (
        BandRule.from_band(band, order=order, breaks_nm=SI_NM[1:2])
        for band, order in ((BAND, 5), (BAND, 12), (inside, 5))
    )
    for kind in ("blackbody", "steep", "flat"):
        target = band_image(dense, kind)
        got = band_image(five, kind)
        assert abs(got.sum() / target.sum() - 1) < 1e-4, kind
        rows, cols = np.indices(target.shape)
        radius = np.hypot(rows - 20.5, cols - 20.5).astype(int)
        rings = [radius == r for r in range(radius.max() + 1)]
        for ring in sorted(rings, key=lambda ring: -target[ring].mean())[:3]:
            worst = np.abs(got - target)[ring].max() / target[ring].max()
            assert worst < 5e-4, (kind, worst)
        assert abs(band_image(shrunk, kind).sum() / target.sum() - 1) > 1e-3, kind


@pytest.mark.medium(reason="a matrix of the camera's path at two wavelengths")
@vv.seam("instrumentarium", "physicaloptix")
@vv.case("linearization", "code-verification", basis="floating-point")
def test_the_linearized_camera_bounds_its_remainder():
    """Fails if the first-order field of the path has no bound, or one that is too low.

    Drifts of the telescope from 1e-3 to 3 rad rms, in front of the mask: what the
    first order leaves out stays under ``remainder_bound``, up to one rounding per mode
    and two for the subtraction. The declared gain of the path is no lower than its
    largest singular value, with four roundings for the norms.
    """
    optic = _optic()
    modes, field = optic.modes, optic.entrance
    rng = np.random.default_rng(381)
    directions = rng.normal(size=(8, modes.n_modes))
    directions /= np.linalg.norm(directions, axis=-1, keepdims=True)
    for nm in (BAND.low_nm, BAND.high_nm):
        path = optic.path.at_wavelength(nm)
        lin = path.linearize(field, modes, wavelength_nm=nm)
        assert lin.response.remainder.bounded

        def forward(data, path=path):
            return path.propagate(Field(data, field.grid, field.plane))[0].data

        size = field.data.size
        units = jnp.eye(size, dtype=field.data.dtype).reshape(size, *field.data.shape)
        matrix = np.asarray(jax.jit(jax.vmap(forward))(units)).reshape(size, size)
        gain = float(lin.response.remainder.path_gain)
        roundoff = (4 + size) * np.finfo(float).eps
        assert np.linalg.norm(matrix, 2) <= gain * (1 + roundoff)

        for radians, direction in zip(
            np.geomspace(1e-3, 3, 8), directions, strict=True
        ):
            command = jnp.asarray(radians * direction * nm / (2 * np.pi))
            phase = 2 * np.pi / nm * jnp.tensordot(command, modes.B, 1)
            tangent = jnp.tensordot(command, lin.response.G[0], 1)
            left = forward(field.data * jnp.exp(1j * phase))
            left = left - lin.response.e_nom[0] - tangent
            floor = (modes.n_modes + 2) * np.finfo(float).eps
            floor *= np.linalg.norm(lin.response.e_nom[0]) + np.linalg.norm(tangent)
            # Norms in units of the light into the pupil.
            area = float(jnp.sqrt(lin.response.grid.pixel_area / field.energy()))
            bound = float(remainder_bound(lin, path, field, modes, command))
            assert area * np.linalg.norm(left) <= bound + area * floor, (nm, radians)
