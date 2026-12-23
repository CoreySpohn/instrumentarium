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
from coronagraphoto.exposure import Exposure
from coronagraphoto.observation import expected
from coronagraphoto.observatory import Instrument, Observatory, Telescope
from hwoutils.testing import ulps
from optixstuff import FramePlan, Pointing
from optixstuff.grids import PixelGrid
from optixstuff.light import BandRule, Pose, Wavefront
from optixstuff.spectral import Band, Transmission
from optixstuff.testing_optics import check_optics
from physicaloptix.elements import ModeBasis, SampledPhaseScreen
from physicaloptix.path import reference_node_fractions
from physicaloptix.sources import PointSource
from physicaloptix.transforms import AffineFraunhofer
from skyscapes.physical_model import GridPhysicalModel
from skyscapes.scene import FlatStar, Planet, Scene
from test_nircam_relay import DIAMETER_M, NPUP, SCALE, _inputs, _lyot, _si_cube

from instrumentarium import (
    NRCALONG_F444W_MASK335R_HEADER,
    SUB320A335R,
    MaskSampling,
    nircam_instrument,
)
from instrumentarium.nircam_frames import nircam_detector
from instrumentarium.nircam_observation import nircam_zero_point
from instrumentarium.nircam_optics import nircam_optics
from instrumentarium.nircam_readout import NIRCAM_MASK_BASIS_ARCSEC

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


@pytest.mark.medium(reason="builds the older model twice, at three and at five nodes")
@vv.case("airy-fraunhofer", "code-verification", basis="floating-point")
def test_images_equal_the_keyed_model():
    """Fails if a frame, a sign, the wedge, the stop or the color of a surface changes.

    The keyed model of ``nircam_instrument`` interpolates the instrument's path to its
    own nodes and has its own reflection, pointing and registration. The star, two
    planets, both wavefronts, a moved stop and a moved detector agree at the nodes of
    the full rule and at those of a coarse one, to 256 ULPs of each peak.
    """
    optic = _optic(ROLLED)
    rng = np.random.default_rng(0)
    ote, si = 10 * rng.normal(size=8), 8 * rng.normal(size=8)
    registration, shift = jnp.array([0.02, 0.013]), jnp.array([0.03, -0.02])
    moved = eqx.tree_at(
        lambda o: (_stop_shift(o), _si_coeffs(o)), optic, (shift, jnp.asarray(si))
    )
    native = PixelGrid((21, 21), 10.2, 9.7, ROLLED, "arcsec")
    fine = native.refined(2, 2)
    rule = BandRule.from_band(BAND, order=5)
    for order, nodes in ((5, rule.nodes_nm), (3, optic.coarse(rule, 3).nodes_nm)):
        built = nircam_instrument(
            _channel(),
            BAND,
            header=NRCALONG_F444W_MASK335R_HEADER,
            lyot_amplitude=np.asarray(_channel().lyot_amplitude),
            sampling=MaskSampling(2),
            throughput=RESPONSE,
            basis_arcsec=ROLLED,
            detector_shape=(24, 24),
            si_map=(SI_NM, _si_maps()),
            order=order,
            si_tilt_reference_nm=3350.0,
        )
        keyed = built.optics
        np.testing.assert_allclose(keyed.relay.wavelengths_nm, nodes, rtol=1e-12)
        # Its modes are mixtures of the same Noll modes, which have no names there.
        mixed = np.asarray(built.ote_basis.retained) @ np.concatenate(
            [np.zeros(3), ote]
        )
        si_map = np.tensordot(si, optic.path.stage("si_modes").basis.B, axes=1)
        si_basis = np.asarray(keyed.si_basis).reshape(len(si), -1).T
        si_mixed = np.linalg.lstsq(si_basis, si_map.ravel(), rcond=None)[0]
        atol = float(ulps(1024, np.abs(si_map).max()))
        np.testing.assert_allclose(
            si_basis @ si_mixed, si_map.ravel(), rtol=0, atol=atol
        )
        state = eqx.tree_at(lambda s: s.placement.shift_m, keyed.nominal_state(), shift)
        expected = keyed.node_fractions(
            nodes_nm=built.quadrature.nodes_nm[0],
            offsets_arcsec=AT,
            registration_arcsec=registration,
            grid=native,
            margin_px=2,
            opd_nm=built.baseline_opd_nm
            + jnp.tensordot(jnp.asarray(mixed), built.ote_basis.B, axes=1),
            si_coeffs=si_mixed,
            si_drift_coeffs=jnp.zeros(0),
            state=state,
        ).data / fine.cell_area("grid")
        images = _images(
            moved,
            AT,
            nodes,
            fine,
            Wavefront(optic.modes.names, ote),
            Pose(registration),
        )
        assert not np.any(images.status)
        for image, target in zip(images.data, np.asarray(expected), strict=True):
            atol = float(ulps(256, target.max()))
            np.testing.assert_allclose(image, target, rtol=0, atol=atol)

        # What a zero point needs: the light that the stop passes without the mask.
        passed = reference_node_fractions(
            moved.path,
            moved.entrance,
            nodes[:1],
            through="si_support",
            without=("focal_mask",),
        )
        target = keyed.reference_node_fractions(
            nodes_nm=built.quadrature.nodes_nm[0], state=state
        )
        np.testing.assert_allclose(passed[0], target, rtol=float(ulps(64, 1.0)), atol=0)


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
    1e-4 in scaled values. The reverse product is the transpose of the forward one.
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
    zero, step = jnp.zeros(len(names)), 1e-4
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
    optic = dataclasses.replace(optic, modes=modes)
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
    of one pixel makes another image of it.
    """
    detector = nircam_detector(
        NRCALONG_F444W_MASK335R_HEADER,
        SUB320A335R,
        origin_yx=(162, 137),  # the mask of 335R in the middle
        shape=(25, 25),
        oversample=2,
    )
    optic, rule = _optic(detector.grid.basis), BandRule.from_band(BAND, order=2)
    passed = reference_node_fractions(
        optic.path,
        optic.entrance,
        rule.nodes_nm[:1],
        through="si_support",
        without=("focal_mask",),
    )
    curve = Transmission([BAND.low_nm, BAND.high_nm], [0.7, 0.4])
    gain = nircam_zero_point(
        NRCALONG_F444W_MASK335R_HEADER, detector, curve, fraction_passed=passed[0]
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

    def look(offset=(0.0, 0.0), shift=(0.0, 0.0)):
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
    per_node = share * gain.electrons_per_photon_m2(rule) * rule.weights_nm
    electrons = float(per_node.sum()) * flux * contrast * plan.live_time_s
    np.testing.assert_allclose(planet.sum(), electrons, rtol=5e-4)

    shifted = np.asarray(look(shift=column).data)[0]
    pointed = np.asarray(look(offset=column).data)[0]
    np.testing.assert_allclose(
        shifted[:, 1:], star[:, :-1], rtol=0, atol=1e-8 * star.max()
    )
    assert np.abs(pointed - shifted).max() > star.max()


@vv.case("airy-fraunhofer", "code-verification", basis="exact-algebra")
def test_the_wedge_belongs_to_the_mask_and_the_channel():
    """Fails if a channel gets the wedge of the other one, or an imager any.

    The published curves are 3240.7584 - 1620.3792 um in the short channel and a cubic
    in the long one, in nm of Noll mode 3. That mode rises by four times its size over
    the telescope's circle of 6.603464 m. The mean of a flat response is the middle of
    the band, at 2050 and 4400 nm: -1620.3792 (2.05 - 2.1) nm, and 351.8354 - 112.9989
    nm."""
    short = Band(1900.0, 2200.0), dict(si_tilt_reference_nm=2100.0), 81.01896
    long = Band(3900.0, 4900.0), dict(si_tilt_reference_nm=3350.0), 238.83650
    whole = _channel()
    camera = dataclasses.replace(whole, focal_mask=None, lyot_amplitude=None)
    maps = np.stack([_si_maps()[0]] * 2)

    def path(inputs, band, **options):
        edges = [band.low_nm, band.high_nm]
        optic = nircam_optics(
            inputs,
            band,
            SQUARE,
            si_map=(edges, maps),
            response=Transmission(edges, [1.0, 1.0]),
            mask_oversample=2,
            **options,
        )
        return np.asarray(optic.path.stage("si_opd").opd_nm) - maps

    y_m = DIAMETER_M * np.asarray(PixelGrid.pupil(NPUP).coordinates()[1])
    for band, options, size_nm in (short, long):
        expected = np.broadcast_to(size_nm * 4 * y_m / 6.603464, maps.shape)
        np.testing.assert_allclose(
            path(whole, band, **options), expected, rtol=0, atol=1e-3
        )
        np.testing.assert_array_equal(path(camera, band, **options), 0)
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
    for build in (nircam_optics, nircam_instrument):
        parameter = inspect.signature(build).parameters["si_tilt_reference_nm"]
        assert parameter.default is inspect.Parameter.empty


@pytest.mark.parametrize("aperture", sorted(NIRCAM_MASK_BASIS_ARCSEC))
def test_the_pupil_is_turned_like_the_rows_of_slanted_pixels(aperture):
    """Fails if the pupil follows the first axis of the published pixels.

    The SIAF gives the ideal y axis of each aperture along the second pixel axis, so
    pixels in that frame have no turn at all, and a rolled frame has the roll.
    """
    basis = np.asarray(NIRCAM_MASK_BASIS_ARCSEC[aperture])
    fine = basis * SCALE / 2 / basis[1, 1]  # the same shape, sampled finely enough
    assert basis[0, 1] == 0 and basis[1, 0] != 0
    for roll in (0.0, 0.3):
        c, s = np.cos(roll), np.sin(roll)
        turned = np.array([[c, -s], [s, c]]) @ fine
        optic = nircam_optics(
            _channel(),
            BAND,
            turned,
            si_map=(SI_NM, _si_maps()),
            si_tilt_reference_nm=None,
            mask_oversample=2,
        )
        np.testing.assert_allclose(optic.clock_rad, roll, rtol=0, atol=1e-12)
        seen = PixelGrid((5, 5), 2.0, 2.0, tuple(map(tuple, turned.tolist())), "arcsec")
        image = optic.columns(jnp.zeros(2), None, [BAND.low_nm], seen)
        assert np.isfinite(image.data).all()
