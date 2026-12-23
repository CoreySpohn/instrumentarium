"""``nircam_instrument``: the observation optics, detector and zero point of NIRCam.

Truth sources and tolerance bases:

- The stop outline reproduces the raster it was contoured from. A graded coverage
  raster of a disk and a box contours back to the analytic area to a spike-measured
  fraction (basis: ``spike``, the sub-sample accuracy of a linear contour); a wrong
  contour level or a half-sample shift fails it (basis: ``mutation``).
- The frame chain places a point source where the SIAF-style basis says: the detector
  offset, times the relay reflection, through the clock, lands the image centroid at
  the pixel ``B^-1 offset`` (basis: ``spike``, the centroid discretization).
- A4, band-quadrature convergence: the integrated rate and the per-pixel rate at the
  brightest radii of the image agree between the default rule and a dense rule to a
  stated fraction, for a blackbody, a steep and a flat spectrum (basis: ``spike``);
  omitting the edges of the band fails the steep spectrum (basis: ``mutation``).
- A real ``chargedup.IntegratingDetector`` through photomancy's keyed forward: a
  header gain consistent between the detector and the zero point leaves the
  calibrated image unchanged (basis: ``exact-algebra``), and a mismatch is refused.
"""

import dataclasses
import functools

import coronagraphoto as cp
import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import optixstuff as ox
import pytest
from hwoutils.constants import Mearth2kg, Msun2kg, nm2m, rad2arcsec, two_pi
from hwoutils.epoch import Epoch
from hwoutils.planck import planck_photon_radiance
from hwoutils.testing import ulps
from jax.test_util import check_grads
from optixstuff import (
    Observatory,
    SimplePupil,
    Telescope,
    TelescopeEpoch,
)
from optixstuff.data import ExposureData
from optixstuff.exposure import FramePlan
from optixstuff.grids import Image, Measure, PixelGrid
from physicaloptix.elements import noll_zernike
from physicaloptix.elements.stop_renderer import outline_coverage
from skyscapes.physical_model import GridPhysicalModel
from skyscapes.scene import FlatStar, Planet, Scene
from test_nircam_relay import (
    DIAMETER_M,
    NODES_NM,
    NPUP,
    SCALE,
    _ablated,
    _inputs,
    _lyot,
    _si_cube,
)

from instrumentarium import (
    NRCALONG_F444W_MASK335R_HEADER,
    MaskSampling,
    NIRCamHeader,
    lyot_outline,
    nircam_instrument,
)

BAND = ox.Band(*NODES_NM)
BASIS = ((SCALE, 0.0), (0.0, SCALE))
# A table with a kink at 3300 nm: the band rule must break there.
KINKED = ((2900.0, 3300.0, 3700.0), (0.4, 0.8, 0.5))
FLAT = ((2900.0, 3700.0), (0.7, 0.7))
GRID = PixelGrid((21, 21), 10.0, 10.0, BASIS, "arcsec")
EPOCH = Epoch(2451545.0)

# Contour accuracy (basis: spike). A disk of 13 samples radius contoured from its
# coverage raster agrees in area to 0.4 percent when measured; the bound leaves a
# factor of two, and a contour level of 0.3 or a half-sample shift moves the area
# by more than 3 percent.
CONTOUR_AREA_RTOL = 8e-3
# Frame chain (basis: spike): centroid of a diffraction-limited image to a tenth of
# a native pixel.
CENTROID_ATOL_PX = 0.1
# A4 (basis: spike): rates between a rule of order 5 to 11 and the dense rule of order
# 12. Measured on this pupil with field_lod 4 (14 to 26 nodes, one source each): total
# rate to 1.1e-5 and the brightest-radius pixels to 5.7e-5 at worst, the dense rule
# moving 6e-6 under a change to order 16. The bounds are about ten times these.
A4_TOTAL_RTOL = 1e-4
A4_PIXEL_RTOL = 5e-4


def _si_map():
    return ((2900.0, 3700.0), np.asarray(_si_cube()))


def build(throughput=KINKED, *, order=7, field_lod=0.0, band=BAND, **extra):
    """The instrument on the test pupil, with the focal mask off for on-axis tests."""
    off = extra.pop("ablate", ())
    inputs = extra.pop("inputs", None)
    if inputs is None:
        inputs = _ablated(**dict.fromkeys(off)) if off else _inputs()
    return nircam_instrument(
        inputs,
        band,
        header=extra.pop("header", NRCALONG_F444W_MASK335R_HEADER),
        lyot_amplitude=_lyot(),
        sampling=MaskSampling(2),
        throughput=throughput,
        basis_arcsec=extra.pop("basis", BASIS),
        detector_shape=(24, 24),
        si_map=extra.pop("si_map", _si_map()),
        order=order,
        field_lod=field_lod,
        si_tilt_reference_nm=extra.pop("si_tilt_reference_nm", 3350.0),
        **extra,
    )


@functools.cache
def _built(order, field_lod, kinked=True, lo=NODES_NM[0], hi=NODES_NM[1]):
    return build(
        KINKED if kinked else FLAT,
        order=order,
        field_lod=field_lod,
        band=ox.Band(lo, hi),
    )


def _fractions(built, sources=((0.0, 0.0),), registration=(0.0, 0.0), grid=GRID):
    """Node images of detector-frame offsets; the relay applies its own reflection."""
    optics = built.optics
    return optics.node_fractions(
        nodes_nm=built.quadrature.nodes_nm[0],
        offsets_arcsec=jnp.asarray(sources, dtype=float),
        registration_arcsec=jnp.asarray(registration),
        grid=grid,
        margin_px=0,
        opd_nm=jnp.zeros(optics.pupil_xy_m.shape[1:]),
        si_coeffs=jnp.zeros(optics.n_si_coeffs),
        si_drift_coeffs=jnp.zeros(optics.n_si_drift_coeffs),
        state=optics.nominal_state(),
    )


# ---------------------------------------------------------------- the stop outline


def _disk_raster(radius_px, n=64, centre=None):
    grid = PixelGrid.pupil(n)
    outline_r = radius_px / n * DIAMETER_M
    from optixstuff import Outline, Segment

    angles = np.linspace(0, 2 * np.pi, 721)[:-1]
    ring = [(outline_r * np.cos(a), outline_r * np.sin(a)) for a in angles]
    loop = [Segment(p, q) for p, q in zip(ring, ring[1:] + ring[:1], strict=True)]
    shape = Outline.from_loops([loop], unit="m", frame="lyot_exit")
    return grid, shape, outline_coverage(shape, grid, DIAMETER_M)


def _outline_area(outline):
    total = 0.0
    for loop in outline.boundary(n_arc=64):
        x, y = np.asarray(loop).T
        total += 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))
    return total


def test_lyot_outline_contour_recovers_a_disk():
    """A coverage raster of a disk contours back to the disk's area.

    Tolerance basis: spike (``CONTOUR_AREA_RTOL``). Fails if: the contour level is
    wrong (0.3 shifts the edge 0.2 samples out), or the contour is shifted half a
    sample.
    """
    radius_px = 13.0
    _, _, coverage = _disk_raster(radius_px)
    exact = np.pi * (radius_px / 64 * DIAMETER_M) ** 2
    good = _outline_area(lyot_outline(coverage, DIAMETER_M))
    assert good == pytest.approx(exact, rel=CONTOUR_AREA_RTOL)
    # Raising every sample by 0.3 moves the half-transmission contour to level 0.2.
    wrong_level = _outline_area(lyot_outline(coverage + 0.3, DIAMETER_M))
    assert abs(wrong_level / exact - 1.0) > 3 * CONTOUR_AREA_RTOL
    assert abs(good / exact - 1.0) < abs(wrong_level / exact - 1.0)


def test_lyot_outline_reproduces_the_public_raster():
    """Rasterized back, the outline of the shipped raster matches it.

    The shipped raster is binary, so its contour cuts each corner by up to a quarter
    sample: the area-weighted match is bounded by the boundary fraction.
    Tolerance basis: spike. Fails if: the outline is taken from another raster (the
    mutant flips the raster in y) or its orientation is reversed.
    """
    raster = _lyot()
    outline = lyot_outline(raster, DIAMETER_M)
    grid = PixelGrid.pupil(NPUP)
    back = outline_coverage(outline, grid, DIAMETER_M)
    assert np.abs(back - raster).mean() < 0.02
    assert np.abs(back.sum() - raster.sum()) < 0.01 * raster.sum()
    flipped = outline_coverage(
        lyot_outline(raster[:, ::-1], DIAMETER_M), grid, DIAMETER_M
    )
    assert np.abs(flipped - raster).mean() > 3 * np.abs(back - raster).mean()


# ---------------------------------------------------------------------- protocol


def test_optics_satisfy_the_observation_contract():
    built = _built(5, 0.0)
    assert built.optics.relay.entrance_from_detector == ((1.0, 0.0), (0.0, -1.0))
    # The maps are mixtures of three planes and the Noll modes, which are held from half
    # a diagonal of a cell beyond the STPSF radius of 15.5 pixels. A mode that stopped
    # at that radius would leave a step in lit cells of the raster, whose radius is 16.
    y, x = (np.indices((NPUP, NPUP)) - 15.5) / 15.5
    rho, theta = np.hypot(x, y).ravel(), np.arctan2(y, x).ravel()
    held = np.minimum(rho, 1 + np.sqrt(0.5) / 15.5)
    noll = [noll_zernike(j, rho if j < 4 else held, theta) for j in range(1, 12)]
    noll = np.stack(noll, axis=1)
    for modes in (built.ote_basis.B, built.optics.si_basis):
        assert len(modes) == 11 - 3
        maps = np.asarray(modes).reshape(8, -1).T
        mixture = np.linalg.lstsq(noll, maps, rcond=None)[0]
        atol = float(ulps(1024, np.abs(maps).max()))
        np.testing.assert_allclose(noll @ mixture, maps, atol=atol, rtol=0)
    images = _fractions(built)
    ox.check_node_images(
        images,
        n_sources=1,
        n_nodes=len(built.optics.relay.wavelengths_nm),
        grid=GRID,
        margin_px=0,
    )
    assert float(images.data.sum()) > 0.0
    assert float(built.optics.response_at(built.quadrature.nodes_nm[0]).min()) > 0.0


def test_a_pupil_wider_than_the_disk_gets_no_tilt_among_its_modes():
    """Fails if tip and tilt, which are no planes beyond the disk, stay as modes."""
    inputs = dataclasses.replace(_inputs(), pupil_amplitude=jnp.ones((NPUP, NPUP)))
    assert len(build(order=5, inputs=inputs).ote_basis.B) == 11 - 3


@pytest.mark.parametrize("achromatic", [False, True], ids=["cube", "map"])
def test_si_mean_detector_tilt(achromatic):
    """Fails if the common wedge correction is omitted, negated or reflected in y.

    A linear photon response from 1 to 2 puts the mean 5/9 across this band,
    at 4454.5 nm. STPSF's long-wave cubic gives 112.99891415 nm of Noll 3
    at 3350 nm and 381.80382639284 nm at the mean. In detector coordinates
    the STPSF displacement is minus the OPD gradient, with no relay y flip.
    """
    wavelengths = (4204.5, 4654.5)
    yy, xx = np.indices((NPUP, NPUP))
    base = 7 * xx - 11 * yy
    cube = np.stack([base, base + 2 * yy])
    inputs = dataclasses.replace(_inputs(), si_opd_nm=base, si_wavelength_nm=4454.5)
    built = build(
        (wavelengths, (1.0, 2.0)),
        inputs=inputs,
        band=ox.Band(*wavelengths),
        order=1 if achromatic else 2,
        si_map=None if achromatic else (wavelengths, cube),
    )
    relay = built.optics.relay
    table = relay.path.stage("si_wfe")
    pixel_m = DIAMETER_M / NPUP
    slope_to_arcsec = nm2m * rad2arcsec / pixel_m
    # Noll 3 is 2*y/radius on the circle around the telescope, 6.603464 m wide. The
    # reference minus band-mean displacement therefore supplies a positive correction
    # along increasing detector rows.
    ref_y, mean_y = -np.array([112.99891415, 381.80382639284]) * (
        4 * nm2m * rad2arcsec / 6.603464
    )
    i = NPUP // 2
    for wave in relay.wavelengths_nm:
        t = (wave - wavelengths[0]) / (wavelengths[1] - wavelengths[0])
        expected = np.array([7, -11 + (0 if achromatic else 2 * t)]) * slope_to_arcsec
        expected[1] += ref_y - mean_y
        phasor = np.asarray(table.at_wavelength(wave).transmission)
        # Adjacent-sample phase differences measure the signed angular tilt.
        neighbors = phasor[[i, i + 1], [i + 1, i]]
        delta = np.angle(neighbors * phasor[i, i].conj())
        measured = delta * wave / two_pi * slope_to_arcsec
        # The phasor products and phase differences round at the scale of the
        # full OPD. The cubic evaluation rounds at its largest term (nm).
        atol = ulps(8, np.asarray(40000 * slope_to_arcsec, measured.dtype))
        np.testing.assert_allclose(measured, expected, atol=atol, rtol=0)


def test_nodes_other_than_the_built_ones_are_refused():
    built = _built(5, 0.0)
    with pytest.raises(ValueError, match="built at the nodes"):
        built.optics.reference_node_fractions(
            nodes_nm=built.quadrature.nodes_nm[0] * 1.01,
            state=built.optics.nominal_state(),
        )


def test_nodes_check_is_silent_under_a_trace():
    """Traced nodes pass the seam check under ``jit`` and ``lax.cond``.

    Tolerance basis: floating-point (jit fusion moved the eager result by 89 ULP in
    the float64 lane; the bound is four times that).

    Fails if: the check names an exception class that does not exist (an
    ``AttributeError`` on the first traced call), or refuses traced nodes.
    """
    built = _built(5, 0.0)
    optics = built.optics
    nodes = built.quadrature.nodes_nm[0]
    state = optics.nominal_state()
    ref = optics.reference_node_fractions(nodes_nm=nodes, state=state)

    atol = ulps(400, float(ref.max()))
    jitted = jax.jit(lambda n: optics.reference_node_fractions(nodes_nm=n, state=state))
    np.testing.assert_allclose(jitted(nodes), ref, rtol=0, atol=atol)

    def branch(flag):
        return jax.lax.cond(
            flag,
            lambda n: optics.reference_node_fractions(nodes_nm=n, state=state),
            lambda n: jnp.zeros_like(ref),
            nodes,
        )

    np.testing.assert_allclose(jax.jit(branch)(True), ref, rtol=0, atol=atol)


# ------------------------------------------------------------------ the frame chain


def _centroid(image):
    data = np.asarray(image, dtype=np.float64)
    ny, nx = data.shape
    rows, cols = np.mgrid[:ny, :nx]
    total = data.sum()
    return (cols * data).sum() / total, (rows * data).sum() / total


@pytest.mark.parametrize("rotation_deg", [0.0, 13.0])
def test_point_source_lands_where_the_basis_places_it(rotation_deg):
    """Detector offsets map through ``B^-1`` for a rotated, scaled and sheared basis.

    Tolerance basis: spike (``CENTROID_ATOL_PX``). Fails if: the relay reflection is
    dropped (the image lands at the mirrored row) or the clock is applied to the
    source and not the registration.
    """
    t = np.deg2rad(rotation_deg)
    rot = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
    basis = rot @ np.array([[SCALE, 0.012], [0.0, SCALE * 1.04]])
    grid = PixelGrid((21, 21), 10.0, 10.0, tuple(map(tuple, basis)), "arcsec")
    built = build(ablate=("focal_mask",), basis=basis, order=3, si_map=None)
    offset = np.array([0.12, -0.08])
    expected = np.array([10.0, 10.0]) + np.linalg.solve(basis, offset)
    for placed in (
        _fractions(built, sources=(tuple(offset),), grid=grid),
        _fractions(built, registration=tuple(offset), grid=grid),
    ):
        fine = np.asarray(placed.data[0].sum(axis=0))
        factor = fine.shape[0] // 21
        native = fine.reshape(21, factor, 21, factor).sum(axis=(1, 3))
        col, row = _centroid(native)
        assert col == pytest.approx(expected[0], abs=CENTROID_ATOL_PX)
        assert row == pytest.approx(expected[1], abs=CENTROID_ATOL_PX)
    mirrored = np.array([10.0, 10.0]) + np.linalg.solve(basis, offset * [1, -1])
    assert np.abs(mirrored - expected).max() > 5 * CENTROID_ATOL_PX


# ---------------------------------------------------------------------------- A4


def _spectrum(kind, nodes):
    nodes = np.asarray(nodes, dtype=np.float64)
    x = (nodes - NODES_NM[0]) / (NODES_NM[1] - NODES_NM[0])
    if kind == "blackbody":
        return np.asarray(planck_photon_radiance(nodes, 3000.0))
    if kind == "steep":
        return np.exp(-6.0 * x)
    return np.ones_like(x)


@functools.cache
def _node_data(order, field_lod, lo=NODES_NM[0], hi=NODES_NM[1]):
    """Nodes, weights, response and the node images of an on-axis source, per rule."""
    built = _built(order, field_lod, True, lo, hi)
    nodes = np.asarray(built.quadrature.nodes_nm[0])
    return (
        nodes,
        np.asarray(built.quadrature.weights_nm[0]),
        np.asarray(built.optics.response_at(jnp.asarray(nodes))),
        np.asarray(_fractions(built).data[0]),
    )


def _rate_image(data, kind):
    """Band image of an on-axis source: sum_k w_k R_k S_k f_k, on the fine grid."""
    nodes, weights, response, images = data
    return np.tensordot(weights * response * _spectrum(kind, nodes), images, axes=1)


def _bright_radii(image, n_radii=3):
    ny, nx = image.shape
    rows, cols = np.mgrid[:ny, :nx]
    radius = np.hypot(rows - (ny - 1) / 2, cols - (nx - 1) / 2).astype(int)
    profile = np.array([image[radius == r].mean() for r in range(radius.max() + 1)])
    return radius, np.argsort(profile)[::-1][:n_radii]


def _a4_errors(got_data, ref_data, kind):
    got, ref = _rate_image(got_data, kind), _rate_image(ref_data, kind)
    total = abs(got.sum() - ref.sum()) / ref.sum()
    radius, brightest = _bright_radii(ref)
    worst = 0.0
    for r in brightest:
        ring = radius == r
        worst = max(worst, np.abs(got - ref)[ring].max() / ref[ring].max())
    return float(total), float(worst)


def _converges(kind, field_lod, orders, dense_order, check_order=None):
    """Rates of each rule in ``orders`` against the dense rule, and the edge mutant."""
    dense = _node_data(dense_order, field_lod)
    if check_order is not None:
        total, _ = _a4_errors(dense, _node_data(check_order, field_lod), kind)
        assert total < 1e-4, "the dense rule has not converged"
    for order in orders:
        total, pixel = _a4_errors(_node_data(order, field_lod), dense, kind)
        assert total < A4_TOTAL_RTOL, (kind, order, total)
        assert pixel < A4_PIXEL_RTOL, (kind, order, pixel)
    width = NODES_NM[1] - NODES_NM[0]
    shrunk = _node_data(
        orders[-1],
        field_lod,
        NODES_NM[0] + 0.01 * width,
        NODES_NM[1] - 0.01 * width,
    )
    total, _ = _a4_errors(shrunk, dense, kind)
    assert total > 10 * A4_TOTAL_RTOL, (kind, total)


@pytest.mark.parametrize("kind", ["blackbody", "steep", "flat"])
def test_band_rule_keeps_the_band_edges_and_the_rate(kind):
    """Quick tier of A4: order 5 against order 9, one on-axis source, ``field_lod`` 0.

    Tolerance basis: spike (``A4_TOTAL_RTOL``, ``A4_PIXEL_RTOL``): measured on this
    pupil, order 5 differs from order 9 by 3e-5 in the total rate and 1.6e-4 in the
    brightest-radius pixels at worst, so the bounds leave a factor of 3. Fails if: the
    edges of the band are left out of the rule (the mutant shrinks the band one percent
    at each end): the total rate then errs by 1.6 percent (flat, blackbody) to 4.9
    percent (steep). The full order ladder is the slow-tier case below.
    """
    _converges(kind, 0.0, (5,), 9)


@pytest.mark.slow(reason="solution verification: builds seven band rules, to 32 nodes")
@pytest.mark.parametrize("kind", ["blackbody", "steep", "flat"])
def test_band_rule_converges_in_the_rate_and_the_brightest_pixels(kind):
    """The default rule reproduces a dense rule's rate (A4), the full order ladder.

    Tolerance basis: spike (``A4_TOTAL_RTOL``, ``A4_PIXEL_RTOL``), the measured
    difference of orders 5 to 11 from a dense rule whose own change under doubling is
    below 1e-4. The rules use ``field_lod`` 4 and one on-axis source, so 14 to 26
    propagations. Fails if: the edges of the band are left out of the rule (the
    mutant shrinks the band one percent at each end), as in the quick-tier case.
    """
    _converges(kind, 4.0, (5, 7, 9, 11), 12, check_order=16)


def test_the_band_rule_breaks_at_the_response_kink():
    """A kink of the response table splits the band, so no piece straddles it."""
    kinked = _built(5, 0.0, True).quadrature
    smooth = _built(5, 0.0, False).quadrature
    assert kinked.nodes_nm.shape[1] == 2 * smooth.nodes_nm.shape[1]
    assert kinked.pieces[0][0][1] == pytest.approx(3300.0)


# ------------------------------------------------- a real detector through photomancy


def _scene():
    model = GridPhysicalModel(
        jnp.array([2800.0, 3200.0, 3800.0]),
        jnp.array([0.0, 90.0, 180.0]),
        jnp.full((1, 3, 3), 1e-4),
        held="linear",
    )
    zeros = jnp.zeros(1)
    return Scene.from_classical(
        FlatStar(flux_phot_per_nm_m2=1e6),
        (Planet(jnp.ones(1), model),),
        star_mass_Msun=1.0,
        planet_mass_Msun=Mearth2kg / Msun2kg,
        dist_pc=10.0,
        epoch=EPOCH,
        ra_deg=100.0,
        dec_deg=-20.0,
        a_AU=jnp.array([1.0]),
        e=zeros,
        W_rad=zeros,
        i_rad=zeros,
        w_rad=zeros,
        M0_rad=zeros,
        epoch_d=0.0,
        order=(0,),
    )


def _forward(header=NRCALONG_F444W_MASK335R_HEADER, *, detector_gain=None):
    from photomancy.image import ImageModel, ObservationForward, ObservationTable

    built = _built(3, 0.0, False)
    if header is not NRCALONG_F444W_MASK335R_HEADER:
        built = build(FLAT, order=3, header=header)
    instrument = built.instrument
    if detector_gain is not None:
        instrument = eqx.tree_at(
            lambda i: i.detector.gain_e_per_dn, instrument, jnp.asarray(detector_gain)
        )
    name = built.optics.name
    observatory = Observatory(
        Telescope(
            SimplePupil(circumscribed_diameter_m=DIAMETER_M, collecting_area_m2=25.0),
            surface=built.baseline_surface(),
        ),
        (instrument,),
        None,
    )
    scene = _scene()
    exposure = cp.build_exposure(
        (BAND,),
        epoch=EPOCH,
        instrument=name,
        time_d=0.0,
        plan=FramePlan(frame_time_s=100.0, n_frames=1),
    )
    sampling = dataclasses.replace(
        cp.build_sampling(observatory, exposure, scene=scene, order=3, field_lod=0.0),
        reads=(),
    )
    epoch = TelescopeEpoch(built.ote_surface(), name="t0")
    state = built.optics.nominal_state("s0")
    si = ox.InstrumentEpoch(
        jnp.zeros(built.optics.n_si_coeffs), instrument=name, name="i0"
    )
    rows = [dict(scene=0, sampling=0, epoch="t0", state="s0", si_epoch="i0")]
    table = ObservationTable.from_names(
        rows,
        telescope_epochs=(epoch,),
        states=(state,),
        instrument_epochs=(si,),
    )
    model = ImageModel(
        (scene,),
        observatory,
        (exposure,),
        (sampling,),
        optics=(built.optics,),
        table=table,
        telescope_epochs=(epoch,),
        states=(state,),
        instrument_epochs=(si,),
    )
    grid = PixelGrid((11, 11), 5.0, 5.0, BASIS, "arcsec")
    image = Image(jnp.zeros((1, 11, 11)), grid, ("band",), Measure.density("sr"), "MJy")
    data = ExposureData(image, exposure, variance=jnp.full((1, 11, 11), 0.01))
    forward = ObservationForward.from_exposure_data(model, (0,), (data,))
    return np.asarray(forward(model))[0, 0], built


def test_real_integrating_detector_runs_through_the_keyed_forward():
    """A header-built ``IntegratingDetector`` serves the keyed forward on a small crop.

    The calibrated image is finite and positive, the star's core dominates, and a
    header gain consistent between the detector and the zero point leaves it
    unchanged (basis: exact-algebra, DN = e / gain and MJy/sr = DN x PHOTMJSR cancel
    the gain). Fails if: the detector gain differs from the zero point gain (the
    forward refuses), or the inter-pixel coupling is dropped (the core rate rises).
    """
    image, built = _forward()
    assert image.shape == (11, 11)
    assert np.all(np.isfinite(image)) and image.max() > 0
    assert np.unravel_index(image.argmax(), image.shape) == (5, 5)

    other_header = dataclasses.replace(
        NRCALONG_F444W_MASK335R_HEADER, gain_e_per_dn=3.64
    )
    doubled, _ = _forward(other_header)
    np.testing.assert_allclose(doubled, image, rtol=float(ulps(256, 1.0)), atol=0)
    with pytest.raises(ValueError, match="gain"):
        _forward(detector_gain=3.64)

    uncoupled, _ = _forward(
        dataclasses.replace(NRCALONG_F444W_MASK335R_HEADER, ipc_alpha=0.0, ipc_beta=0.0)
    )
    assert uncoupled.max() > image.max()
    kernel_centre = (
        1.0
        - 4 * NRCALONG_F444W_MASK335R_HEADER.ipc_alpha
        - 4 * NRCALONG_F444W_MASK335R_HEADER.ipc_beta
    )
    assert image.max() / uncoupled.max() > kernel_centre - 0.5 * (1 - kernel_centre)
    assert isinstance(built.header, NIRCamHeader)


# ------------------------------------------------------------- the drift wavefront

DRIFT_NM = 2.0  # nm of drift per unit white coordinate, a scale for the test colouring


def _fft_colour(shape, nm=DRIFT_NM, knee=2.0):
    """A smoothing colouring white (y, x) -> nm map, injective (no zero response)."""
    ky = np.fft.fftfreq(shape[0])[:, None] * shape[0]
    kx = np.fft.rfftfreq(shape[1])[None, :] * shape[1]
    amp = nm * (1.0 + (kx**2 + ky**2) / knee**2) ** -0.5

    def colour(white):
        spec = jnp.fft.rfft2(white) * jnp.asarray(amp, dtype=white.dtype)
        return jnp.fft.irfft2(spec, s=shape)

    return colour


@functools.cache
def _drifted():
    colour = _fft_colour((NPUP, NPUP))
    return build(order=3, si_map=None, ote_drift=colour, si_drift=colour), colour


def _drift_maps(built, name):
    """OPD maps ``(d, n, n)`` of every unit retained drift coordinate, nm."""
    optics = built.optics
    if name == "ote":
        d = built.ote_drift.weight.size - built.ote_drift.n_removed
        eye = jnp.eye(d, dtype=optics.pupil_xy_m.dtype)
        return jax.vmap(lambda c: built.ote_surface(drift_coeffs=c).opd())(eye)
    zero = jnp.zeros((), optics.pupil_xy_m.dtype)
    modes = jnp.zeros(optics.n_si_coeffs, zero.dtype)
    eye = jnp.eye(optics.n_si_drift_coeffs, dtype=zero.dtype)
    return jax.vmap(lambda c: optics._si_opd(modes, c, zero))(eye)


def _weights(name):
    inputs = _inputs()
    if name == "ote":
        return np.asarray(inputs.pupil_amplitude, dtype=np.float64)
    return np.asarray(inputs.lyot_amplitude, dtype=np.float64) * np.asarray(
        inputs.si_support, dtype=np.float64
    )


def _frame_cosine(maps, weight, xy_m):
    """Largest weighted cosine of a map with piston, tip or tilt."""
    flat = np.asarray(maps, dtype=np.float64).reshape(len(maps), -1)
    frame = np.stack([np.ones_like(xy_m[0]), xy_m[0], xy_m[1]]).reshape(3, -1)
    w = weight.ravel()
    gram = (frame * w) @ flat.T
    unit_frame = np.sqrt(np.einsum("ip,p,ip->i", frame, w, frame))
    unit_maps = np.sqrt(np.einsum("ip,p,ip->i", flat, w, flat))
    return np.abs(gram / unit_frame[:, None] / unit_maps[None, :]).max()


@pytest.mark.parametrize("name", ["ote", "si"])
def test_drift_map_is_tilt_free_and_keeps_its_prior(name):
    """A2(i) for the coloured drift map, and the builder preserves its prior.

    Truth source: the weighted projection ``P = 1 - A (A^T W A)^-1 A^T W`` with
    ``A = [1, x, y]`` and a dense colouring operator ``L``, formed in float64 on the
    host. The map covariance of the retained unit white coordinates is
    ``P L L^T P^T``. Tolerance basis: floating-point, the cosine to ``ulps(1024, 1)``
    and the covariance to ``1e5`` machine epsilon of its largest entry (the
    matrix-free solve of the removed directions, tied to the working precision).
    Fails if: the tilt projection is dropped (the unprojected colouring has a cosine
    of order one with tilt, asserted below), or the builder drops, reorders or
    rescales retained coordinates (the covariance differs).
    """
    built, colour = _drifted()
    xy_m = np.asarray(built.optics.pupil_xy_m, dtype=np.float64)
    weight = _weights(name)
    maps = np.asarray(_drift_maps(built, name), dtype=np.float64)
    n = NPUP * NPUP
    assert maps.shape == (n - 3, NPUP, NPUP)
    assert _frame_cosine(maps, weight, xy_m) < float(ulps(1024, 1.0))

    eye = jnp.eye(n).reshape(n, NPUP, NPUP)
    raw = np.asarray(jax.vmap(colour)(eye), dtype=np.float64).reshape(n, -1)
    assert _frame_cosine(raw.reshape(n, NPUP, NPUP), weight, xy_m) > 0.1

    frame = np.stack([np.ones(n), xy_m[0].ravel(), xy_m[1].ravel()])
    w = weight.ravel()
    gram = (frame * w) @ frame.T
    proj = np.eye(n) - frame.T @ np.linalg.solve(gram, frame * w)
    want = proj @ raw.T @ raw @ proj.T
    got = maps.reshape(n - 3, -1).T @ maps.reshape(n - 3, -1)
    eps = float(jnp.finfo(built.optics.pupil_xy_m.dtype).eps)
    np.testing.assert_allclose(got, want, rtol=0, atol=1e5 * eps * np.abs(want).max())


@pytest.mark.parametrize("name", ["ote", "si"])
def test_each_wavefront_leaf_drives_its_own_surface(name):
    """The mode leaf moves only the modes and the drift leaf only the drift map.

    Truth source: the stored mode stack (a tensordot) and the colouring operator
    applied to the drift coordinates directly. Tolerance basis: floating-point,
    ``ulps(64, peak)`` (the same products in another order). Fails if: the two
    leaves are swapped or one is ignored (the mutant below passes the drift
    coordinates as the mode coefficients).
    """
    built, _ = _drifted()
    optics = built.optics
    rng = np.random.default_rng(0)
    dtype = optics.pupil_xy_m.dtype
    zero = jnp.zeros((), dtype)
    if name == "ote":
        basis, drift = built.ote_basis, built.ote_drift
        modes_only = lambda c: built.ote_surface(c).opd()  # noqa: E731
        drift_only = lambda w: built.ote_surface(drift_coeffs=w).opd()  # noqa: E731
        stack = basis.B
    else:
        basis, drift = None, optics.si_drift
        stack = optics.si_basis
        modes_only = lambda c: optics._si_opd(  # noqa: E731
            c, jnp.zeros(optics.n_si_drift_coeffs, dtype), zero
        )
        drift_only = lambda w: optics._si_opd(  # noqa: E731
            jnp.zeros(optics.n_si_coeffs, dtype), w, zero
        )
    c = jnp.asarray(rng.standard_normal(stack.shape[0]), dtype)
    w = jnp.asarray(rng.standard_normal(drift.weight.size - drift.n_removed), dtype)
    atol = ulps(64, float(jnp.abs(drift(w)).max()))
    np.testing.assert_allclose(
        modes_only(c), jnp.tensordot(c, stack.astype(dtype), axes=1), rtol=0, atol=atol
    )
    np.testing.assert_allclose(drift_only(w), drift(w), rtol=0, atol=atol)


@pytest.mark.medium(reason="compiles the relay forward and its fwd and rev tangents")
def test_drift_leaf_gradient_through_the_forward():
    """The gradient of the node images in the OTE drift coordinates is exact.

    Tolerance basis: ``check_grads`` at its stated settings (``eps=1e-4``,
    ``atol=rtol=1e-4``) on images scaled to unit mean so the tolerance is not an
    ``atol`` in disguise. Fails if: the drift enters the forward through a path that
    is not differentiable in the coordinates (a host copy, a stop-gradient).
    """
    built, _ = _drifted()
    optics = built.optics
    d = built.ote_drift.weight.size - built.ote_drift.n_removed
    direction = jnp.asarray(np.random.default_rng(0).standard_normal(d) * 10.0 / d**0.5)

    def forward(t):
        surface = built.ote_surface(drift_coeffs=t * direction)
        images = optics.node_fractions(
            nodes_nm=built.quadrature.nodes_nm[0],
            offsets_arcsec=jnp.zeros((1, 2)),
            registration_arcsec=jnp.zeros(2),
            grid=GRID,
            margin_px=0,
            opd_nm=surface.opd(),
            si_coeffs=jnp.zeros(optics.n_si_coeffs),
            si_drift_coeffs=jnp.zeros(optics.n_si_drift_coeffs),
            state=optics.nominal_state(),
        )
        return images.data / images.data.mean()

    t0 = jnp.asarray(5.0)
    assert float(jnp.abs(jax.jacfwd(forward)(t0)).max()) > 1e-3
    check_grads(
        forward, (t0,), order=1, modes=("fwd", "rev"), eps=1e-4, atol=1e-4, rtol=1e-4
    )
