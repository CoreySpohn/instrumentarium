"""NIRISS on mirrors, tables and ramps that are made here."""

import equinox as eqx
import jax.numpy as jnp
import numpy as np
import pytest
from astropy.io import fits
from astropy.table import Table
from coronagraphoto.exposure import Exposure
from coronagraphoto.observation import expected
from coronagraphoto.observatory import Instrument, Observatory, Telescope
from hwoutils.constants import arcmin2arcsec, arcsec2rad, nm2m, two_pi
from optixstuff import Band, FramePlan, Outline, PixelGrid, Pointing, Segment
from optixstuff.light import BandRule
from optixstuff.spectral import Transmission
from scipy.special import erf
from skyscapes.physical_model import GridPhysicalModel
from skyscapes.scene import FlatStar, Planet, Scene
from test_nircam_files import _camera, _field_table, _wss

from instrumentarium import (
    NIS_AMI1,
    NIS_CEN,
    NIRISSInputs,
    niriss_detector,
    niriss_response,
    read_wss_wavefront,
)
from instrumentarium.jwst_files import _nearest_segment, read_ote_opd_nm, read_pupil
from instrumentarium.niriss_optics import (
    niriss_optics,
    si_coefficients_m,
    wheel_outline,
)
from instrumentarium.niriss_readout import niriss_zero_point

pytestmark = pytest.mark.float64_only(reason="exact areas and Fourier sums")
WIDTH_M = 6.603464
STEP = 0.0328  # arcsec, half a pixel
# B4, C2, B5, B2, C1, B6 and C6, as PUPIL_MASK numbers them (Sivaramakrishnan+ 2023).
HOLES = (13, 10, 15, 9, 8, 17, 18)


def _axes(n):
    u = (np.arange(n) - (n - 1) / 2) / n * WIDTH_M
    return np.meshgrid(u, u)


def test_the_seven_holes_lie_on_their_segments():
    """Fails if the mask is mirrored, turned or of another size.

    The path of a segment without a hole cannot be seen, and that of any other can.
    """
    n = 64
    x, y = _axes(n)
    segment = _nearest_segment(x, y)
    inputs = NIRISSInputs(np.ones((n, n)), 0.0, wheel_outline("NRM"), np.zeros((n, n)))
    optic = niriss_optics(
        inputs,
        Band(4200.0, 4400.0),
        ((STEP, 0.0), (0.0, STEP)),
        wheel_shift_m=(0.0, 0.0),
        n_ote_modes=0,
        n_si_modes=0,
    )
    grid = PixelGrid.regular((9, 9), STEP, "arcsec")

    @eqx.filter_jit
    def image(path_nm):
        moved = eqx.tree_at(lambda o: o.path.stage("ote_opd").opd_nm, optic, path_nm)
        return moved.columns(jnp.zeros(2), None, jnp.array([4300.0]), grid).data[0]

    still = image(jnp.zeros((n, n)))
    blind = 800.0 * np.sin(segment + 3 * x) * ~np.isin(segment, HOLES)
    np.testing.assert_allclose(
        image(jnp.asarray(blind)), still, atol=1e-9 * still.max()
    )
    for label in HOLES:
        change = image(jnp.asarray(800.0 * (segment == label))) - still
        assert abs(change).max() > 0.01 * still.max()
    placement = optic.path.stage("pupil_wheel").placement
    area = 7 * np.sqrt(3) / 2 * 0.80**2
    assert float(optic.passed_share(placement)) == pytest.approx(area / WIDTH_M**2)


def test_the_alignment_reference_covers_the_upper_strut():
    """Fails if the disk or a vane of CLEARP is missing, turned or of another width."""
    n = 128
    x, y = (a / WIDTH_M * 7.2 for a in _axes(n))
    grid = PixelGrid.pupil(n)
    share = np.asarray(wheel_outline("CLEARP").shares(grid, pupil_diameter_m=7.2))
    # V3 points down behind the reflection, and the vanes lie on the mirror's struts.
    for degrees, light in ((270, 0), (30, 0), (150, 0), (90, 1), (210, 1), (330, 1)):
        at = 2.0 * np.cos(np.deg2rad(degrees)), 2.0 * np.sin(np.deg2rad(degrees))
        nearest = np.argmin(np.hypot(x - at[0], y - at[1]))
        assert share.ravel()[nearest] == pytest.approx(light)
    mm = WIDTH_M / 39
    disk, half, rim = 6 * mm, 1 * mm, 1.04 * WIDTH_M / 2

    def vane(r):
        return r**2 * np.arcsin(half / r) + half * np.sqrt(r**2 - half**2)

    area = np.pi * (rim**2 - disk**2) - 3 * (vane(rim) - vane(disk))
    assert share.sum() * (7.2 / n) ** 2 == pytest.approx(area)
    assert wheel_outline("F158M") is None
    with pytest.raises(ValueError, match="GR700XD"):
        wheel_outline("GR700XD")


def test_the_image_is_the_fourier_sum_over_the_pupil():
    """Fails if a path has the wrong sign or side, or the light another norm."""
    n, nm = 32, 4300.0
    x, y = (a / WIDTH_M for a in _axes(n))
    a = ((np.hypot(x, y) < 0.46) & (x + y < 0.31)).astype(float)
    path, si = 500 * x - 750 * y, 400 * x * y
    inputs = NIRISSInputs(a, 0.0, wheel_outline("NRM"), path, si)
    optic = niriss_optics(inputs, Band(4100.0, 4500.0), ((STEP, 0.0), (0.0, STEP)))
    grid = PixelGrid.regular((9, 9), STEP, "arcsec")
    seen = optic.columns(jnp.zeros(2), None, jnp.array([nm]), grid).data[0] * STEP**2
    pitch = STEP * arcsec2rad * WIDTH_M / (nm * nm2m)
    wheel = np.asarray(optic.path.stage("pupil_wheel").transmission())
    field = a[::-1] * wheel * np.exp(1j * two_pi * (path[::-1] + si) / nm)
    u = np.arange(n) - (n - 1) / 2
    fourier = np.exp(-1j * two_pi * pitch / n * np.outer(np.arange(-4, 5), u))
    expected = abs(fourier @ field @ fourier.T * pitch / n / np.linalg.norm(a)) ** 2
    np.testing.assert_allclose(seen, expected, atol=1e-10 * expected.max())
    assert optic.modes.names[0] == "ote_z4"
    assert optic.path.stage("si_modes").basis.names[-1] == "nis_z11"
    with pytest.raises(ValueError, match="si_opd_nm"):
        NIRISSInputs(a, 0.0, None, path, si[1:])


def test_a_filter_goes_with_one_setting_of_the_wheels():
    """Fails if a table of another camera or an impossible pair of wheels is taken."""

    def table(name, instrument="NIRISS"):
        columns = [
            fits.Column("WAVELENGTH", "D", unit="Angstrom", array=[30000.0, 40000.0]),
            fits.Column("THROUGHPUT", "D", array=[0.25, 0.75]),
        ]
        hdu = fits.BinTableHDU.from_columns(columns)
        hdu.header.update(INSTRUME=instrument, FILTER=name)
        return hdu

    assert float(niriss_response(table("F356W"), "CLEARP")(3500.0)) == pytest.approx(
        0.5
    )
    assert niriss_response(table("F158M"), "F158M").low_nm == pytest.approx(3000.0)
    for name, pupil in (("F356W", "NRM"), ("F158M", "CLEARP"), ("F430M", "F158M")):
        with pytest.raises(ValueError, match="no exposure"):
            niriss_response(table(name), pupil)
    with pytest.raises(ValueError, match="NIRISS"):
        niriss_response(table("F430M", "NIRCam"), "CLEARP")


def test_a_field_point_outside_the_measured_ones_needs_a_choice():
    """Fails if a path is made up in silence, or that of the wrong place is taken."""
    corners = dict(V2=[0.0, 1.0, 0.0, 1.0], V3=[0.0, 0.0, 1.0, 1.0])  # arcmin
    table = Table(dict(instrument=["NIRISS"] * 4, **corners))
    for i in range(1, 37):
        table[f"Zernike_{i}"] = i * (table["V2"] - 2 * table["V3"])
    inside = si_coefficients_m(table, (0.5 * arcmin2arcsec, 0.25 * arcmin2arcsec))
    np.testing.assert_allclose(inside, 0.0, atol=1e-5)
    beyond = (1.1 * arcmin2arcsec, 0.25 * arcmin2arcsec)
    with pytest.raises(ValueError, match=r"6\.0 arcsec outside"):
        si_coefficients_m(table, beyond)
    edge = si_coefficients_m(table, beyond, outside="edge")
    np.testing.assert_allclose(edge, 0.5 * np.arange(1, 37), rtol=1e-4)


def test_the_files_of_the_telescope():
    """Fails if a unit or sign is wrong, or the parts of a cell are not counted."""
    file = fits.PrimaryHDU(np.full((8, 8), 0.125))
    file.header.update(PUPLSCAL=WIDTH_M / 8, BUNIT="micron", CONTENTS="JWST Pupil")
    np.testing.assert_allclose(read_pupil(file), 0.125)
    table = _field_table((0.0, 0.0))
    table[0].header["INSTR"] = "niriss"
    seen = read_ote_opd_nm(file, field_table=table, v2v3_arcsec=(0.0, 0.0))
    rho2 = np.add.outer(np.linspace(-1, 1, 8) ** 2, np.linspace(-1, 1, 8) ** 2)
    focus = np.where(rho2 <= 1, 31.412664805859624 * np.sqrt(3) * (2 * rho2 - 1), 0.0)
    np.testing.assert_allclose(seen, -125.0 - focus, atol=1e-10)
    file.header["OVERSAMP"] = 16
    file.data[:] = 128.0
    np.testing.assert_allclose(read_pupil(file), 0.5)


@pytest.mark.parametrize(
    ("instrument", "focus_nm"),
    [("NIRISS", -31.412664805859624), ("NIRSpec", -31.469227175636576)],
)
def test_wavefront_transfer_from_nircam(instrument, focus_nm):
    """Fails if a camera is given the focus of the other one, or the wrong table."""
    sensing, science = _field_table((0.0, 0.0)), _field_table((0.0, 0.0))
    sensing[0].header["INSTR"], science[0].header["INSTR"] = "nircam", instrument
    science[2].data.field(3)[0] = 7.0
    n = 32

    def read(sensing):
        return read_wss_wavefront(
            _wss(lambda x, y: x * 0.0 + 1.0),
            camera_at_sensing=_camera(lambda x, y: x * 0.0),
            v2v3_arcsec=(-291.0, -500.0),
            n_pupil=n,
            pixel_m=WIDTH_M / n,
            field_table=science,
            sensing_field_table=sensing,
        ).opd_nm

    focus = np.sqrt(3.0) * (4 / n**2 - 1.0)
    expected = -1000.0 - (7.0 - focus_nm - 11.399957391866572) * focus
    assert read(sensing)[n // 2, n // 2] == pytest.approx(expected)
    with pytest.raises(ValueError, match="NIRCam senses"):
        read(science)
    with pytest.raises(ValueError, match="NIRCam senses"):
        read(None)


def test_a_ramp_has_the_noise_of_its_reads_and_the_dark_of_its_time():
    """Fails if a group is counted wrong, or the star lies on another pixel."""
    detector = niriss_detector(NIS_AMI1, n_groups=2)
    # The four rows of reference pixels below the light are not in the grid.
    assert detector.grid.shape == (76, 80)
    assert (detector.grid.center_x, detector.grid.center_y) == (45, 36)
    plan = FramePlan(2 * NIS_AMI1.frame_time_s, 1)
    dark = jnp.zeros(detector.charge_grid.shape)
    # Two reads: one interval of dark current, and the noise of a difference.
    # The pixels beside the reference pixels lose a little of it to them.
    at_star = detector.read_out(dark, plan)[36, 45]
    np.testing.assert_allclose(at_star, 0.515, rtol=1e-6)
    np.testing.assert_allclose(detector.read_variance(plan), 16.8**2, rtol=1e-6)
    full = detector.read_out(dark + 24000.0, plan)
    assert np.isnan(np.asarray(full)[36, 45])
    # Three groups of four reads: the slope is half the last less the first.
    stamp = niriss_detector(
        NIS_CEN, n_groups=3, pattern="NIS", origin_yx=(1013, 1013), shape=(22, 22)
    )
    assert (stamp.grid.center_x, stamp.grid.center_y) == (10.5, 10.5)
    plan = FramePlan(12 * NIS_CEN.frame_time_s, 1)
    np.testing.assert_allclose(stamp.read_variance(plan), 16.8**2 / 4, rtol=1e-6)
    for wrong in (dict(origin_yx=(0, 0)), dict(shape=(77, 80)), dict(pattern="FAST")):
        with pytest.raises(ValueError, match=r"light|FAST"):
            niriss_detector(NIS_AMI1, n_groups=2, **wrong)


def test_a_star_of_one_jansky_comes_back_as_one():
    """Fails if gain, ramp time, wheel or PHOTMJSR enters twice or not at all.

    The star has as many photons in every nm, and its mean flux density over the counted
    photons is 1 Jy, with h written out. It goes through a square hole in the wheel, and
    the pixels of a ramp are summed in a box up to 6.5 pixels from it. The share of the
    light in there is the product of two integrals of sinc^2, over a box that diffusion
    and coupling have softened. The pipeline's keywords then turn counts/s into Jy. The
    drawn hole is off by 3e-4 at this step, and by a quarter of that at half of it.
    """
    photmjsr, pixar_sr = 1.378929, 1.00918458786252e-13
    low, high, n = 4200.0, 4400.0, 64
    hole_m = 32.5 / n * WIDTH_M
    corners = hole_m / 2 * np.array([(-1, -1), (1, -1), (1, 1), (-1, 1)])
    hole = Outline.from_loops(
        [
            [
                Segment(a, b)
                for a, b in zip(corners, np.roll(corners, -1, 0), strict=True)
            ]
        ],
        unit="m",
        frame="niriss_exit",
    )
    detector = niriss_detector(
        NIS_AMI1,
        n_groups=4,
        origin_yx=(28, 33),
        shape=(25, 25),
        dark_e_per_read=0.0,
        full_well_e=None,
    )
    band, curve = Band(low, high), Transmission([low, high], [0.4, 0.8])
    optic = niriss_optics(
        NIRISSInputs(np.ones((n, n)), 0.0, hole),
        band,
        detector.grid.basis,
        wheel_shift_m=(0.0, 0.0),
    )
    gain = niriss_zero_point(
        photmjsr,
        pixar_sr,
        detector,
        curve,
        stop_at_calibration=optic.path.stage("pupil_wheel").placement,
    )
    nm = np.linspace(low, high, 201)
    counted = np.interp(nm, [low, high], [0.4, 0.8])
    counted /= counted.sum()
    photons_per_s_m2_nm = 1e-26 / 6.62607015e-34 * np.sum(counted / nm)

    table = [4100.0, 4300.0, 4500.0], [0.0, 90.0, 180.0]
    dark = GridPhysicalModel(
        *map(jnp.array, table), jnp.zeros((1, 3, 3)), held="linear"
    )
    still = dict.fromkeys(("e", "i_rad", "W_rad", "w_rad", "M0_rad"), 0.0)
    scene = Scene.from_classical(
        FlatStar(photons_per_s_m2_nm),
        Planet(jnp.ones(1), dark),
        star_mass_Msun=1.0,
        planet_mass_Msun=0.0,
        dist_pc=10.0,
        a_AU=jnp.array([5.0]),
        dust_free=True,
        **still,
    )
    camera = Instrument(optic, "array", BandRule.from_band(band, order=4), gain)
    read_s = NIS_AMI1.frame_time_s
    exposure = Exposure(
        "one",
        target="star",
        instrument="F430M",
        start_s=0.0,
        pointing=Pointing(0.0, [0.0, 0.0]),
        plan=FramePlan(4 * read_s, 1),
    )
    observatory = Observatory(Telescope(25.4), {"array": detector}, {"F430M": camera})
    image = np.asarray(expected({"star": scene}, observatory, exposure)[0].data)
    y, x = round(detector.grid.center_y), round(detector.grid.center_x)
    box = image[y - 6 : y + 7, x - 6 : x + 7]
    assert box.argmax() == box.size // 2

    sigma, beside = 0.0202 / 0.065657, 0.0044  # pixels, and the share of a neighbor
    at, step = (9 * v for v in np.polynomial.legendre.leggauss(200))

    def soft_box(px):
        return (
            erf((6.5 + px) / np.sqrt(2) / sigma) + erf((6.5 - px) / np.sqrt(2) / sigma)
        ) / 2

    weight = (1 - 2 * beside) * soft_box(at)
    weight += beside * (soft_box(at - 1) + soft_box(at + 1))
    inside = np.ones(len(nm))
    for pixel_arcsec in np.diag(detector.grid.basis):
        per_pixel = hole_m * pixel_arcsec * arcsec2rad / (nm[:, None] * nm2m)
        inside *= np.sinc(at * per_pixel) ** 2 * per_pixel @ (weight * step)
    share = counted @ inside
    assert 0.8 < share < 0.95
    # The slope spans the three steps from the first group to the last.
    counts_per_s = box.sum() / 1.61 / (3 * read_s)
    jy = counts_per_s * photmjsr * 1e6 * pixar_sr / share
    assert abs(jy - 1) < 1e-3
