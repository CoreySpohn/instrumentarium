"""IFU geometry selection and optical signs in a unit-magnification relay."""

from dataclasses import replace
from types import SimpleNamespace

import equinox as eqx
import jax.numpy as jnp
import numpy as np
import pytest
from astropy.modeling import models
from hwoutils.constants import arcsec2rad, deg2rad, m2nm, nm2m
from hwoutils.testing import ulps
from optixstuff import Arc, Outline, PixelGrid
from optixstuff.spectral import Band
from physicaloptix import LiveOptics
from physicaloptix.elements import (
    DispersiveScreen,
    ModeBasis,
    PhaseScreen,
    SampledPhaseScreen,
    TabulatedPhaseScreen,
)
from physicaloptix.path import OpticalPath, Stage

from instrumentarium.jwst_optics import telescope
from instrumentarium.nirspec import NIRSpec
from instrumentarium.nirspec_files import nirspec_files, read_nirspec_geometry


def _references(grating="G395H", blocking="F290LP", band_m=(2.87e-6, 5.27e-6)):
    names = nirspec_files(grating)
    table = dict(
        NO=np.arange(30),
        XC=np.arange(30) * 0.1,
        YC=np.zeros(30),
        SIZEX=np.full(30, 0.1),
        SIZEY=np.full(30, 3.0),
    )
    identity = models.Identity(2)
    passthrough = models.Mapping((0, 1), n_inputs=3)
    passthrough.inverse = models.Mapping((0, 1), n_inputs=3)
    blank = models.Polynomial2D(1)
    post = SimpleNamespace(
        linear=identity,
        xpoly=models.Polynomial2D(1, c1_0=1.0),
        ypoly=models.Polynomial2D(1, c0_1=1.0),
        xpoly_distortion=blank,
        ypoly_distortion=blank,
    )
    meta = SimpleNamespace(instrument=SimpleNamespace(filter=blocking, grating=grating))
    refs = dict(
        camera=SimpleNamespace(model=identity),
        collimator=SimpleNamespace(model=identity),
        fpa=SimpleNamespace(
            nrs1_model=identity,
            nrs2_model=(models.Scale(2) | models.Shift(1))
            & (models.Scale(3) | models.Shift(-4)),
        ),
        disperser=SimpleNamespace(
            meta=meta,
            theta_x=1.0,
            theta_y=-2.0,
            theta_z=0.0,
            tilt_y=0.5,
            groovedensity=12000.0,
        ),
        ifuslicer=SimpleNamespace(model=identity, data=table),
        ifupost=SimpleNamespace(**{f"slice_{i}": post for i in range(30)}),
        fore=SimpleNamespace(model=passthrough, meta=meta),
        chromcorr=SimpleNamespace(model=models.Identity(3)),
        ifufore=SimpleNamespace(model=passthrough),
        ote=SimpleNamespace(model=identity),
        wavelengthrange=SimpleNamespace(
            waverange_selector=[f"{blocking}_{grating}"],
            order=[-1],
            wavelengthrange=[list(band_m)],
        ),
    )
    return {names[k]: value for k, value in refs.items()}


@pytest.mark.float64_only(reason="double precision optical reader")
def test_entrance_and_camera():
    """Fails if the chip is reversed once, the filter is wrong, or units leak.

    The synthetic focal plane maps (x,y) to (2x+1, 3y-4). Chip two
    reverses both coordinates about the center of a 2048-square chip.
    Identity fore optics leave the slice axes and sizes unchanged.
    """
    opened = _references()
    g = read_nirspec_geometry(opened)
    assert g.groove_density_per_nm == 12000 * nm2m and g.diffraction_order == -1
    np.testing.assert_array_max_ulp(
        g.wheel_rad, np.array([1.0, -2.0, 0.0, 0.5]) * deg2rad
    )
    # The fifth-order solve spans a full chip. Bound numerical error by
    # 1e-7 pixel, five orders tighter than the optical approximation.
    np.testing.assert_allclose(
        g.chips[1].camera_coefficients[0, [0, 6, 1]],
        [[4095, 6137], [-2, 0], [0, -3]],
        rtol=0,
        atol=1.0e-7,
    )
    np.testing.assert_allclose(
        g.incident_coefficients[7, :3],
        [[0.7, 0], [0.1, 0], [0, 3]],
        rtol=0,
        atol=ulps(128, 3.0),
    )
    np.testing.assert_allclose(
        g.chips[0].camera_coefficients[0, [0, 6, 1]],
        [[0, 0], [1, 0], [0, 1]],
        rtol=0,
        atol=1.0e-7,
    )
    opened[nirspec_files()["fore"]].meta.instrument.filter = "F100LP"
    with pytest.raises(ValueError, match="F290LP"):
        read_nirspec_geometry(opened)


@pytest.mark.float64_only(reason="double precision optical reader")
@pytest.mark.medium(reason="fit the IFU rays and propagate two pupil fields")
def test_tilt_at_the_slicer():
    """Fails if the pupil turns the wrong way or lands half a turn out.

    A negative path gradient is a source in that sky direction. Allow 1% of
    peak intensity for resampling the path at the edge of the pupil.
    """
    files = _references()
    names = nirspec_files()
    files[names["ifuslicer"]].data["XC"] -= 1.45
    files[names["ote"]].model = models.AffineTransformation2D(
        matrix=[[-0.8, -0.6], [-0.6, 0.8]]
    )
    instrument = NIRSpec.from_calibration(files)
    camera = instrument.camera
    nm = camera.geometry.band.center_nm
    diameter_m = 6.5
    x, y = np.asarray(PixelGrid.pupil(64).coordinates()) * diameter_m
    pupil = (np.hypot(x, y) < 2.9).astype(float)

    def image(offset, path=None):
        _, optic = instrument.telescope(pupil, diameter_m, path)
        xy = camera.sky_to_slicer(jnp.asarray(offset), nm)
        field, _ = optic.slicer_field(xy, nm, camera.cells())
        return np.einsum("c,cyx->yx", field.weights, abs(field.data) ** 2)

    sky = (0.09, -0.04)
    path = -(x * sky[0] + y * sky[1]) * arcsec2rad * m2nm
    source = image(sky)
    np.testing.assert_allclose(
        image((0.0, 0.0), path), source, rtol=0, atol=0.01 * source.max()
    )


@pytest.mark.float64_only(reason="double precision optical reader")
@pytest.mark.medium(reason="fit the IFU rays and propagate one pupil field")
def test_part_of_a_grating():
    """Fails if the sampling still serves the blue end of the whole grating.

    The 0.025 arcsec samples of the entrance hold the image of the padded
    pupil only at the wavelengths of the band. Files of another grating and a
    band beyond the calibrated range are refused.
    """
    files = _references("G235H", "F170LP", (1.66e-6, 3.17e-6))
    files[nirspec_files("G235H")["ifuslicer"]].data["XC"] -= 1.45
    files[nirspec_files("G235H")["ote"]].model = models.AffineTransformation2D(
        matrix=[[-0.8, -0.6], [-0.6, 0.8]]
    )
    band = Band(2950.0, 3100.0)
    pupil = np.ones((64, 64))

    def light(instrument, nm):
        _, ota = instrument.telescope(pupil, 6.5)
        field, tail = ota.slicer_field(jnp.zeros(2), nm, instrument.camera.cells())
        return (abs(field.data) ** 2).sum() * field.grid.pixel_area + tail

    path = np.ones((30, 2, 2))
    path[:, 0, 0] = 0
    part = NIRSpec.from_calibration(
        files, grating="G235H", band=band, slice_path_nm=path
    )
    assert part.camera.geometry.band == band
    np.testing.assert_array_equal(part.camera.relay.slice_path_nm, path)
    np.testing.assert_allclose(light(part, band.low_nm), 1.0, rtol=0, atol=1e-6)
    with pytest.raises(ValueError, match="1660 nm"):
        light(NIRSpec.from_calibration(files, grating="G235H"), 3000.0)
    with pytest.raises(ValueError, match="calibrated"):
        read_nirspec_geometry(files, grating="G235H", band=Band(2950.0, 3200.0))
    with pytest.raises(KeyError):
        read_nirspec_geometry(files)


@pytest.mark.float64_only(reason="double precision optical reader")
def test_wheel_sensor_angles():
    """Fails for uncrossed axes, a full reflection angle or a raw sensor difference."""
    files = _references()
    wheel = files[nirspec_files()["disperser"]]
    wheel.gwa_tiltx = SimpleNamespace(
        tilt_model=models.Polynomial1D(2, c2=4), zeroreadings=[2.0]
    )
    wheel.gwa_tilty = SimpleNamespace(tilt_model=models.Scale(8), zeroreadings=[3.0])
    instrument = NIRSpec.from_calibration(files, gwa_tilts=(3.0, 2.0))
    # Reflected beam deflections are +20 and -8 arcsec, respectively.
    nominal = np.array([1.0, -2.0, 0.0, 0.5]) * deg2rad
    expected = nominal + np.array([-4, 10, 0, 0]) * arcsec2rad
    np.testing.assert_array_max_ulp(instrument.camera.geometry.wheel_rad, expected)
    np.testing.assert_array_max_ulp(read_nirspec_geometry(files).wheel_rad, nominal)
    with pytest.raises(ValueError, match="two finite"):
        read_nirspec_geometry(files, gwa_tilts=(np.nan, 0.0))


@pytest.mark.float64_only(reason="live optical path")
def test_pupil_delay():
    """Fails if a mode, a placed entrance or a chromatic path loses its delay."""
    camera = SimpleNamespace(pupil_extent_arcsec=lambda xy: jnp.ones(2))
    instrument = NIRSpec(camera)
    pupil = np.ones((8, 8))
    ota = telescope(pupil, 1.0, None, 0.0, np.eye(2))
    grid = ota.entrance.grid
    ramp = np.eye(8)
    modes = ModeBasis(jnp.asarray(ramp[None]), jnp.array([7.0]))
    phase = PhaseScreen(modes, grid, wavelength_nm=4000.0)
    band = Band(4000.0, 4100.0)
    optics = LiveOptics(ota.entrance, OpticalPath(ota.stages), band, 1.0)
    positions = jnp.zeros((1, 2))

    def delay(screen):
        path = OpticalPath((*ota.stages, Stage("screen", screen)))
        return instrument.pupil_delay_nm(replace(optics, path=path), positions)

    reference = delay(SampledPhaseScreen(7 * ramp, grid))
    assert delay(phase) == reference
    # Between these knots OPD = wavelength - 4000 nm on the diagonal.
    table = TabulatedPhaseScreen(np.stack([0 * ramp, 100 * ramp]), [4000, 4100], grid)
    assert delay(table) == delay(SampledPhaseScreen(4000 * ramp, grid))
    kernel = 2j * np.pi * np.array([[0.0, 1.0]])
    dispersive = DispersiveScreen(
        modes, kernel, [4000.0, 4100.0], grid, wavelength_nm=4000.0
    )
    expected = delay(SampledPhaseScreen(7 * 4100**2 / 100 * ramp, grid))
    np.testing.assert_allclose(
        delay(dispersive), expected, rtol=0, atol=ulps(8, expected)
    )
    edge = (0.5, 0.0)
    mirror = Outline.from_loops([[Arc(edge, edge, (0.0, 0.0))]], unit="m", frame="ote")
    stop = telescope(pupil, 1.0, None, 0.0, np.eye(2), mirror=mirror).entrance
    placed = replace(optics, entrance=stop)
    assert 0 < instrument.pupil_delay_nm(placed, positions) < reference
    unknown = eqx.tree_at(lambda o: o.path.stages[0].op, optics, object())
    with pytest.raises(ValueError, match="inversion"):
        instrument.pupil_delay_nm(unknown, positions)
