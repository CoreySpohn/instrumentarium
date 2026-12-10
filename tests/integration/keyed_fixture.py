"""The keyed observation fixtures: the NIRCam instrument behind photomancy's forward.

Three assemblies share the helpers here:

- ``rich``: the full test prescription (spiders, a baseline OTE map, a focal mask, a
  Lyot stop, an SI map and support) on a rotated and sheared detector basis, four
  exposures that cross every key (two rolls, two telescope epochs, two stop states,
  two instrument epochs, a target and a reference scene, two crops with fractional
  mask centres and dithers).
- ``clean``: a round pupil behind a larger round stop, no mask and no wavefront
  error, so a direct Fourier sum is a complete oracle of the image.
- ``gaussian``: a Gaussian-apodized pupil, whose point spread function has no wings,
  so a small crop encloses all of the energy and the absolute scale can be checked.
  Its throughput is a ramp, so the nodes carry unequal weights and responses.
"""

import dataclasses
from types import SimpleNamespace

import coronagraphoto as cp
import equinox as eqx
import jax.numpy as jnp
import numpy as np
import optixstuff as ox
from hwoutils.constants import Mearth2kg, Msun2kg
from hwoutils.epoch import Epoch
from optixstuff import (
    InstrumentEpoch,
    InstrumentState,
    Observatory,
    Placement,
    SimplePupil,
    Telescope,
    TelescopeEpoch,
)
from optixstuff.data import ExposureData
from optixstuff.exposure import FramePlan
from optixstuff.grids import Image, Measure, PixelGrid
from photomancy.image import ImageModel, ObservationForward, ObservationTable
from skyscapes.physical_model import BlackbodyPhysicalModel, GridPhysicalModel
from skyscapes.scene import FlatStar, Planet, Scene
from test_nircam_relay import (
    DIAMETER_M,
    NODES_NM,
    NPUP,
    SCALE,
    _inputs,
    _lyot,
    _si_cube,
)

from instrumentarium import (
    NRCALONG_F444W_HEADER,
    MaskSampling,
    NIRCamInputs,
    nircam_instrument,
)

EPOCH = Epoch(2451545.0)
AREA_M2 = 25.0
STAR_PHOT = 1e6  # ph s^-1 m^-2 nm^-1, a flat photon spectrum
FLAT = ((2900.0, 3700.0), (0.7, 0.7))
RAMP = ((2900.0, 3700.0), (0.4, 0.8))
BAND = ox.Band(*NODES_NM)

# The rich detector basis: a 0.13 degree clock, unequal scales and a shear (the SIAF
# kind of map). The clean and Gaussian instruments use a diagonal basis, so the
# pupil axes are the detector axes.
_T = np.deg2rad(0.13)
_ROT = np.array([[np.cos(_T), -np.sin(_T)], [np.sin(_T), np.cos(_T)]])
RICH_BASIS = tuple(map(tuple, _ROT @ np.array([[SCALE, 0.0015], [0.0, 1.01 * SCALE]])))
DIAG_BASIS = ((SCALE, 0.0), (0.0, 1.012 * SCALE))


def crop(shape, centre_xy, basis):
    """A crop-local grid with the header mask centre ``centre_xy`` (col, row)."""
    return PixelGrid(shape, centre_xy[0], centre_xy[1], basis, "arcsec")


def scene(*, separation_arcsec=None, pa_deg=0.0, contrast=0.0, star=None, colour=None):
    """A star, with one face-on companion when ``separation_arcsec`` is given.

    ``pa_deg`` is the companion position angle, north through east. ``colour`` is the
    contrast at the three wavelength knots of the companion model.
    """
    zeros = jnp.zeros(0 if separation_arcsec is None else 1)
    if separation_arcsec is None:
        planets, orbit = (), {}
    else:
        values = jnp.full(3, contrast) if colour is None else jnp.asarray(colour)
        model = GridPhysicalModel(
            jnp.array([2800.0, 3200.0, 3800.0]),
            jnp.array([0.0, 90.0, 180.0]),
            jnp.broadcast_to(values[None, :, None], (1, 3, 3)),
        )
        planets = (Planet(jnp.ones(1), model),)
        orbit = dict(
            a_AU=jnp.atleast_1d(separation_arcsec) * 10.0,
            W_rad=jnp.deg2rad(pa_deg),
            order=(0,),
        )
    return Scene.from_classical(
        FlatStar(flux_phot_per_nm_m2=STAR_PHOT) if star is None else star,
        planets,
        star_mass_Msun=1.0,
        planet_mass_Msun=zeros + Mearth2kg / Msun2kg,
        dist_pc=10.0,
        epoch=EPOCH,
        ra_deg=100.0,
        dec_deg=-20.0,
        e=zeros,
        i_rad=zeros,
        w_rad=zeros,
        M0_rad=zeros,
        epoch_d=0.0,
        **({"a_AU": zeros, "W_rad": zeros, "order": ()} | orbit),
    )


def rich_instrument(header=NRCALONG_F444W_HEADER):
    """The full test prescription behind the NIRCam builder (three nodes)."""
    return nircam_instrument(
        _inputs(),
        BAND,
        header=header,
        lyot_amplitude=_lyot(),
        sampling=MaskSampling(2),
        throughput=FLAT,
        basis_arcsec=RICH_BASIS,
        detector_shape=(24, 24),
        si_map=((2900.0, 3700.0), np.asarray(_si_cube())),
        order=3,
    )


def _centred(npup):
    return (np.arange(npup) - (npup - 1) / 2) / npup


def clean_pupil():
    """The round pupil of 0.3 of the array, as a raster."""
    xx, yy = np.meshgrid(_centred(NPUP), _centred(NPUP))
    return ((xx**2 + yy**2) <= 0.3**2).astype(float)


def clean_instrument(*, header=NRCALONG_F444W_HEADER, band=None, oversample=4):
    """The round pupil behind a stop of 0.45 of the array, nothing else in the path."""
    xx, yy = np.meshgrid(_centred(NPUP), _centred(NPUP))
    inputs = NIRCamInputs(
        pupil_amplitude=jnp.asarray(clean_pupil()),
        pupil_diameter_m=DIAMETER_M,
        lyot_amplitude=jnp.asarray(((xx**2 + yy**2) <= 0.45**2).astype(float)),
    )
    return _plain(inputs, header, band, oversample, DIAG_BASIS, FLAT, (40, 40))


def gaussian_instrument(
    *,
    header=NRCALONG_F444W_HEADER,
    throughput=RAMP,
    sigma=0.12,
    band=None,
    detector_shape=(40, 40),
):
    """A Gaussian pupil amplitude (sigma ``sigma`` of the array) behind a round stop."""
    xx, yy = np.meshgrid(_centred(NPUP), _centred(NPUP))
    r2 = xx**2 + yy**2
    inputs = NIRCamInputs(
        pupil_amplitude=jnp.asarray(np.exp(-r2 / (2 * sigma**2))),
        pupil_diameter_m=DIAMETER_M,
        lyot_amplitude=jnp.asarray((r2 <= 0.48**2).astype(float)),
    )
    return _plain(inputs, header, band, 2, DIAG_BASIS, throughput, detector_shape)


def _plain(inputs, header, band, oversample, basis, throughput, detector_shape):
    return nircam_instrument(
        inputs,
        BAND if band is None else band,
        header=header,
        lyot_amplitude=inputs.lyot_amplitude,
        sampling=MaskSampling(2),
        throughput=throughput,
        basis_arcsec=basis,
        detector_shape=detector_shape,
        order=3,
        oversample=oversample,
    )


def observatory(built):
    """The telescope and the one built instrument."""
    return Observatory(
        Telescope(
            SimplePupil(
                circumscribed_diameter_m=DIAMETER_M, collecting_area_m2=AREA_M2
            ),
            surface=built.baseline_surface(),
        ),
        (built.instrument,),
        None,
    )


def exposure(built, *, roll_deg, offset_mas, time_d=0.0):
    """A single-frame event of the built instrument."""
    return cp.build_exposure(
        (built.band,),
        epoch=EPOCH,
        instrument=built.optics.name,
        time_d=time_d,
        roll_deg=roll_deg,
        offset_mas=offset_mas,
        plan=FramePlan(frame_time_s=100.0, n_frames=1),
    )


def sampling(obs, event, one_scene):
    """The band rule of the event for ``one_scene``; the builder's reads are cleared."""
    built = cp.build_sampling(obs, event, scene=one_scene, order=3, field_lod=0.0)
    return dataclasses.replace(built, reads=())


def measured(grid, event, *, origin_yx=(0, 0)):
    """Placeholder measured data on ``grid`` (the forward reads only its geometry)."""
    ny, nx = grid.shape
    image = Image(jnp.zeros((1, ny, nx)), grid, ("band",), Measure.density("sr"), "MJy")
    return ExposureData(
        image, event, variance=jnp.full((1, ny, nx), 1.0), origin_yx=origin_yx
    )


def assemble(built, scenes, events, rows, *, ote, si, states, grids, origins=None):
    """An ``ImageModel`` with its table, and the measured data, one per exposure.

    ``rows`` are dicts of ``scene``, ``epoch``, ``state`` and ``si_epoch`` names or
    indices; the sampling of a row is that of its scene. ``ote`` and ``si`` are
    coefficient arrays, one per epoch.
    """
    obs = observatory(built)
    name = built.optics.name
    samplings = tuple(sampling(obs, events[0], s) for s in scenes)
    epochs = tuple(
        TelescopeEpoch(built.ote_surface(jnp.asarray(c)), name=f"t{i}")
        for i, c in enumerate(ote)
    )
    instrument_epochs = tuple(
        InstrumentEpoch(jnp.asarray(c), instrument=name, name=f"i{i}")
        for i, c in enumerate(si)
    )
    records = built.optics.nominal_state()
    state_records = tuple(
        InstrumentState(
            Placement(frame=built.optics.outline.frame, shift_m=shift),
            instrument=name,
            outline_digest=records.outline_digest,
            name=f"s{i}",
        )
        for i, shift in enumerate(states)
    )
    table = ObservationTable.from_names(
        [dict(sampling=r["scene"], **r) for r in rows],
        telescope_epochs=epochs,
        states=state_records,
        instrument_epochs=instrument_epochs,
    )
    model = ImageModel(
        tuple(scenes),
        obs,
        tuple(events),
        samplings,
        telescope_epochs=epochs,
        states=state_records,
        instrument_epochs=instrument_epochs,
        optics=(built.optics,),
        table=table,
    )
    origins = origins or [(0, 0)] * len(events)
    data = tuple(
        measured(g, e, origin_yx=o)
        for g, e, o in zip(grids, events, origins, strict=True)
    )
    return model, data


def one_row(built, one_scene, *, roll_deg, offset_mas, grid):
    """A model of one exposure of ``one_scene`` on ``grid``, and its measured data."""
    return assemble(
        built,
        (one_scene,),
        (exposure(built, roll_deg=roll_deg, offset_mas=offset_mas),),
        [dict(scene=0, epoch="t0", state="s0", si_epoch="i0")],
        ote=[np.zeros(built.ote_basis.B.shape[0])],
        si=[np.zeros(built.optics.n_si_coeffs)],
        states=[(0.0, 0.0)],
        grids=[grid],
    )


def forwards(model, data, *, sky_grid=None):
    """One forward per distinct crop grid, with the row numbers it serves."""
    out = []
    for grid in dict.fromkeys(d.image.grid for d in data):
        rows = tuple(i for i, d in enumerate(data) if d.image.grid == grid)
        out.append(
            ObservationForward.from_exposure_data(
                model, rows, [data[i] for i in rows], sky_grid=sky_grid
            )
        )
    return out


def images(model, data, **kwargs):
    """Predicted images of every row in row order: a list of ``(ny, nx)`` arrays."""
    out = {}
    for forward in forwards(model, data, **kwargs):
        for row, image in zip(forward.rows, np.asarray(forward(model)), strict=True):
            out[row] = image[0]
    return [out[i] for i in range(len(data))]


def rich(*, ote_scale=20.0, si_scale=4.0):
    """The four-exposure keyed fixture on the rich instrument: ``SimpleNamespace``.

    Rows 0 and 1 look at the target (a star and a companion) on one crop, at rolls 0
    and 30 degrees and stop states s0 and s1; rows 2 and 3 look at the star alone on
    another crop. The rows read telescope epochs (t0, t0, t1, t1), stop states
    (s0, s1, s0, s1) and instrument epochs (i0, i1, i1, i0), so the instrument epoch
    crosses the telescope epoch.
    """
    built = rich_instrument()
    rng = np.random.default_rng(20261209)
    k_ote = built.ote_basis.B.shape[0]
    k_si = built.optics.n_si_coeffs
    scenes = (
        scene(separation_arcsec=0.14, pa_deg=40.0, contrast=0.2),
        scene(),
    )
    dither = ((11.0, -7.0), (-5.0, 9.0), (3.0, 2.0), (-8.0, 4.0))
    events = tuple(
        exposure(built, roll_deg=roll, offset_mas=offset)
        for roll, offset in zip((0.0, 30.0, 0.0, 30.0), dither, strict=True)
    )
    first = crop((15, 15), (7.3, 6.6), RICH_BASIS)
    second = crop((11, 13), (5.4, 6.2), RICH_BASIS)
    rows = [
        dict(scene=0, epoch="t0", state="s0", si_epoch="i0"),
        dict(scene=0, epoch="t0", state="s1", si_epoch="i1"),
        dict(scene=1, epoch="t1", state="s0", si_epoch="i1"),
        dict(scene=1, epoch="t1", state="s1", si_epoch="i0"),
    ]
    model, data = assemble(
        built,
        scenes,
        events,
        rows,
        ote=ote_scale * rng.normal(size=(2, k_ote)),
        si=si_scale * rng.normal(size=(2, k_si)),
        states=((0.0, 0.0), (0.03, -0.02)),
        grids=(first, first, second, second),
        origins=[(0, 0), (0, 0), (3, 5), (3, 5)],
    )
    return SimpleNamespace(built=built, model=model, data=data)


def position(*, rolls=(0.0, 30.0), dithers=((11.0, -7.0), (-5.0, 9.0))):
    """The clean instrument looking at a bright companion, a target and a reference row
    per roll on one crop (the difference of the two is the companion alone).
    """
    built = clean_instrument(band=ox.Band(3000.0, 3030.0))
    scenes = (scene(separation_arcsec=0.3, pa_deg=55.0, contrast=0.5), scene())
    events, rows = [], []
    for roll, dither in zip(rolls, dithers, strict=True):
        for which in (0, 1):
            # The reference starts a moment later so the two rows are distinguishable.
            events.append(
                exposure(built, roll_deg=roll, offset_mas=dither, time_d=1e-3 * which)
            )
            rows.append(dict(scene=which, epoch="t0", state="s0", si_epoch="i0"))
    grid = crop((29, 29), (14.35, 13.7), DIAG_BASIS)
    model, data = assemble(
        built,
        scenes,
        events,
        rows,
        ote=[np.zeros(built.ote_basis.B.shape[0])],
        si=[np.zeros(built.optics.n_si_coeffs)],
        states=[(0.0, 0.0)],
        grids=[grid] * len(events),
    )
    east, north = scenes[0].positions(jnp.zeros(1))
    return SimpleNamespace(
        built=built,
        model=model,
        data=data,
        rolls=rolls,
        dithers=dithers,
        grid=grid,
        pupil=clean_pupil(),
        east_north=np.array([float(east[0, 0]), float(north[0, 0])]),
    )


def affine_pair(
    *, side=9, noise=0.005, seed=5, planet_radius_rearth=30.0, planet_scale=120.0
):
    """A target row and a reference row on one small Gaussian crop, with noisy data.

    The target scene is a star and a companion, the reference scene the star alone
    (a different flux), one telescope epoch, one stop state and one instrument epoch.
    The data are the prediction at the stated model plus Gaussian noise of ``noise``
    times the peak, with that variance, so a fit of the leaves below is well posed.
    Returns a ``SimpleNamespace`` with the ``model`` at the truth, the measured ``data``
    in row order, the ``forward`` of both rows and the ``sigma`` of the noise.
    """
    built = gaussian_instrument(throughput=RAMP, detector_shape=(24, 24))
    target = scene(separation_arcsec=3.0 * SCALE, pa_deg=40.0, contrast=0.3)
    planet = Planet(
        jnp.asarray([planet_radius_rearth]),
        BlackbodyPhysicalModel(jnp.asarray([1560.0])),
    )
    target = eqx.tree_at(lambda s: s.planets, target, (planet,))
    scenes = (
        target,
        scene(star=FlatStar(flux_phot_per_nm_m2=0.7 * STAR_PHOT)),
    )
    events = (
        exposure(built, roll_deg=0.0, offset_mas=(0.0, 0.0)),
        exposure(built, roll_deg=0.0, offset_mas=(6.0, -4.0), time_d=1e-3),
    )
    rows = [
        dict(scene=0, epoch="t0", state="s0", si_epoch="i0"),
        dict(scene=1, epoch="t0", state="s0", si_epoch="i0"),
    ]
    grid = crop((side, side), ((side - 1) / 2, (side - 1) / 2), DIAG_BASIS)
    model, data = assemble(
        built,
        scenes,
        events,
        rows,
        ote=[np.zeros(built.ote_basis.B.shape[0])],
        si=[np.zeros(built.optics.n_si_coeffs)],
        states=[(0.0, 0.0)],
        grids=[grid, grid],
    )
    model = eqx.tree_at(
        lambda m: m.scenes[0].planets[0].flux_scale,
        model,
        jnp.asarray([planet_scale]),
    )
    forward = forwards(model, data)[0]
    clean = np.asarray(forward(model))[:, 0]
    sigma = noise * float(clean.max())
    rng = np.random.default_rng(seed)
    noisy = clean + sigma * rng.normal(size=clean.shape)
    data = tuple(
        ExposureData(
            Image(
                jnp.asarray(noisy[i])[None],
                grid,
                ("band",),
                Measure.density("sr"),
                "MJy",
            ),
            events[i],
            variance=jnp.full((1, side, side), sigma**2),
            origin_yx=(0, 0),
        )
        for i in range(2)
    )
    return SimpleNamespace(model=model, data=data, forward=forward, sigma=sigma)
