"""G395H image slicer with two science detectors.

Frames and signs
----------------
Source angles are V2 and V3 in arcsec from the IFU reference at midband.
A positive pointing is subtracted from all sources. The rectified focal
axes are across and along a slice. The telescope builder aligns the pupil.
Columns and rows are zero based. The calibration reverses both NRS2 axes
once. Wavelength increases toward larger science columns on both chips.
"""

from collections.abc import Callable, Mapping, Sequence
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from coronachrome import Sampling, SlicerSpectrograph, TraceGeometry
from coronachrome.slicer import _apply, _finish, _integrate, _Patches, _plans, _pullback
from hwoutils.constants import rad2deg
from hwoutils.conversions import arcsec_to_lambda_d
from hwoutils.leaves import HostTable, as_float64, canonical, refuse_if
from hwoutils.memory import DEFAULT_MAX_BYTES, admit
from hwoutils.numerics import roundoff
from hwoutils.short_read import ShortRead
from jaxtyping import Array
from optixstuff.grids import PixelGrid
from optixstuff.light import BandRule, FocalField
from physicaloptix import PointSource, SlicerRelay
from physicaloptix.live import LiveOptics

from instrumentarium.jwst_optics import relay, telescope
from instrumentarium.nirspec_files import read_nirspec_geometry


class SlicerResponse(eqx.Module):
    """Unit-count patches tied to a fixed optical state and spectral grid.

    Build with NIRSpec.response. Each direction adds a slope and curvature
    per patch. Only the spectra and trial coefficients may vary at use.
    """

    reference: tuple
    bins_nm: HostTable = eqx.field(static=True)
    plan: tuple = eqx.field(static=True)
    sections: tuple


class NIRSpec(eqx.Module):
    """G395H IFU with equal initial slice paths and clear geometric slits.

    The rectangular mirror widths are projected onto the primary. Both
    the mirror and grating widths are assumptions. Both can be fitted.
    """

    camera: SlicerSpectrograph

    @classmethod
    def from_calibration(cls, files: Mapping[str, Any], **sampling):
        """Build both chips from the open models listed in nirspec_files."""
        return cls.from_geometry(read_nirspec_geometry(files), **sampling)

    @classmethod
    def from_geometry(
        cls, geometry: TraceGeometry, *, mirror_width_m=(16.6, 7.9), **sampling
    ):
        """Use a fitted geometry. Override any sampling choice by keyword."""
        zero = np.zeros((30, 2))
        relay = SlicerRelay(
            mirror_width_m=np.broadcast_to(mirror_width_m, zero.shape),
            mirror_center_m=zero,
            walk_m=zero,
            slice_ramp_nm=zero[..., None],
            slice_piston_nm=np.zeros(30),
        )
        settings = dict(
            grid=PixelGrid.regular((226, 226), 0.025, "arcsec"),
            slice_quadrature=(276, 40),
            slit_quadrature=(128, 40),
            grating_shape=(5376, 240),
            pitch_arcsec=(0.02, 0.04),
            deposit=ShortRead(0.29, (112, 40), margin=8),
            read=ShortRead(0.29, (224, 160), points=8, margin=8),
            box=(51, 29),
            samples=5,
        )
        return cls(
            SlicerSpectrograph(geometry, relay, Sampling(**(settings | sampling)))
        )

    def pupil_angle_deg(self):
        """Rotation from V2,V3 before the telescope's reflection of pupil y."""
        mid = self.camera.geometry.band.center_nm
        jac = jax.jacfwd(self.camera.sky_to_slicer)(jnp.zeros(2), mid)
        (a, b), (c, d) = jac
        det = a * d - b * c
        # The second column of the inverse is (-b, a) / det.
        angle = jnp.arctan2(b / det, -a / det) * rad2deg
        return refuse_if(det >= 0, angle, "expected negative IFU parity")

    def telescope(self, pupil, diameter_m, opd_nm=None, *, n_ote_modes=0):
        """Orient a V2,V3 pupil and its path for expose, preserving all four corners.

        Return the rotation in degrees and live optics. The input is a
        square amplitude raster spanning diameter_m, with positive rows
        toward V3. The optical path in nm uses the same axes.
        """
        angle = float(self.pupil_angle_deg())
        n = len(pupil)
        pad = int(np.ceil(n * (np.sqrt(2) - 1) / 2))
        amplitude = np.pad(pupil, pad)
        path = None if opd_nm is None else np.pad(opd_nm, pad)
        ota = telescope(
            amplitude, diameter_m * len(amplitude) / n, path, angle, np.eye(2)
        )
        return angle, relay(
            ota,
            [],
            ota.amplitude,
            self.camera.geometry.band,
            n_ote_modes=n_ote_modes,
            n_si_modes=0,
            si_prefix="ifu",
            point_star_arcsec=0.0,
        )

    def pupil_delay_nm(self, optics, positions_arcsec):
        """Bound the delay of the illuminated pupil over all source directions.

        The support of the pupil at each corner of the field of relative
        angles bounds every interior direction, even for a clipped pupil.
        Include chromatic drift and its derivative in reciprocal wavelength.
        """
        c = self.camera
        b = c.geometry.band
        centers, size, _ = c.geometry._layout()

        def source(nm):
            return jax.vmap(lambda xy: c.sky_to_slicer(xy, nm))(positions_arcsec)

        def reach(nm):
            at, speed = jax.jvp(source, (nm,), (jnp.ones_like(nm),))
            return abs(at - nm * speed).max(0)

        radius = (abs(centers) + size / 2).max(0) + jax.vmap(reach)(
            jnp.linspace(b.low_nm, b.high_nm, 65)
        ).max(0)
        x, y = optics.pupil_axes_m()
        # Maximize over both signs of each angular coordinate. The
        # illuminated pupil can have a hole or be asymmetric.
        support = radius[0] * abs(x) + radius[1] * abs(y[:, None])
        width = 2 * jnp.where(abs(optics.entrance.data) > 0, support, 0.0).max()
        delay = arcsec_to_lambda_d(width, 1.0, 1.0)
        for stage in optics.path.stages:
            if hasattr(stage.op, "opd_nm"):
                delay += jnp.ptp(stage.op.opd_nm)
        if optics.modes is not None:
            delay += jnp.ptp(optics.modes.opd())
        return delay

    def expose(
        self,
        optics: tuple[float, LiveOptics],
        sources: Sequence[PointSource],
        rule: BandRule | np.ndarray,
        *,
        pointing_arcsec=(0.0, 0.0),
        lines=False,
        plan=None,
        response: SlicerResponse | None = None,
        steps: Array | None = None,
    ):
        """Return expected electrons on NRS1 and NRS2 and the shared optical budget.

        Build the pupil with this instrument's telescope method.
        Each point's flux times spectral_weights gives electrons per bin
        before the slicer. Include area, efficiency, duration and bin width
        once. Supply a BandRule for continuous spectra or lines=True with
        discrete wavelengths in nm. Background and pixel status belong
        to the detector. A response replaces propagation for fixed optics.
        With steps, add its directional derivatives and report the largest
        estimated second-order correction in units of photon noise (one
        electron floor). Mixed second derivatives are omitted.
        """
        positions, counts = self._inputs(optics, sources, pointing_arcsec)
        if response is not None:
            if plan is None:
                plan = response.plan
            bins, counts, plan = self.camera._spectrum(rule, counts, lines, 0, plan)
            if plan != response.plan or HostTable(bins) != response.bins_nm:
                raise ValueError("stale response for wavelength grid or plan")
            same = eqx.tree_equal(response.reference, (self, optics[1], positions))
            counts = refuse_if(jnp.logical_not(same), counts, "stale optical response")
            return _reuse(self.camera, response, counts, steps)
        if steps is not None:
            raise ValueError("trial steps require a response")
        fields = eqx.Partial(_incident, self.camera, optics[1], positions)
        delay = self.pupil_delay_nm(optics[1], positions)
        frames, budget = self.camera.band_image(
            fields, rule, counts, lines=lines, pupil_delay_nm=delay, plan=plan
        )
        return dict(zip(("NRS1", "NRS2"), frames, strict=True)), budget

    def _inputs(self, optics, sources, pointing_arcsec):
        angle, _ = optics
        if not sources or any(s.spectral_weights is None for s in sources):
            raise ValueError("supply the expected electrons in every spectral bin")
        positions = jnp.stack([s.position_arcsec for s in sources]) - jnp.asarray(
            pointing_arcsec
        )
        counts = jnp.stack([s.flux * s.spectral_weights for s in sources], axis=1)
        counts = refuse_if(
            abs(self.pupil_angle_deg() - angle) > roundoff(180.0, n_ops=32),
            counts,
            "reorient telescope after sky calibration change",
        )
        return positions, as_float64(counts)

    def _fit(self, optics, sources, rule, pointing_arcsec, lines, plan):
        positions, counts = self._inputs(optics, sources, pointing_arcsec)
        ota = optics[1]
        delay = self.pupil_delay_nm(ota, positions)
        bins, counts, plan = self.camera._spectrum(rule, counts, lines, delay, plan)
        modes = None if ota.modes is None else ota.modes.coeffs
        params = (
            jnp.zeros(2),
            modes,
            self.camera.geometry.wheel_rad,
            self.camera.relay.slice_piston_nm,
        )
        return positions, counts, bins, plan, params, delay

    def response(
        self,
        optics: tuple[float, LiveOptics],
        sources: Sequence[PointSource],
        rule: BandRule | np.ndarray,
        *,
        pointing_arcsec=(0.0, 0.0),
        lines=False,
        plan=None,
        directions: tuple = (),
        storage: str = "float64",
        max_bytes: int | None = DEFAULT_MAX_BYTES,
    ) -> SlicerResponse:
        """Project unit spectra once for repeated calls to expose.

        Each direction is a tuple of increments in pointing (arcsec),
        mode coefficients (nm, None without modes), wheel angles (rad)
        and reflected pistons (nm). max_bytes limits the stored arrays,
        excluding temporary work. Only patches may use float32 storage.
        """
        positions, counts, bins, plan, params, delay = self._fit(
            optics, sources, rule, pointing_arcsec, lines, plan
        )
        if storage not in ("float32", "float64"):
            raise ValueError("store patches in float32 or float64")
        s = self.camera.sampling
        n = len(self.camera.geometry.apertures_m)
        factor = counts.shape[1] * (1 + 2 * len(directions))
        start = size = 0
        for which, stop, _ in plan:
            patch = n * (8 + np.prod(s.box) * np.dtype(storage).itemsize)
            size += (stop - start) * (40 + len(which) * patch)
            start = stop
        admit(int(size * factor), max_bytes, "spectral response")
        sections = []
        for which, ix, stencil in _plans(self.camera, bins, plan, delay):
            for xy in positions:
                build = eqx.Partial(_build, self.camera, optics[1], xy)

                def tables(p, build=build, which=which, ix=ix, stencil=stencil):
                    model, fields = build(p)
                    return _integrate(
                        model, which, fields, counts[ix, :1], *stencil, store=True
                    )

                derivatives = []
                for direction in directions:
                    d = jax.tree.map(as_float64, direction)

                    def first(p, d=d, tables=tables):
                        return jax.jvp(tables, (p,), (d,))

                    (base, slope), (_, curvature) = jax.jvp(first, (params,), (d,))
                    derivatives.extend((slope, curvature))
                if not directions:
                    base = tables(params)
                parts = []
                for frames, book in (base, *derivatives):
                    patches = tuple(
                        _Patches(start, canonical(value, precision=storage))
                        for (start, _), (_, value) in zip(base[0], frames, strict=True)
                    )
                    parts.append((patches, book))
                sections.append(tuple(parts))
        return SlicerResponse(
            (self, optics[1], positions), HostTable(bins), plan, tuple(sections)
        )

    def value_and_grad(
        self,
        loss: Callable,
        optics: tuple[float, LiveOptics],
        sources: Sequence[PointSource],
        rule: BandRule | np.ndarray,
        *,
        pointing_arcsec=(0.0, 0.0),
        lines=False,
        plan=None,
    ):
        """Evaluate a scalar loss of the chip dictionary and its full gradient.

        Return (loss, images, budget) and slopes in pointing arcsec, mode
        nm, wheel radians, reflected piston nm and incident electrons
        (bins, sources). Use None for the mode slope without modes.
        """
        positions, counts, bins, plan, params, delay = self._fit(
            optics, sources, rule, pointing_arcsec, lines, plan
        )
        fields = eqx.Partial(_incident, self.camera, optics[1], positions)
        plans = tuple(_plans(self.camera, bins, plan, delay))
        signed, sums = self.camera._signed(fields, counts, plans)

        def objective(frames):
            finished, budget = _finish(
                frames, counts.sum(), sums, self.camera.sampling.power_tolerance
            )
            images = dict(zip(("NRS1", "NRS2"), finished, strict=True))
            return loss(images), (images, budget)

        (value, (images, budget)), adj = jax.value_and_grad(objective, has_aux=True)(
            signed
        )
        total = jax.tree.map(jnp.zeros_like, params)
        spectrum = jnp.zeros_like(counts)
        for which, ix, stencil in plans:
            for j, xy in enumerate(positions):
                build = eqx.Partial(_build, self.camera, optics[1], xy)
                update, wheel, flux = _pullback(
                    build,
                    params,
                    which,
                    counts[ix, j : j + 1],
                    stencil,
                    tuple(adj[i] for i in which),
                )
                dp, dm, dw, dz = update
                total = jax.tree.map(jnp.add, total, (dp, dm, dw + wheel, dz))
                spectrum = spectrum.at[ix, j : j + 1].set(flux)
        return (value, images, budget), (*total, spectrum)


def _build(camera, optics, xy, params):
    """Vary one source's optics at fixed wavelengths and chip assignments."""
    shift, modes, wheel, pistons = params
    model = eqx.tree_at(
        lambda m: (m.geometry.wheel_rad, m.relay.slice_piston_nm),
        camera,
        (wheel, pistons),
    )
    if modes is not None:
        optics = eqx.tree_at(lambda o: o.modes.coeffs, optics, modes)
    return model, eqx.Partial(_incident, model, optics, (xy - shift)[None])


def _reuse(camera, response, counts, steps):
    """Accumulate signed patches before applying the single exposure clip."""
    chips = camera.geometry.chips
    frames = [jnp.zeros(c.shape) for c in chips]
    totals = jnp.zeros(7)
    terms = (len(response.sections[0]) - 1) // 2
    if steps is not None:
        steps = as_float64(steps)
        if steps.shape != (terms,) or not terms:
            raise ValueError("give a coefficient per response direction")
        errors = [jnp.zeros_like(a) for a in frames]
    start = part = 0
    for which, stop, _ in response.plan:
        for j in range(counts.shape[1]):
            flux = counts[start:stop, j : j + 1]
            series = response.sections[part]
            part += 1
            for k, (patches, book) in enumerate(series):
                if k and steps is None:
                    break
                scale = 1 if not k else steps[(k - 1) // 2]
                curvature = k > 0 and k % 2 == 0
                if not curvature:
                    totals = totals.at[:5].add(
                        scale * jnp.einsum("bs,bsj->j", flux, book)
                    )
                for i, patch in zip(which, patches, strict=True):
                    image, window, beside = _apply(patch, flux, chips[i].shape)
                    if curvature:
                        errors[i] += 0.5 * scale**2 * abs(image)
                    else:
                        frames[i] += scale * image
                        totals = totals.at[5:].add(scale * jnp.stack([window, beside]))
        start = stop
    frames, budget = _finish(
        tuple(frames), counts.sum(), totals, camera.sampling.power_tolerance
    )
    if steps is not None:
        budget["trial_sigma"] = jnp.stack(
            [
                (e / jnp.sqrt(jnp.maximum(a, 1))).max()
                for e, a in zip(errors, frames, strict=True)
            ]
        ).max()
    return dict(zip(("NRS1", "NRS2"), frames, strict=True)), budget


def _incident(camera, optics, positions, nm):
    """Measure the finite-grid loss from a separate pupil propagation."""
    grid = camera.cells()
    wide = PixelGrid.regular(
        tuple(n + 2 for n in grid.shape),
        grid.step,
        "arcsec",
        center=(grid.center_x + 1, grid.center_y + 1),
    )

    def point(position):
        xy = camera.sky_to_slicer(position, nm)
        light = optics.focal_field(xy, None, nm, grid)
        pupil, focus, _ = optics._exit_field(
            optics.path, optics._incident()[0], xy, nm, wide, optics._opd_nm(), None
        )
        reference = focus.evaluate(pupil, nm).data[1:-1, 1:-1]
        return light, pupil.energy() - (abs(reference) ** 2).sum() * grid.pixel_area

    fields, tail = eqx.filter_vmap(point)(positions)
    if fields.data.shape[1] != 1:
        raise ValueError("supply a scalar telescope path per point")
    field = FocalField(
        fields.data[:, 0],
        fields.weights[:, 0],
        jnp.bitwise_or.reduce(fields.status, 0),
        grid,
        fields.cutoff,
    )
    return field, tail
