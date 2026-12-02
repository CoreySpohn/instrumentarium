"""Band integration and finite-pixel anchors for the NIRCam builder (data-free).

Band integration must propagate every wavelength node independently onto one
fixed angular output grid: at a fixed source angle the image centroid stays
put, the diffraction pattern widens in proportion to the wavelength, and a
fixed OPD produces a phase that falls as 1 / wavelength. A shortcut that
reuses one monochromatic pupil field (its OPD phase frozen at one wavelength)
and only rescales the transform, or that converts the source angle at one
wavelength, fails these tests. Every expectation is computed here from
physical primitives (meters, radians, nanometers) with an independent NumPy
direct Fourier sum, never through the builder's own unit conversion.

Detector pixels are integrated once, by summing the ``oversample x
oversample`` output samples inside each pixel (the composite midpoint rule,
and STPSF's ``DET_SAMP`` rule). The check is against pixels integrated
independently by Gauss-Legendre quadrature of the direct Fourier sum: the
midpoint error must fall at the formal second order as the oversampling
doubles, which a second (double) pixel integration or a missing one would
not do.

Identities between exact finite sums use the roundoff budget of their
transform or reduction. Measured float64 residuals are below 1e-14. The
pixel-integration order band [1.8, 2.2] brackets the formal order 2 of the
midpoint rule; the measured orders are listed in that test.
"""

import hashlib
import json
import re
from collections import UserDict
from dataclasses import replace
from decimal import Decimal

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from astropy.io import fits
from conftest import as_image, nircam_config, nircam_inputs, propagate
from hwoutils.numerics import eps
from hwoutils.testing import ulps
from physicaloptix.ifs import pixel_integrate as ifs_pixel_integrate
from physicaloptix.sources import integrate_detector_pixels
from test_band_oracle import nircam_band_image

from instrumentarium import (
    NIRCamBand,
    NIRCamInputs,
)
from instrumentarium.nircam import _Provenance

ARCSEC_TO_RAD = np.pi / (180.0 * 3600.0)
NM_TO_M = 1e-9
DIAMETER_M = 6.5
NPUP = 48


class _ArrayEqual:
    """Hashable, but compares with an array result, as a NumPy wrapper might."""

    def __hash__(self):
        return 1

    def __eq__(self, other):
        return np.zeros(2)


def _pupil_coords(npup):
    """Sample centers in pupil diameters, axis at (npup - 1) / 2."""
    return (np.arange(npup) - (npup - 1) / 2) / npup


def _asymmetric_pupil(npup=NPUP):
    x = _pupil_coords(npup)
    xx, yy = np.meshgrid(x, x)  # rows are y, ascending
    amp = ((xx**2 + yy**2) <= 0.25).astype(float)
    amp[(np.abs(xx) < 0.04) & (yy > 0)] = 0.0  # strut on +y only
    amp[(xx > 0.1) & (yy < -0.1) & (amp > 0)] = 0.5  # gray patch in +x, -y
    return amp


def _asymmetric_opd_nm(npup=NPUP):
    """Non-symmetric OPD, |OPD| < 375 nm (no phase wrap above 750 nm)."""
    x = _pupil_coords(npup)
    xx, yy = np.meshgrid(x, x)
    return 300.0 * yy + 500.0 * xx * yy + 800.0 * xx**3


def _inputs(*, opd_nm=None, **extra):
    return nircam_inputs(
        _asymmetric_pupil(), diameter_m=DIAMETER_M, opd_nm=opd_nm, **extra
    )


def _config(wavelength_nm, det_npix, oversample, scale, **extra):
    return nircam_config(wavelength_nm, scale, det_npix, oversample, **extra)


def _fraction_image(config, inputs):
    """Fraction of entrance-pupil energy per output sample."""
    out, _ = propagate(config, inputs)
    return np.asarray(out.intensity().data) * out.grid.pixel_area


def _direct_field(amp, opd_nm, wavelength_nm, theta_x_rad, theta_y_rad, source):
    """Independent direct Fourier sum in physical units at arbitrary angles.

    The entrance-frame arrays reach the detector reflected in y; a source at
    sky offset ``s`` images at ``theta - s``. The field is scaled to unit
    entrance-pupil energy, so ``|E|**2`` is the energy density per
    (lambda/D)**2 at this wavelength.
    """
    npup = amp.shape[0]
    lam_m = wavelength_nm * NM_TO_M
    x_m = _pupil_coords(npup) * DIAMETER_M
    sx, sy = np.asarray(source) * ARCSEC_TO_RAD
    kx = np.exp(-2j * np.pi * np.outer(np.asarray(theta_x_rad) - sx, x_m) / lam_m)
    ky = np.exp(-2j * np.pi * np.outer(np.asarray(theta_y_rad) - sy, x_m) / lam_m)
    pupil = amp[::-1, :] * np.exp(2j * np.pi * opd_nm[::-1, :] * NM_TO_M / lam_m)
    norm = 1.0 / np.sqrt(np.sum(amp**2) / npup**2)
    return norm * (ky @ pupil @ kx.T) / npup**2


def _output_angles(det_npix, oversample, scale):
    n_out = det_npix * oversample
    step_rad = scale / oversample * ARCSEC_TO_RAD
    return (np.arange(n_out) - (n_out - 1) / 2) * step_rad, step_rad


def _expected_fraction(wavelength_nm, det_npix, oversample, scale, source, opd_nm):
    theta, step_rad = _output_angles(det_npix, oversample, scale)
    field = _direct_field(
        _asymmetric_pupil(), opd_nm, wavelength_nm, theta, theta, source
    )
    cell_lod = step_rad * DIAMETER_M / (wavelength_nm * NM_TO_M)
    return np.abs(field) ** 2 * cell_lod**2


class TestTwoWavelengths:
    """Two wavelengths at one fixed source angle, propagated independently."""

    SCALE = 0.06  # arcsec per detector pixel

    def test_centroid_stays_at_the_source_angle(self):
        """No OPD, so each image is centrosymmetric about the source. The
        source sits (+3, -2) output samples off axis on an odd grid, so a box
        centered on that sample holds a symmetric image and its centroid is
        the source angle at every wavelength. Converting the source offset
        at one wavelength only would move the centroid at the other.

        The two weighted first moments each reduce 21 rows or columns on the
        absolute detector coordinate scale before subtracting the
        center.
        """
        det_npix, oversample = 11, 3
        step = self.SCALE / oversample
        source = (3 * step, -2 * step)
        center = (det_npix * oversample - 1) // 2
        cx, cy = center + 3, center - 2
        half = 10
        yy, xx = np.mgrid[cy - half : cy + half + 1, cx - half : cx + half + 1]
        images = []
        for wavelength_nm in (1800.0, 3600.0):
            config = _config(
                wavelength_nm,
                det_npix,
                oversample,
                self.SCALE,
                source_position_arcsec=source,
            )
            image = _fraction_image(config, _inputs())
            box = image[cy - half : cy + half + 1, cx - half : cx + half + 1]
            centroid = (
                ((box * xx).sum() / box.sum() - center) * step,
                ((box * yy).sum() / box.sum() - center) * step,
            )
            np.testing.assert_allclose(
                centroid,
                source,
                rtol=0,
                atol=float(
                    ulps(2 * (2 * half + 1), np.asarray(center * step, dtype=box.dtype))
                ),
            )
            images.append(image)
        assert np.abs(images[0] - images[1]).max() > 0.1 * images[0].max()

    def test_diffraction_width_scales_with_wavelength(self):
        """With no OPD the energy density per (lambda/D)**2 is one function
        of theta * D / lambda. At twice the wavelength, sample k of a grid
        with pitch s / 2 is therefore sample k + n / 2 of the half-wavelength
        image on a grid with pitch s / 4 (the same angle divided by two).

        Use one rounding per pupil sample in each of the two Fourier sums.
        Their peak sets the absolute scale for cancellation in faint samples.
        """
        det_npix = 10
        long_cfg = _config(3600.0, det_npix, 2, self.SCALE)
        short_cfg = _config(1800.0, det_npix, 4, self.SCALE)
        out_long, _ = propagate(long_cfg, _inputs())
        out_short, _ = propagate(short_cfg, _inputs())
        density_long = np.asarray(out_long.intensity().data)
        density_short = np.asarray(out_short.intensity().data)
        n = density_long.shape[0]
        matched = density_short[n // 2 : n // 2 + n, n // 2 : n // 2 + n]
        np.testing.assert_allclose(
            density_long,
            matched,
            rtol=0,
            atol=float(ulps(2 * NPUP, density_long.max())),
        )

    def test_opd_phase_falls_as_one_over_wavelength(self):
        """The fixed OPD gives phase 2 pi OPD / lambda in the entrance pupil
        (|OPD| < 375 nm, so no wrap at 1800 nm).

        Eight rounding steps cover phase construction, complex exponential,
        phase extraction and conversion back to nanometers.
        The phase ratio has the same eight-step budget in radians.
        """
        opd_nm = _asymmetric_opd_nm()
        lit = _asymmetric_pupil() > 0
        phases = []
        for wavelength_nm in (1800.0, 3600.0):
            config = _config(wavelength_nm, 10, 2, self.SCALE, ote_opd=True)
            _, taps = propagate(config, _inputs(opd_nm=opd_nm), taps=("ote_opd",))
            phase = np.angle(np.asarray(taps["ote_opd"].data))[lit]
            np.testing.assert_allclose(
                phase * wavelength_nm / (2 * np.pi),
                opd_nm[lit],
                rtol=0,
                atol=float(ulps(8, np.abs(opd_nm[lit]).max().astype(phase.dtype))),
            )
            phases.append(phase)
        np.testing.assert_allclose(
            phases[0],
            2 * phases[1],
            rtol=0,
            atol=float(ulps(8, np.abs(phases[0]).max())),
        )


class TestBandImage:
    SCALE = 0.0624
    NODES_NM = (3000.0, 3350.0, 3700.0)
    RAW_WEIGHTS = (2.0, 5.0, 3.0)  # normalized to unit sum by the band image
    SOURCE = (0.13, -0.07)

    @pytest.mark.parametrize(("det_npix", "oversample"), [(11, 3), (8, 2)])
    def test_band_is_the_weighted_sum_of_independent_propagations(
        self, det_npix, oversample
    ):
        """Off-axis source, asymmetric OPD, three nodes: the band image equals
        the weighted sum of independent physical-unit Fourier sums, each at
        its own wavelength, as a fraction of entrance-pupil energy per
        sample. The same sum with the pupil phase frozen at one node (a
        cached monochromatic field) differs by far more than the floor
        (measured 3e-3 of the peak; a monochromatic image 7e-3).

        Use one rounding per pupil sample in each of the two Fourier sums.
        Their peak sets the absolute scale for cancellation in faint samples.

        Args:
            det_npix: Detector pixels per axis.
            oversample: Samples per detector pixel on each axis.
        """
        opd_nm = 3.0 * _asymmetric_opd_nm()
        band = NIRCamBand(wavelengths_nm=self.NODES_NM, weights=self.RAW_WEIGHTS)
        config = _config(
            3350.0,
            det_npix,
            oversample,
            self.SCALE,
            source_position_arcsec=self.SOURCE,
            ote_opd=True,
        )
        optical = nircam_band_image(config, _inputs(opd_nm=opd_nm), band)
        assert optical.reconstruction == "band_limited"
        rebinned = integrate_detector_pixels(optical, oversample)
        assert rebinned.reconstruction == "linear"
        assert integrate_detector_pixels(optical, 1).reconstruction == "band_limited"
        assert (
            integrate_detector_pixels(
                replace(optical, reconstruction="cubic"), oversample
            ).reconstruction
            == "cubic"
        )
        image = np.asarray(optical.data)
        weights = np.asarray(self.RAW_WEIGHTS) / np.sum(self.RAW_WEIGHTS)
        expected = sum(
            w
            * _expected_fraction(
                lam, det_npix, oversample, self.SCALE, self.SOURCE, opd_nm
            )
            for lam, w in zip(self.NODES_NM, weights, strict=True)
        )
        np.testing.assert_allclose(
            image, expected, rtol=0, atol=float(ulps(2 * NPUP, image.max()))
        )
        frozen = sum(
            w
            * _expected_fraction(
                lam,
                det_npix,
                oversample,
                self.SCALE,
                self.SOURCE,
                opd_nm * lam / self.NODES_NM[1],
            )
            for lam, w in zip(self.NODES_NM, weights, strict=True)
        )
        assert np.abs(frozen - expected).max() > 1e-3 * expected.max()
        mono = _expected_fraction(
            self.NODES_NM[1], det_npix, oversample, self.SCALE, self.SOURCE, opd_nm
        )
        assert np.abs(mono - expected).max() > 1e-3 * expected.max()

    def test_each_node_uses_its_own_si_opd(self):
        """Per-node post-mask SI OPDs: node k carries a tilt that moves its
        image by m_k output samples in +x (library convention, exit frame).
        The band image must be the weighted sum of the node images each
        shifted by its own m_k; reusing one node's OPD shifts all alike.

        Use one rounding per pupil sample in each of the two Fourier sums.
        Their peak sets the absolute scale for cancellation in faint samples.
        """
        det_npix, oversample = 10, 2
        nodes = (3000.0, 3600.0)
        shifts = (1, 3)
        weights = (0.4, 0.6)
        step_rad = self.SCALE / oversample * ARCSEC_TO_RAD
        x_m = _pupil_coords(NPUP) * DIAMETER_M
        xx, _ = np.meshgrid(x_m, x_m)
        cube = np.stack([m * step_rad * xx / NM_TO_M for m in shifts])
        band = NIRCamBand(wavelengths_nm=nodes, weights=weights, si_opd_nm=cube)
        config = _config(3350.0, det_npix, oversample, self.SCALE, si_wfe=True)
        inputs = _inputs(si_opd_nm=jnp.zeros((NPUP, NPUP)), si_wavelength_nm=3350.0)
        image = np.asarray(nircam_band_image(config, inputs, band).data)
        n = image.shape[0]
        top = max(shifts)
        expected = np.zeros((n, n - top))
        for lam, w, m in zip(nodes, weights, shifts, strict=True):
            flat = _fraction_image(
                _config(lam, det_npix, oversample, self.SCALE), inputs
            )
            expected += w * flat[:, top - m : n - m]
        np.testing.assert_allclose(
            image[:, top:], expected, rtol=0, atol=float(ulps(2 * NPUP, image.max()))
        )

    def test_monochromatic_si_opd_is_refused_at_other_nodes(self):
        band = NIRCamBand(wavelengths_nm=(3000.0, 3600.0), weights=(0.5, 0.5))
        config = _config(3350.0, 10, 2, self.SCALE, si_wfe=True)
        inputs = _inputs(si_opd_nm=jnp.zeros((NPUP, NPUP)), si_wavelength_nm=3350.0)
        with pytest.raises(ValueError, match="applies at"):
            nircam_band_image(config, inputs, band)

    @pytest.mark.parametrize(
        ("kwargs", "match"),
        [
            ({"wavelengths_nm": (), "weights": ()}, "at least one"),
            ({"wavelengths_nm": (3000.0,), "weights": (0.5, 0.5)}, "must match"),
            (
                {"wavelengths_nm": (0.0,), "weights": (1.0,)},
                r"NIRCamBand wavelengths_nm must be positive; "
                r"wavelengths_nm\[0\] is 0.0",
            ),
            (
                {"wavelengths_nm": (3000.0, 3100.0), "weights": (1.0, -0.1)},
                r"NIRCamBand weights must be nonnegative; weights\[1\] is -0.1",
            ),
            (
                {"wavelengths_nm": (3000.0,), "weights": (0.0,)},
                "NIRCamBand weights must have a positive sum",
            ),
            (
                {
                    "wavelengths_nm": (3000.0, 3100.0),
                    "weights": (0.5, 0.5),
                    "si_opd_nm": np.zeros((3, 4, 4)),
                },
                "slice per node",
            ),
        ],
    )
    def test_band_validation(self, kwargs, match):
        with pytest.raises(ValueError, match=match):
            NIRCamBand(**kwargs)

    @pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
    @pytest.mark.parametrize("position", [0, 1])
    def test_nonfinite_nodes_and_weights_are_refused_by_position(self, bad, position):
        """Fails if a NaN or infinite entry is accepted after a finite one.

        Each entry is checked on its own and the message names its index.
        """
        nodes, weights = [3000.0, 3100.0], [1.0, 1.0]
        nodes[position] = bad
        with pytest.raises(
            ValueError, match=rf"NIRCamBand wavelengths_nm.*\[{position}\]"
        ):
            NIRCamBand(nodes, weights)
        nodes, weights = [3000.0, 3100.0], [1.0, 1.0]
        weights[position] = bad
        with pytest.raises(
            ValueError, match=rf"NIRCamBand weights.*weights\[{position}\]"
        ):
            NIRCamBand(nodes, weights)

    @pytest.mark.parametrize(
        ("nodes", "weights", "field", "entry"),
        [
            ((3000.0, float("nan")), (1.0, 1.0), "wavelengths_nm", "wavelengths_nm[1]"),
            ((3000.0, float("inf")), (1.0, 1.0), "wavelengths_nm", "wavelengths_nm[1]"),
            ((-5.0, 3100.0), (1.0, 1.0), "wavelengths_nm", "wavelengths_nm[0]"),
            ((0.0, 3100.0), (1.0, 1.0), "wavelengths_nm", "wavelengths_nm[0]"),
            ((3000.0, 3100.0), (1.0, float("nan")), "weights", "weights[1]"),
            ((3000.0, 3100.0), (float("inf"), 1.0), "weights", "weights[0]"),
            ((3000.0, 3100.0), (1.0, -0.5), "weights", "weights[1]"),
            ((3000.0, 3100.0), (0.0, 0.0), "weights", "positive sum"),
        ],
    )
    def test_bad_node_table_message_names_the_band(self, nodes, weights, field, entry):
        """Fails if a refusal does not name the band, the field and the entry."""
        with pytest.raises(ValueError, match="NIRCamBand") as caught:
            NIRCamBand(nodes, weights)
        message = str(caught.value)
        assert field in message
        assert entry in message

    @pytest.mark.parametrize(
        ("nodes", "weights"),
        [
            ((3000.0, 3100.0), (1e-50, 1.0)),
            ((1e-50, 3100.0), (1.0, 1.0)),
            ((3000.0, 3100.0), (1e39, 1e39)),
            ((3000.0, 1e39), (1.0, 1.0)),
        ],
    )
    def test_finite_values_outside_float32_range_are_accepted(self, nodes, weights):
        """Fails if a finite entry is refused for the width of the default float.

        The entries are checked as Python floats, so a weight below about 1e-45
        or a value above about 3e38 (which float32 turns into zero or infinity)
        is a valid table.
        """
        band = NIRCamBand(nodes, weights)
        assert tuple(band.wavelengths_nm) == nodes
        assert tuple(band.weights) == weights

    def test_zero_weight_sum_is_refused_before_any_path_is_built(self):
        """Fails if a zero weight sum waits for the band build.

        The band path normalizes by the sum, so the band owns the check and
        refuses at construction, before any node path exists.
        """
        with pytest.raises(ValueError, match="positive sum"):
            NIRCamBand(wavelengths_nm=(3000.0, 3100.0), weights=(0.0, 0.0))


class TestPixelIntegration:
    """Detector pixels integrated once, checked against Gauss-Legendre."""

    WAVELENGTH_NM = 3350.0
    SCALE = 0.0624  # 0.6 lambda/D at 3350 nm for D = 6.5 m
    DET_NPIX = 9
    SOURCE = (0.05, -0.03)

    def _gauss_legendre_pixels(self, order):
        opd_nm = _asymmetric_opd_nm()
        t, w = np.polynomial.legendre.leggauss(order)
        centers = (np.arange(self.DET_NPIX) - (self.DET_NPIX - 1) / 2) * self.SCALE
        half = self.SCALE / 2
        theta = (
            (centers[:, np.newaxis] + half * t[np.newaxis, :]) * ARCSEC_TO_RAD
        ).ravel()
        field = _direct_field(
            _asymmetric_pupil(),
            opd_nm,
            self.WAVELENGTH_NM,
            theta,
            theta,
            self.SOURCE,
        )
        lod_per_rad = DIAMETER_M / (self.WAVELENGTH_NM * NM_TO_M)
        weight = np.tile(w, self.DET_NPIX) * half * ARCSEC_TO_RAD * lod_per_rad
        density = np.abs(field) ** 2 * weight[:, np.newaxis] * weight[np.newaxis, :]
        n = self.DET_NPIX
        return density.reshape(n, order, n, order).sum(axis=(1, 3))

    def _pixels(self, oversample):
        """The blocked and unblocked positive sums each have at most
        bit_length(image.size) pairwise reduction levels.

        Args:
            oversample: Samples per detector pixel on each axis.

        Returns:
            Flux integrated over each detector pixel.
        """
        config = _config(
            self.WAVELENGTH_NM,
            self.DET_NPIX,
            oversample,
            self.SCALE,
            source_position_arcsec=self.SOURCE,
            ote_opd=True,
        )
        image = _fraction_image(config, _inputs(opd_nm=_asymmetric_opd_nm()))
        pixels = np.asarray(integrate_detector_pixels(as_image(image), oversample).data)
        np.testing.assert_allclose(
            pixels.sum(),
            image.sum(),
            rtol=2 * image.size.bit_length() * eps(pixels.dtype),
            atol=0,
        )
        return pixels

    def test_midpoint_pixels_converge_at_second_order(self):
        """Measured (max-norm error / max pixel): q = 2: 3.0e-2, 4: 7.3e-3,
        8: 1.8e-3, 16: 4.5e-4; observed orders 2.04, 2.01, 2.00. The
        quadrature reference is converged: orders 12 and 16 differ by 6e-16
        of the peak pixel. A second pixel integration (a box blur before the
        block sum) or none (point samples) converges to a different image,
        so the error would stall and the order would collapse."""
        reference = self._gauss_legendre_pixels(12)
        check = self._gauss_legendre_pixels(16)
        assert np.abs(reference - check).max() < 1e-12 * reference.max()
        errors = [
            np.abs(self._pixels(q) - reference).max() / reference.max()
            for q in (2, 4, 8, 16)
        ]
        orders = np.log2(np.asarray(errors[:-1]) / np.asarray(errors[1:]))
        assert np.all((orders > 1.8) & (orders < 2.2)), (errors, orders)
        assert errors[-1] < 1e-3

    def test_block_sum_is_q_squared_times_the_ifs_window_mean(self):
        """The detector rule sums energies; ``ifs.pixel_integrate`` averages
        an intensity. On aligned, non-overlapping windows they differ by the
        sample count per pixel exactly (to rounding).

        Each window contains q squared positive summands, allowing one rounding
        per sample.
        """
        q = 4
        image = np.random.default_rng(3).random((12 * q, 12 * q))
        summed = np.asarray(integrate_detector_pixels(as_image(image), q).data)
        mean = np.asarray(ifs_pixel_integrate(jnp.asarray(image), q, q))
        np.testing.assert_allclose(
            summed, q**2 * mean, rtol=q**2 * eps(summed.dtype), atol=0
        )
        np.testing.assert_allclose(
            summed,
            image.reshape(12, q, 12, q).sum(axis=(1, 3)),
            rtol=q**2 * eps(summed.dtype),
            atol=0,
        )

    @pytest.mark.parametrize(("shape", "oversample"), [((9, 9), 2), ((8, 6), 2)])
    def test_rejects_grids_that_do_not_tile_into_pixels(self, shape, oversample):
        with pytest.raises(ValueError):
            integrate_detector_pixels(as_image(np.ones(shape)), oversample)


# --- Reading the band nodes, weights and per-node SI OPDs from a bundle ----


def _sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


NODES_M = (3.2e-6, 3.35e-6, 3.5e-6)
WEIGHTS = (0.3, 0.45, 0.25)


def _write_band_bundle(directory, *, waves_in_header=NODES_M, si=True):
    cube_m = np.stack(
        [np.full((NPUP, NPUP), 1e-8 * (k + 1)) for k in range(len(NODES_M))]
    )
    files = {}
    if si:
        primary = fits.PrimaryHDU(np.zeros((NPUP, NPUP)))
        primary.header["CONTENT"] = "opd"
        primary.header["BUNIT"] = "m"
        support = fits.ImageHDU(np.ones((NPUP, NPUP)), name="SUPPORT")
        support.header["CONTENT"] = "amplitude_transmission"
        cube = fits.ImageHDU(cube_m, name="OPD_F335M_N3")
        cube.header["BUNIT"] = "m"
        for k, wave in enumerate(waves_in_header):
            cube.header[f"WAVE{k}"] = wave
        path = directory / "si_wfe_opd.fits"
        fits.HDUList([primary, support, cube]).writeto(path)
        files["si_wfe_opd"] = {"file": path.name, "sha256": _sha256(path)}
    manifest = {
        "bundle_name": "synthetic-band",
        "configuration": {
            "filter": "F335M",
            "f335m_nodes": {
                "source_spectrum": "synthetic",
                "sets": {
                    "3": {
                        "nlambda": 3,
                        "wavelengths_m": list(NODES_M),
                        "weights": list(WEIGHTS),
                    }
                },
            },
        },
        "bundle_files": files,
    }
    (directory / "manifest.json").write_text(json.dumps(manifest))
    return directory, cube_m


class TestBandFromBundle:
    def test_reads_nodes_weights_and_si_cube(self, tmp_path):
        bundle, cube_m = _write_band_bundle(tmp_path)
        band = NIRCamBand.from_bundle(bundle, 3)
        np.testing.assert_allclose(band.wavelengths_nm, np.asarray(NODES_M) / NM_TO_M)
        np.testing.assert_allclose(band.weights, WEIGHTS)
        np.testing.assert_allclose(np.asarray(band.si_opd_nm), -cube_m / NM_TO_M)
        assert band.provenance["source_spectrum"] == "synthetic"
        assert band.provenance["si_wfe_opd_sha256"] == _sha256(
            tmp_path / "si_wfe_opd.fits"
        )
        leaves = jax.tree_util.tree_leaves(band)
        assert all(isinstance(leaf, jax.Array) for leaf in leaves)
        assert isinstance(hash(band.provenance), int)
        assert float(eqx.filter_jit(lambda b: b.si_opd_nm.sum())(band)) != 0.0

    def test_provenance_traces_once_over_equal_content(self):
        """Fails if equal provenance records hash or compare unequal.

        Truth source: a trace counter under ``eqx.filter_jit``. Three bands
        whose records differ only in key order and list versus tuple trace
        once; a record with other content traces again. The record reads by
        key and spreads with ``**``. Counts are exact.
        """
        traces = []

        @eqx.filter_jit
        def total(band):
            traces.append(None)
            return band.si_opd_nm.sum()

        def band(provenance):
            return NIRCamBand(
                wavelengths_nm=(3300.0,),
                weights=(1.0,),
                si_opd_nm=jnp.zeros((1, 4, 4)),
                provenance=provenance,
            )

        total(band({"k": [1, 2], "s": "x", "files": {"f": {"sha256": "a"}}}))
        total(band({"files": {"f": {"sha256": "a"}}, "s": "x", "k": (1, 2)}))
        total(band({"s": "x", "k": [1, 2], "files": {"f": {"sha256": "a"}}}))
        assert len(traces) == 1
        total(band({"k": [1, 3], "s": "x", "files": {"f": {"sha256": "a"}}}))
        assert len(traces) == 2
        record = band({"s": "x", "files": {"f": {"sha256": "a"}}}).provenance
        assert record["files"]["f"]["sha256"] == "a"
        assert {**record, "t": 1} == {"s": "x", "files": record["files"], "t": 1}

    def test_provenance_equality_hash_and_plain_form(self):
        """Fails if equal records hash or compare unequal, or the plain form
        is not JSON-ready.

        Truth source: the hashing contract of a static field (equal content,
        equal hash and ``==``, from separately built records, so an identity
        hash fails) and the input mapping itself for ``to_dict``. A record is
        never equal to a plain mapping, a ``dict`` or a ``UserDict``, in
        either operand order, so ``{"v": True}`` cannot equal both the ``1``
        record and the ``True`` record (a record that is a ``Mapping``, or
        whose ``__eq__`` defers, fails the ``UserDict`` cases). Scalars of
        different types stay distinct so one record never stands in for
        another under ``jax.jit``. The record still reads by key. Exact
        comparisons, no tolerance.
        """
        content = {"k": [1, 2.5], "s": "x", "n": None, "f": {"b": True, "a": "y"}}
        first = _Provenance(content)
        second = _Provenance(dict(reversed(content.items())))
        assert first is not second
        assert first == second and hash(first) == hash(second)
        assert first != _Provenance({**content, "k": [1, 2.0]})
        for a, b in ((1, 1.0), (1, True), (0.0, -0.0)):
            assert _Provenance({"v": a}) != _Provenance({"v": b})
            # A record equals only a record; a plain mapping compares through
            # to_dict, so no mapping is equal to two records that differ.
            for other in ({"v": b}, UserDict({"v": b})):
                assert _Provenance({"v": a}) != other
                assert other != _Provenance({"v": a})
                assert not other == _Provenance({"v": a})
            assert _Provenance({"v": a}).to_dict() == {"v": a}
        assert first["f"]["a"] == "y" and first.get("absent") is None
        assert "s" in first and list(first.keys()) == sorted(content)
        assert dict(first.items())["s"] == "x" and len(first) == len(content)
        plain = first.to_dict()
        assert plain == content
        assert type(plain["f"]) is dict and type(plain["k"]) is list
        assert json.loads(json.dumps(plain)) == content

    @pytest.mark.parametrize(
        ("provenance", "error", "where"),
        [
            ({"files": {"f": np.arange(3)}}, TypeError, "['files']['f']"),
            ({"check": np.float64(1.0)}, TypeError, "['check']"),
            ({"check": Decimal("NaN")}, TypeError, "['check']"),
            ({"t": [np.datetime64("NaT", "ns")]}, TypeError, "['t'][0]"),
            ({"tags": frozenset({1, 2})}, TypeError, "['tags']"),
            ({"raw": [_ArrayEqual()]}, TypeError, "['raw'][0]"),
            ({"check": {"max": float("nan")}}, ValueError, "['check']['max']"),
            ({"check": {"max": float("inf")}}, ValueError, "['check']['max']"),
            ({"files": {1: "a", "b": "c"}}, TypeError, "['files']"),
        ],
        ids=[
            "ndarray",
            "numpy-scalar",
            "decimal",
            "nat",
            "frozenset",
            "custom-eq",
            "nan",
            "inf",
            "non-str-key",
        ],
    )
    def test_provenance_refuses_values_outside_the_allowlist(
        self, provenance, error, where
    ):
        """Fails if a value outside the allowlist is accepted at construction,
        or the refusal does not name the key path.

        Truth source: the hashing contract of a static field. Only exact
        ``str``, ``bool``, ``int``, finite ``float`` and ``None`` hash and
        compare stably; a NumPy scalar, a ``Decimal``, NaT or a frozenset can
        hold NaN, and a custom ``__eq__`` may not return a bool, so each
        retraces or breaks ``jax.jit``. Keys are strings. The record names
        the key path, and both public constructors report the same message
        (a non-string key next to a string one must not reach JAX's walk of
        the arguments first, which loses the path). Cases are microsecond
        constructions with no compile. No tolerance.
        """
        where = re.escape("provenance" + where)
        with pytest.raises(error, match=where):
            _Provenance(provenance)
        with pytest.raises(error, match=where):
            NIRCamBand(wavelengths_nm=(3300.0,), weights=(1.0,), provenance=provenance)
        with pytest.raises(error, match=where):
            NIRCamInputs(
                pupil_amplitude=np.ones((4, 4)),
                pupil_diameter_m=6.5,
                provenance=provenance,
            )

    def test_subclass_adds_a_static_field_by_keyword(self):
        """Fails if a subclass cannot add a field and set it by keyword.

        Truth source: the generated initializer a subclass of a module gets,
        which takes every declared field by name and fills the left-out ones
        from their defaults. Both public constructors are written out (to
        freeze provenance first), so they must forward the added fields; an
        unknown keyword still raises. Exact comparisons, no compile.
        """

        class Inputs(NIRCamInputs):
            extra: int = eqx.field(static=True, default=0)
            tags: tuple = eqx.field(static=True, default_factory=tuple)

        class Band(NIRCamBand):
            extra: int = eqx.field(static=True, default=0)

        pupil = {"pupil_amplitude": np.ones((4, 4)), "pupil_diameter_m": 6.5}
        inputs = Inputs(**pupil, extra=3, provenance={"s": "x"})
        assert inputs.extra == 3 and inputs.tags == ()
        assert inputs.provenance == _Provenance({"s": "x"})
        assert Inputs(**pupil).extra == 0
        band = Band(wavelengths_nm=(3300.0,), weights=(1.0,), extra=4)
        assert band.extra == 4 and band.weights == (1.0,)
        assert Band((3300.0,), (1.0,)).extra == 0
        with pytest.raises(TypeError, match="unexpected keyword argument 'bogus'"):
            Inputs(**pupil, bogus=1)
        with pytest.raises(TypeError, match="unexpected keyword argument 'bogus'"):
            NIRCamBand(wavelengths_nm=(3300.0,), weights=(1.0,), bogus=1)

    def test_bundle_without_si_gives_no_cube(self, tmp_path):
        bundle, _ = _write_band_bundle(tmp_path, si=False)
        assert NIRCamBand.from_bundle(bundle, 3).si_opd_nm is None

    def test_cube_wavelength_mismatch_fails(self, tmp_path):
        bundle, _ = _write_band_bundle(
            tmp_path, waves_in_header=(3.2e-6, 3.36e-6, 3.5e-6)
        )
        with pytest.raises(ValueError, match="WAVE1"):
            NIRCamBand.from_bundle(bundle, 3)

    def test_missing_node_set_fails(self, tmp_path):
        bundle, _ = _write_band_bundle(tmp_path)
        with pytest.raises(ValueError, match="nlambda = 5"):
            NIRCamBand.from_bundle(bundle, 5)

    def test_checksum_mismatch_fails(self, tmp_path):
        bundle, _ = _write_band_bundle(tmp_path)
        manifest = json.loads((tmp_path / "manifest.json").read_text())
        manifest["bundle_files"]["si_wfe_opd"]["sha256"] = "0" * 64
        (tmp_path / "manifest.json").write_text(json.dumps(manifest))
        with pytest.raises(ValueError, match="sha256"):
            NIRCamBand.from_bundle(bundle, 3)

    def test_refusal_messages_are_exact(self, tmp_path):
        with pytest.raises(FileNotFoundError) as info:
            NIRCamBand.from_bundle(tmp_path, 3)
        assert str(info.value) == f"no manifest.json in bundle directory {tmp_path}"
        bundle, _ = _write_band_bundle(tmp_path)
        cube_path = tmp_path / "si_wfe_opd.fits"
        digest = _sha256(cube_path)
        manifest_path = tmp_path / "manifest.json"
        manifest = json.loads(manifest_path.read_text())
        manifest["bundle_files"]["si_wfe_opd"]["sha256"] = "0" * 64
        manifest_path.write_text(json.dumps(manifest))
        with pytest.raises(ValueError) as info:
            NIRCamBand.from_bundle(bundle, 3)
        assert str(info.value) == (
            f"si_wfe_opd.fits: sha256 {digest} does not match the manifest value "
            + "0" * 64
        )
        cube_path.unlink()
        with pytest.raises(FileNotFoundError) as info:
            NIRCamBand.from_bundle(bundle, 3)
        assert str(info.value) == (
            f"bundle file si_wfe_opd.fits listed in {manifest_path} is missing"
        )

    def test_missing_cube_extension_fails(self, tmp_path):
        bundle, _ = _write_band_bundle(tmp_path)
        manifest_path = tmp_path / "manifest.json"
        manifest = json.loads(manifest_path.read_text())
        sets = manifest["configuration"]["f335m_nodes"]["sets"]
        sets["4"] = sets["3"]
        manifest_path.write_text(json.dumps(manifest))
        with pytest.raises(ValueError) as info:
            NIRCamBand.from_bundle(bundle, 4)
        assert str(info.value) == "si_wfe_opd.fits: no OPD_F335M_N4 extension"
