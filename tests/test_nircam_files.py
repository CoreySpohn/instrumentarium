"""The readers of public files, on files made here."""

import numpy as np
import pytest
from astropy.io import fits
from astropy.table import Table
from optixstuff.spectral import Band

from instrumentarium.jwst_files import _nearest_segment, wss_components
from instrumentarium.nircam_files import (
    nircam_dither_offset,
    nircam_response,
    read_wss_wavefront,
)

WIDTH_M = 6.603464
# The files have the axis of the telescope in cell 127 of 256, the map of the camera
# has it in side / 2.
# The segments by their labels, as (V2, V3) in halves of their spacing of 1.32 m: A1 on
# top, then clockwise as seen on the pupil, with V2 to the right.
INNER = [(0, 2), (2, 1), (2, -1), (0, -2), (-2, -1), (-2, 1)]
OUTER = [(0, 4), (2, 3), (4, 2), (4, 0), (4, -2), (2, -3)]
OUTER += [(-x, -y) for x, y in OUTER]
SENSING = (69.555354, -515.813010)  # NRCA3_FP1
SCIENCE = (107.370063, -405.069029)  # NRCA5_MASK335R
N, PIXEL_M = 64, 6.6 / 64


def _map(side, function, middle):
    x = (np.arange(side) - middle) * WIDTH_M / side
    return function(*np.meshgrid(x, x))


def _labels(x, y, flat_m=1.30):
    """The segment of every place, 0 in the gaps, beyond the rim and on a strut."""
    out = np.zeros(np.shape(x), dtype=int)
    for label, (right, up) in enumerate(INNER + OUTER, 1):
        dx, dy = x - right * 0.66 * np.sqrt(0.75), y - up * 0.66
        sides = [abs(dy), abs(np.sqrt(0.75) * dx + dy / 2)]
        sides.append(abs(np.sqrt(0.75) * dx - dy / 2))
        out[np.max(sides, axis=0) < flat_m / 2] = label
    return np.where((abs(x) < 0.07) & (y > 0), 0, out)


def _wss(function, aperture="NRCA3_FP1", steps_um=0.0):
    """A file of a smooth path plus one step for each segment."""
    primary = fits.PrimaryHDU()
    primary.header["APERNAME"] = aperture
    primary.header["DATE-OBS"] = "2030-01-02T03:04:05"
    labels = _map(256, _labels, middle=127)
    seen = _map(256, function, middle=127) + np.r_[0.0, steps_um * np.ones(18)][labels]
    maps = {"RESULT_PHASE": np.where(labels > 0, seen, 0.0), "PUPIL_MASK": labels}
    return fits.HDUList([primary, *(fits.ImageHDU(v, name=k) for k, v in maps.items())])


def _camera(function, unit="micron"):
    header = fits.Header({} if unit is None else dict(BUNIT=unit))
    header["APERNAME"] = "NRCA3_FP1"
    return fits.HDUList([fits.PrimaryHDU(_map(512, function, middle=256), header)])


def _field_table(defocus):
    """A table where only Noll 4 depends on the field, linearly in x and in y."""
    header = fits.Header(
        dict(
            WFBASIS="Noll Zernikes",
            FIEBASIS="Legendre Polynomials",
            FIEORDER=1,
            NCOEFFIE=3,
            NCOEFWF=6,
            FANGUNIT="degrees",
            OPDUNIT="nm",
            V2SIGN=1,
            V3SIGN=-1,
            V2ORIGIN=0.0,
            V3ORIGIN=-0.125,
            MINXFIE=-10.0,
            MAXXFIE=10.0,
            MINYFIE=-10.0,
            MAXYFIE=10.0,
        )
    )
    # Terms of the series in the order (0, 0), (y, 0), (0, x).
    columns = [np.zeros(3) for _ in range(6)]
    columns[3] = np.array([0.0, defocus[1], defocus[0]])
    table = fits.table_to_hdu(Table(columns, names=[f"z{i + 1}" for i in range(6)]))
    return fits.HDUList([fits.PrimaryHDU(header=header), fits.ImageHDU(), table])


def _read(wss, camera, table, v2v3=SCIENCE):
    return read_wss_wavefront(
        wss,
        camera_at_sensing=camera,
        field_table=table,
        v2v3_arcsec=v2v3,
        n_pupil=N,
        pixel_m=PIXEL_M,
    )


def test_the_wavefront_of_a_date():
    """Fails if a sign, a unit or a term is wrong, or a map is half a cell off.

    Or if a segment takes path from its neighbor, or lies in the wrong place.

    Or if the camera's error of another or an unnamed sensing point is taken off.
    """

    def telescope(x, y):
        return 0.05 * x + 0.02 * y + 1.0

    def camera(x, y):
        return 0.03 * x

    defocus = (40.0, 70.0)
    steps_um = 0.1 * np.cos(np.arange(18) ** 2)
    wss = _wss(telescope, steps_um=steps_um)
    out = _read(wss, _camera(camera), _field_table(defocus))
    x = (np.arange(N) - (N - 1) / 2) * PIXEL_M
    xx, yy = np.meshgrid(x, x)
    rho = np.hypot(xx, yy) / (WIDTH_M / 2)
    # The angles of the two points in the range of the table, v3 turned over.
    step_x, step_y = (
        sign * (a - b) / 600
        for sign, a, b in zip((1, -1), SCIENCE, SENSING, strict=True)
    )
    moved = (defocus[0] * step_x + defocus[1] * step_y) * np.sqrt(3) * (2 * rho**2 - 1)
    path_nm = -1e3 * (telescope(xx, yy) - camera(xx, yy)) - moved
    # Every sample on the mirror, up to the edges of the segments.
    segment = _labels(xx, yy)
    path_nm = path_nm - 1e3 * np.r_[0.0, steps_um][segment]
    lit = segment > 0
    np.testing.assert_allclose(out.opd_nm[lit], path_nm[lit], atol=0.05)
    assert (out.date_obs, out.aperture) == ("2030-01-02T03:04:05", "NRCA3_FP1")
    assert out.reader == "read_wss_wavefront 3"
    parts = wss_components(
        wss,
        camera_at_sensing=_camera(camera),
        field_table=_field_table(defocus),
        v2v3_arcsec=SCIENCE,
        n_pupil=N,
        pixel_m=PIXEL_M,
        continuation=lambda phase: np.full_like(phase, 0.25),
    )
    expected = np.where(parts.support, -250 - np.where(rho <= 1, moved, 0), 0)
    np.testing.assert_allclose(parts.with_camera_nm, expected, atol=0.05)
    corrected = expected + np.where(parts.support, 1e3 * camera(xx, yy), 0)
    np.testing.assert_allclose(parts.opd_nm, corrected, atol=0.05)
    assert parts.support.any() and not parts.support.all()
    with pytest.raises(ValueError, match="sensing point"):
        _read(_wss(telescope, "NRCB1_FP1"), _camera(camera), _field_table(defocus))
    with pytest.raises(ValueError, match="unit None"):
        _read(_wss(telescope), _camera(camera, None), _field_table(defocus))
    other = _camera(camera)
    other[0].header["APERNAME"] = "NRCA1_FP6"
    with pytest.raises(ValueError, match="not at NRCA3_FP1"):
        _read(_wss(telescope), other, _field_table(defocus))
    second = _wss(telescope, "NRCA1_FP6")
    match = _read(second, other, _field_table(defocus))
    assert (match.aperture, match.reader) == ("NRCA1_FP6", "read_wss_wavefront 3")
    del second[0].header["APERNAME"]
    with pytest.raises(ValueError, match="APERNAME"):
        _read(second, other, _field_table(defocus))
    del other[0].header["APERNAME"]
    with pytest.raises(ValueError, match="does not say in APERNAME"):
        _read(_wss(telescope), other, _field_table(defocus))
    changes = {
        "belong to the segment there": [np.flipud, np.fliplr, np.transpose],
        r"moved by \(0, 1\) cells": [lambda a: np.roll(a, 1, axis=1)],
        r"moved by \(-1, 0\) cells": [lambda a: np.roll(a, -1, axis=0)],
    }
    for match, change in ((m, c) for m, some in changes.items() for c in some):
        wrong = _wss(telescope)
        for hdu in wrong[1:]:
            hdu.data = change(hdu.data)
        with pytest.raises(ValueError, match=match):
            _read(wrong, _camera(camera), _field_table(defocus))
    wrong = _wss(telescope)  # only the path is reversed, up to down
    wrong["RESULT_PHASE"].data = wrong["RESULT_PHASE"].data[::-1]
    with pytest.raises(ValueError, match="path outside the segments"):
        _read(wrong, _camera(camera), _field_table(defocus))
    for v2 in (-601.0, 601.0):  # the table ends at 10 arcmin on both sides
        with pytest.raises(ValueError, match=r"outside \[-600.0, 600.0\]"):
            _read(_wss(telescope), _camera(camera), _field_table(defocus), (v2, -400.0))


def test_the_gap_around_a_corner_segment_lies_nearer_to_it():
    """Fails if samples beside the gap from A1 to C1 take the path of the other one.

    In the published pupil that gap goes from 2 mm before halfway to 6 mm behind it, and
    the one from A1 to B1 lies halfway.
    """
    beside_m = np.array([-2.5e-3, 0.5e-3, 5e-3])
    x, y = 0.33 * np.sqrt(3) + beside_m * np.sqrt(0.75), 1.65 + beside_m / 2
    np.testing.assert_array_equal(_nearest_segment(x, y), [1, 1, 8])
    np.testing.assert_array_equal(_nearest_segment(0 * x, 1.98 + beside_m), [1, 7, 7])


def test_the_response_is_the_line_through_the_product_of_the_tables():
    """Fails if a table is left out of the product or its name is lost.

    Or if a wavelength of a table with uneven steps counts by another width.
    """
    w = np.linspace(2900.0, 3900.0, 4001)
    tables = {
        "filter": (w, np.where((w > 2950) & (w < 3750), 0.4, 0.1)),
        "substrate": (w[::7], 0.9 - 1e-4 * (w[::7] - 3000)),
    }
    band = Band(3000.0, 3700.0)
    response, names = nircam_response(tables, band, [3000.0, 3350.0, 3700.0])
    assert names == ("filter", "substrate")
    at = np.linspace(3001.0, 3699.0, 50)
    np.testing.assert_allclose(
        response(at), 0.4 * (0.9 - 1e-4 * (at - 3000)), rtol=2e-3
    )
    falling, _ = nircam_response(
        {"filter": ([3000.0, 3350.0, 3700.0], [1.0, 0.0, 0.0])}, band, [3000.0, 3700.0]
    )
    # The free endpoint minimizes (x-1)^2 + (x/2)^2.
    np.testing.assert_allclose(falling.transmission, [0.8, 0.0])
    # Steps of 100 and 600 nm give the three wavelengths 100, 350 and 600 nm. The free
    # ends minimize 100 (x - 1/2)^2 + 350 (6 x / 7 + y / 7 - 1/2)^2 + 600 y^2.
    uneven, _ = nircam_response(
        {"filter": ([3000.0, 3100.0, 3700.0], [0.5, 0.5, 0.0])}, band, [3000.0, 3700.0]
    )
    np.testing.assert_allclose(uneven.transmission, [337 / 602, 1 / 602])
    with pytest.raises(ValueError, match="cover"):
        nircam_response({"short": (w[w > 3100], w[w > 3100])}, band, [3000.0, 3700.0])
    with pytest.raises(ValueError, match="edges"):
        nircam_response(tables, band, [3100.0, 3700.0])


def test_the_commanded_dither_is_a_pointing_offset():
    """Fails if the offsets are not in mas, x first."""
    offset = nircam_dither_offset({"XOFFSET": 0.020, "YOFFSET": -0.015})
    assert offset == (20.0, -15.0)
