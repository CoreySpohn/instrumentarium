"""Anchors for module A in the public telescope frame and its three views."""

import subprocess
import sys

import eyepiece as ep
import matplotlib.pyplot as plt
import numpy as np
import pytest

from instrumentarium import viz
from instrumentarium.layout import footprints, trace_layout, unfolded
from instrumentarium.nircam_layout import nircam_layout


def test_base_import_without_eyepiece():
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; sys.modules['eyepiece']=None; "
            "import instrumentarium, instrumentarium.viz",
        ],
        check=True,
    )


def test_shared_telescope_and_split():
    long = nircam_layout()
    short = nircam_layout("short", wavelength_nm=4400)  # Compare at one wavelength.
    assert long[:14] == short[:14]
    assert long[14]["name"] == "DBS1" and short[14]["name"] == "DBS"
    for key in ("vertex_mm", "axis", "radius_mm", "conic"):
        assert long[14][key] == short[14][key]
    assert long[14]["glass"] == "Si" and short[14]["kind"] == "mirror"
    # NRCA5_FULL, SIAF PRDOPSSOC-072.
    center = trace_layout(long, {"center": (85.926560, -493.502537)})
    assert np.linalg.norm(center[4, 0, 0] - long[4]["vertex_mm"]) < 3
    rows = viz.component_rows(long)
    assert rows[4]["name"] == "POM"
    assert rows[7]["distance_mm"] - rows[4]["distance_mm"] == pytest.approx(
        511.1, abs=0.1
    )
    assert min(row["gap_mm"] for row in rows[1:]) > 0


@pytest.mark.parametrize("arm", ["long", "short"])
def test_mask_focus_and_pupil(arm):
    rows = nircam_layout(arm)
    hits = trace_layout(rows)
    i, _, _, focus = unfolded(rows, hits)
    np.testing.assert_allclose(focus, 50.7, atol=0.2)
    rim, width, shared = footprints(rows, hits)
    stop = next(j for j, r in enumerate(rows) if r["kind"] == "pupil")
    assert shared[i] == 0
    assert shared[stop] == pytest.approx(0.98, abs=0.005)
    if arm == "long":
        assert width[stop] == pytest.approx(31.0, abs=0.1)
    else:
        # Full x or y span of the marginal rays at the detector, in mm.
        assert rows[-1]["name"] == "SWFPA"
        np.testing.assert_allclose(
            np.ptp(rim[-1], axis=1).max(axis=1), [0.60, 0.57], atol=0.02
        )


@pytest.mark.parametrize(
    "draw", [viz.plot_side, viz.plot_unfolded, viz.plot_footprints]
)
@pytest.mark.filterwarnings(
    "ignore:The set_bad function:PendingDeprecationWarning:tol_colors"
)
def test_views_share_axes_without_moving_neighbors(draw):
    fig, (ax, other) = plt.subplots(1, 2, figsize=(24, 7))
    try:
        result = draw(nircam_layout("short"), ax=ax, title="Two stars")
        assert isinstance(result, ep.plot.PlotResult)
        assert result.ax is ax and result.artists.keys() <= ep.plot.ARTIST_KEYS
        assert result.artists["title"].get_text() == "Two stars"
        assert ax.get_position(original=True).width == pytest.approx(
            other.get_position(original=True).width
        )
        assert not other.has_data()
    finally:
        plt.close(fig)
