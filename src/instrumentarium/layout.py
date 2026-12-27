"""Ray coordinates and beam measurements for a table of optical surfaces.

Use the telescope frame with light incident along -z, +V2 along x and
+V3 along -y. An optional group named "pick-off" starts the instrument
view. Mark the telescope image region with the "focal_mask" stage.
"""

import numpy as np
from hwoutils.constants import two_pi
from hwoutils.conversions import arcsec_to_rad
from physicaloptix.viz import ray_crossing, trace_surfaces, unfold

# SIAF PRDOPSSOC-072, NRCA5 aperture reference coordinates, in arcsec.
MASKS = {"MASK335R": (107.370, -405.069), "MASK430R": (87.328, -405.046)}
_ANGLE = np.arange(72) * (two_pi / 72)
_RIM = np.column_stack((np.cos(_ANGLE), np.sin(_ANGLE)))


def trace_layout(rows, fields_arcsec=MASKS):
    """Trace the center, half-radius points and rim of a circular pupil.

    Args:
        rows: Ordered surface dictionaries as in nircam_layout.
            The first row sets the entrance outer_radius_mm.
        fields_arcsec: Mapping from field labels to (V2, V3) in arcseconds.

    Returns:
        Hits in mm with axes (surface, field, ray, xyz). Ray zero is central,
        followed by half-radius points along +x, +y, -x, -y and 72 rim points.
    """
    diameter_mm = 2 * rows[0]["outer_radius_mm"]
    pupil = np.vstack(([0, 0], _RIM[::18] / 2, _RIM)) * (diameter_mm / 2)
    xy = np.sin(arcsec_to_rad(np.array(list(fields_arcsec.values())))) * [1, -1]
    d = np.column_stack((xy, -np.sqrt(1 - np.sum(xy**2, axis=1))))[:, None]
    start = np.column_stack((pupil, np.zeros(len(pupil)))) + rows[0]["vertex_mm"]
    start = start - diameter_mm * d
    surfaces = [
        (s["vertex_mm"], s["axis"], s["radius_mm"], s["conic"], s["index_after"])
        for s in rows
    ]
    return trace_surfaces(start, d, surfaces)[0]


def unfolded(rows, hits):
    """Unfold the horizontal fan and locate the first image after the pick-off.

    Args:
        rows: Ordered surface dictionaries.
        hits: Output of trace_layout.

    Returns:
        Pick-off row index, path lengths from it, projected fan positions,
        and each field's marginal-ray crossing distance, all lengths in mm.
        Without a focal mask the crossing array is empty.
    """
    start = next((i for i, row in enumerate(rows) if row["group"] == "pick-off"), 0)
    fan, distance = unfold(
        hits[:, :, [0, 1, 3, 5, 41]], [r["kind"] == "mirror" for r in rows]
    )
    fan[..., 0] -= distance[start]
    distance -= distance[start]
    crossings = []
    if any(row["stage"] == "focal_mask" for row in rows):
        for a, b in zip(fan[start], fan[start + 1], strict=True):
            crossings.append(
                ray_crossing((a[-2], b[-2] - a[-2]), (a[-1], b[-1] - a[-1]))[0]
            )
    return start, distance, fan, np.array(crossings)


def footprints(rows, hits):
    """Project each rim into the plane tangent at the surface vertex.

    Args:
        rows: Ordered surface dictionaries.
        hits: Output of trace_layout.

    Returns:
        Local rim xy in mm (surface, field, sample, 2), the first beam's
        area-equivalent fitted diameter in mm, and the estimated fraction shared by
        the first two fields (one for a single field). Fit a linear map
        from the entrance circle to the first rim and measure the offset
        in entrance diameters. The overlap assumes equal elliptical beams.
    """
    normal = np.array([s["axis"] for s in rows])
    x = np.cross([0.0, 1.0, 0.0], normal)
    x[np.linalg.norm(x, axis=1) == 0] = [1, 0, 0]
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    basis = np.stack([x, np.cross(normal, x)], axis=-1)
    vertex = np.array([s["vertex_mm"] for s in rows])
    rim = (hits[:, :, 5:] - vertex[:, None, None]) @ basis[:, None]
    centers = rim.mean(axis=2)
    offset = centers[:, min(1, hits.shape[1] - 1)] - centers[:, 0]
    maps = np.linalg.pinv(_RIM / 2) @ (rim[:, 0] - centers[:, :1])
    width = np.sqrt(np.abs(np.linalg.det(maps)))
    delta = (offset[:, None] @ np.linalg.pinv(maps))[:, 0]
    h = np.minimum(np.linalg.norm(delta, axis=1), 1)
    return rim, width, 4 / two_pi * (np.arccos(h) - h * np.sqrt(1 - h * h))
