"""Single-axes views of a surface table. Install instrumentarium[viz] to draw."""

from itertools import groupby

import numpy as np

from instrumentarium.layout import MASKS, footprints, trace_layout, unfolded
from instrumentarium.nircam_layout import nircam_layout


def component_rows(rows=None, *, fields_arcsec=MASKS):
    """Add the gap since the preceding surface and distance from the entrance.

    Args:
        rows: Surface dictionaries, defaulting to the long arm of NIRCam A.
        fields_arcsec: Named (V2, V3) pairs. Distances follow the mean chief ray.

    Returns:
        New dictionaries with gap_mm and distance_mm in light-travel order.
    """
    rows = nircam_layout() if rows is None else rows
    chief = trace_layout(rows, fields_arcsec)[:, :, 0].mean(axis=1)
    gaps = np.r_[0, np.linalg.norm(np.diff(chief, axis=0), axis=1)]
    return [
        dict(row, gap_mm=float(gap), distance_mm=float(d))
        for row, gap, d in zip(rows, gaps, gaps.cumsum(), strict=True)
    ]


def _panel(rows, fields, styles, ax, size, title):
    """Resolve optional plotting imports and trace once per figure."""
    try:
        import eyepiece as ep
    except ImportError:
        raise ImportError("Install 'instrumentarium[viz]' to draw layouts") from None
    import matplotlib.pyplot as plt

    if ax is None:
        _, ax = plt.subplots(figsize=size, layout="constrained")
    rows = nircam_layout() if rows is None else rows
    styles = styles or ep.style.SourceStyles(fields)
    artists = {
        "lines": [],
        "text": [],
        "title": ax.set_title(title, loc="left", pad=12),
    }
    return (
        ep,
        rows,
        trace_layout(rows, fields),
        styles,
        ep.plot.PlotResult(ax=ax, artists=artists),
    )


def plot_unfolded(
    rows=None,
    *,
    fields_arcsec=MASKS,
    styles=None,
    ax=None,
    title="Rays from the pick-off to the detector",
    labels=None,
):
    """Draw a horizontal fan, carrying the transverse direction around each fold.

    Args:
        rows: Surface dictionaries, defaulting to the long arm of NIRCam A.
        fields_arcsec: Field labels mapped to (V2, V3) in arcseconds.
        styles: Optional eyepiece SourceStyles keyed by field label.
        ax: One axes, created if omitted.
        title: Axes title.
        labels: Overrides keyed by group or "masks".

    Returns:
        An eyepiece PlotResult with the rays and one mark per surface.
    """
    ep, rows, hits, styles, result = _panel(
        rows, fields_arcsec, styles, ax, (13, 4), title
    )
    ax, artists = result.ax, result.artists
    start, d, fan, focus = unfolded(rows, hits)
    groups = {}
    for i in range(start, len(rows)):
        groups.setdefault(rows[i]["group"], []).append(d[i])
        line = ep.plot.ref_line(
            ax,
            d[i],
            orient="v",
            line_kw=dict(alpha=0.35, lw=0.9, zorder=0, ymin=0.16, ymax=0.79),
        )
        artists["lines"].append(line.artists["line"])
    for j, name in enumerate(fields_arcsec):
        lines = ax.plot(
            *np.moveaxis(fan[start:, j], -1, 0), color=styles[name]["color"], lw=1.1
        )
        lines[0].set_label(name)
        artists["lines"].extend(lines)
    if focus.size:
        artists["lines"].append(
            ax.axvline(
                focus.mean(), 0.16, 0.79, color=ax.xaxis.label.get_color(), lw=1.4
            )
        )
        groups.pop("clear", None)
        groups["masks"] = focus
    ordered = sorted(groups.items(), key=lambda item: np.mean(item[1]))
    for j, (group, points) in enumerate(ordered):
        x = np.mean(points)
        artists["text"].append(
            ax.text(
                x,
                0.94 if j % 2 else 0.85,
                (labels or {}).get(group, group),
                transform=ax.get_xaxis_transform(),
                ha="center",
                va="center",
                fontsize=9,
            )
        )
    h = np.abs(fan[start:, ..., 1]).max()
    ax.set(
        xlim=(-0.04 * d[-1], 1.05 * d[-1]),
        ylim=(-1.65 * h, 1.85 * h),
        xlabel=f"Distance from {rows[start]['group']} along path (mm)",
        ylabel="Transverse position (mm)",
    )
    ax.legend(loc="lower left", frameon=False, ncols=len(fields_arcsec), fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)
    return result


def plot_side(
    rows=None,
    *,
    fields_arcsec=MASKS,
    styles=None,
    ax=None,
    title="Folded path from the telescope",
    labels=None,
):
    """Draw the side projection at equal scale, with schematic face heights.

    Args:
        rows: Surface dictionaries, defaulting to the long arm of NIRCam A.
        fields_arcsec: Field labels mapped to (V2, V3) in arcseconds.
        styles: Optional eyepiece SourceStyles keyed by field label.
        ax: One axes, created if omitted.
        title: Axes title.
        labels: Overrides keyed by group, "masks" or "entrance".

    Returns:
        An eyepiece PlotResult. The detector lies behind the final fold.
    """
    ep, rows, hits, styles, result = _panel(
        rows, fields_arcsec, styles, ax, (12, 7), title
    )
    ax, artists = result.ax, result.artists
    ink = ax.xaxis.label.get_color()
    start, d, _, focus = unfolded(rows, hits)
    # Look along x, rotating the view to put the collimator axis horizontal.
    fold = next(
        (i for i in range(start + 1, len(rows) - 1) if rows[i]["kind"] == "mirror"),
        start,
    )
    vertices = np.array([row["vertex_mm"] for row in rows], float)
    u = vertices[fold + 1] - vertices[fold]
    u[0] = 0
    u /= np.linalg.norm(u)
    projection = np.stack([u, np.cross([1, 0, 0], u)]).T
    points = (hits - hits[fold, :, 0].mean(axis=0)) @ projection
    chief = points[:, :, 0].mean(axis=1)
    groups = {}
    if focus.size:
        mask = (
            chief[start]
            + (chief[start + 1] - chief[start]) * focus.mean() / d[start + 1]
        )
        groups["masks"] = [mask]
        artists["lines"].extend(
            ax.plot(*mask, "o", mfc=ax.get_facecolor(), mec=ink, ms=7, zorder=5)
        )
    for j, name in enumerate(fields_arcsec):
        fan = points[:, j][:, [0, 2, 4, 23, 59]]
        if start:
            incoming = fan[start] + (fan[start - 1] - fan[start]) * 130 / abs(
                d[start - 1]
            )
            groups.setdefault("entrance", []).append(incoming.mean(axis=0))
            fan[start - 1] = incoming
        lines = ax.plot(
            *np.moveaxis(fan[max(start - 1, 0) :], -1, 0),
            color=styles[name]["color"],
            lw=0.9,
            ls=("-", "--", ":", "-.")[j % 4],
            alpha=0.8,
        )
        lines[0].set_label(name)
        artists["lines"].extend(lines)
    artists["fill"] = []
    front = None
    for i in range(start, len(rows)):
        row = rows[i]
        if row["kind"] == "reference" or (
            row["kind"] == "detector" and rows[i - 1]["group"] == "last fold"
        ):
            continue
        groups.setdefault(row["group"], []).append(chief[i])
        tangent = np.cross([1, 0, 0], row["axis"]) @ projection
        tangent /= np.linalg.norm(tangent)
        face = chief[i] + np.array([[-1], [1]]) * tangent * (15 if i == start else 24)
        if row["kind"] in ("mirror", "detector"):
            artists["lines"].extend(ax.plot(*face.T, color=ink, lw=2.8))
        else:
            artists["lines"].extend(ax.plot(*face.T, color=ink, lw=1, alpha=0.48))
            if front is None:
                front = face
            else:
                artists["fill"].extend(
                    ax.fill(
                        *np.vstack([front, face[::-1]]).T, color=ink, alpha=0.12, lw=0
                    )
                )
                front = None
    defaults = {
        "masks": "Masks at telescope focus",
        "entrance": "From telescope",
        "last fold": "Last fold to detector\n(out of plane)",
    }
    offsets = {
        "entrance": (-12, 0, "right"),
        "masks": (16, 0, "left"),
        "pick-off": (22, 0, "left"),
        "stop": (-12, 45, "right"),
        "filter": (0, 45, "center"),
        "camera": (10, 45, "center"),
    }
    if any(r["group"] == "dichroic" and r["kind"] == "mirror" for r in rows):
        offsets.update(
            {
                "stop": (47, -7, "left"),
                "filter": (58, 5, "left"),
                "camera": (-43, 0, "right"),
                "dichroic": (34, 0, "left"),
                "collimator": (20, -61, "center"),
                "last fold": (18, 85, "center"),
            }
        )
    for key, centers in groups.items():
        x, y = np.mean(centers, axis=0)
        dx, dy, ha = offsets.get(key, (0, 52, "center"))
        label = (labels or {}).get(key, defaults.get(key, key.capitalize()))
        artists["text"].append(
            ax.text(x + dx, y + dy, label, ha=ha, va="center", fontsize=10)
        )
    ax.set_aspect("equal")
    ax.set_axis_off()
    ax.set_xlim(chief[start:, 0].min() - 85, chief[start:, 0].max() + 110)
    ax.set_ylim(chief[start:, 1].min() - 42, chief[start:, 1].max() + 92)
    x, y = chief[start] + [115, 90]
    scale = ep.plot.ruler(ax, (x, y), (x + 100, y), "100 mm", backing=False)
    artists["arrow"] = scale.artists["arrow"]
    artists["text"].append(scale.artists["text"])
    ax.legend(loc="center right", bbox_to_anchor=(1, 0.29), frameon=False, fontsize=10)
    return result


def plot_footprints(
    rows=None,
    *,
    fields_arcsec=MASKS,
    styles=None,
    ax=None,
    title="Where the beams fall on each surface",
    labels=None,
):
    """Compare local beam outlines with an independent scale for each face.

    Args:
        rows: Surface dictionaries, defaulting to the long arm of NIRCam A.
        fields_arcsec: Named (V2, V3) pairs. Width refers to the first field
            and shared area to the first two. A dot marks an unresolved rim.
        styles: Optional eyepiece SourceStyles keyed by field label.
        ax: One axes, created if omitted.
        title: Axes title.
        labels: Label overrides keyed by surface name or stage name.

    Returns:
        An eyepiece PlotResult with footprints, measurements and model stages.
    """
    _, rows, hits, styles, result = _panel(
        rows, fields_arcsec, styles, ax, (14, 6), title
    )
    ax, artists = result.ax, result.artists
    labels = labels or {}
    rim, width, shared = footprints(rows, hits)
    split = next((i for i, r in enumerate(rows) if r["light"] != "both"), len(rows))
    columns = max(split, len(rows) - split)
    ink = ax.xaxis.label.get_color()
    for first, end, y in [(0, split, 0), (split, len(rows), -3.1)]:
        for i in range(first, end):
            x = i - first
            low, high = rim[i].min(axis=(0, 1)), rim[i].max(axis=(0, 1))
            scaled = 0.8 * (rim[i] - (low + high) / 2) / (high - low).max()
            for j, name in enumerate(fields_arcsec):
                path = scaled[j] + [x, y]
                lines = ax.plot(
                    *np.vstack((path, path[0])).T,
                    color=styles[name]["color"],
                    lw=1.6,
                    ls=("-", "--", ":", "-.")[j % 4],
                    marker="." if np.ptp(path, axis=0).max() < 0.05 else None,
                )
                if i == 0:
                    lines[0].set_label(name)
                artists["lines"].extend(lines)
            key = rows[i]["name"]
            for dy, text in (
                (0.62, labels.get(key, key)),
                (-0.65, f"{width[i]:.0f}" if width[i] >= 100 else f"{width[i]:.3g}"),
                (-0.95, f"{shared[i]:.0%}"),
            ):
                artists["text"].append(
                    ax.text(x, y + dy, text, ha="center", va="center", fontsize=10)
                )
        for dy, text in (
            (0.62, "Surface"),
            (-0.65, "Width (mm)"),
            (-0.95, "Shared"),
            (-1.54, "Stage"),
        ):
            artists["text"].append(
                ax.text(-0.65, y + dy, text, ha="right", va="center", fontsize=10)
            )
        x = 0
        for stage, items in groupby(rows[first:end], key=lambda r: r["stage"]):
            span = list(items)
            if stage:
                artists["lines"].extend(
                    ax.plot(
                        [x - 0.42, x + len(span) - 0.58],
                        [y - 1.29] * 2,
                        color=ink,
                        lw=1,
                    )
                )
                artists["text"].append(
                    ax.text(
                        x + (len(span) - 1) / 2,
                        y - 1.54,
                        labels.get(stage, stage),
                        ha="center",
                        va="center",
                        fontsize=9,
                    )
                )
            x += len(span)
    ax.set(xlim=(-2.1, columns - 0.4), ylim=(-4.98, 1.52), aspect="equal")
    ax.set_axis_off()
    ax.legend(loc="upper left", frameon=False, ncols=len(fields_arcsec), fontsize=10)
    return result
