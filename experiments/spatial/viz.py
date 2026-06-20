"""
Render a tile GeoDataFrame as a Freeciv-style map.

Foundational visualization: terrain choropleth + extra hatching + city and
unit markers + the wrap seam.  Everything downstream (territory, frontier,
landmass overlays) draws on top of this base layer.

Uses the Agg backend so it works headless and just writes a PNG.
"""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

import geopandas as gpd

# Terrain -> fill colour (KB constant names, post-normalisation).
TERRAIN_COLORS = {
    "Ocean":     "#2b6cb0",
    "Lake":      "#3182ce",
    "Arctic":    "#e6edf3",
    "Grassland": "#6aa84f",
    "Plains":    "#c2b280",
    "Desert":    "#e6cf8b",
    "Hills":     "#a0764e",
    "Forest":    "#2f6b3a",
    "Jungle":    "#3f7d44",
    "Mountains": "#8a8a8a",
    "Swamp":     "#5f7a5f",
    "Tundra":    "#b8c0a8",
}
DEFAULT_COLOR = "#cccccc"


def render(
    gdf: gpd.GeoDataFrame,
    path: str,
    xsize: int,
    ysize: int,
    *,
    wrapx: bool = True,
    wrapy: bool = False,
    title: str = "Game map",
) -> str:
    """Render *gdf* to *path* (PNG).  Returns the path."""
    fig, ax = plt.subplots(figsize=(max(6, xsize * 0.5), max(4, ysize * 0.5)))

    colors = gdf["terrain"].map(lambda t: TERRAIN_COLORS.get(t, DEFAULT_COLOR))
    gdf.plot(ax=ax, color=list(colors), edgecolor="white", linewidth=0.3)

    # Tiles carrying an extra (river, irrigation, mine, ...) get a dot so
    # the base map shows worked/feature tiles without a second choropleth.
    feat = gdf[gdf["extras"].astype(bool)]
    if not feat.empty:
        ax.scatter(feat["x"] + 0.5, feat["y"] + 0.5, s=10, marker=".",
                   color="#ffffff", alpha=0.7, zorder=3)

    # Cities — white squares; units — black triangles.
    city = gdf[gdf["is_city"]]
    if not city.empty:
        ax.scatter(city["x"] + 0.5, city["y"] + 0.5, s=110, marker="s",
                   facecolor="white", edgecolor="black", linewidth=1.2, zorder=5)
    unit = gdf[gdf["unit"].notna()]
    if not unit.empty:
        ax.scatter(unit["x"] + 0.5, unit["y"] + 0.5, s=70, marker="^",
                   facecolor="black", edgecolor="white", linewidth=0.6, zorder=6)

    # Wrap seam(s): the edges that are actually adjacent on the cylinder/torus.
    if wrapx:
        for sx in (0, xsize):
            ax.axvline(sx, color="#d62728", linestyle="--", linewidth=1.6, zorder=7)
        ax.text(xsize / 2, -0.6, "← wrap seam: left & right edges are adjacent →",
                ha="center", va="top", color="#d62728", fontsize=9)
    if wrapy:
        for sy in (0, ysize):
            ax.axhline(sy, color="#d62728", linestyle="--", linewidth=1.6, zorder=7)

    ax.set_xlim(-0.5, xsize + 0.5)
    ax.set_ylim(-0.5, ysize + 0.5)
    ax.set_aspect("equal")
    ax.invert_yaxis()          # Freeciv y increases southward; draw north up
    ax.set_title(title)
    ax.set_xlabel("x"); ax.set_ylabel("y")

    # Legend: terrains actually present, plus markers.
    present = [t for t in TERRAIN_COLORS if (gdf["terrain"] == t).any()]
    handles = [Patch(facecolor=TERRAIN_COLORS[t], edgecolor="white", label=t)
               for t in present]
    handles += [
        Line2D([0], [0], marker="s", color="none", markerfacecolor="white",
               markeredgecolor="black", markersize=10, label="city"),
        Line2D([0], [0], marker="^", color="none", markerfacecolor="black",
               markersize=9, label="unit"),
    ]
    ax.legend(handles=handles, loc="center left", bbox_to_anchor=(1.01, 0.5),
              fontsize=8, frameon=False)

    fig.tight_layout()
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    return path


def render_regions(
    fills: list,
    xsize: int,
    ysize: int,
    path: str,
    *,
    wrapx: bool = True,
    wrapy: bool = False,
    outlines: list | None = None,
    markers: list | None = None,
    legend: list | None = None,
    title: str = "Regions",
) -> str:
    """Render computed regions.

    Visualization boundary: the pipeline hands us plain shapely geometries
    (Region.geometry); here we wrap them in a GeoDataFrame purely to plot.

    fills    : [(geometry, color, label)]   filled regions (drawn in order)
    outlines : [(geometry, kw)]             boundaries drawn on top
    markers  : [(x, y, marker, facecolor)]
    legend   : [(label, color)]             swatch entries
    """
    fig, ax = plt.subplots(figsize=(max(6, xsize * 0.5), max(4, ysize * 0.5)))

    if fills:
        gdf = gpd.GeoDataFrame(
            {"label": [f[2] for f in fills], "color": [f[1] for f in fills]},
            geometry=[f[0] for f in fills],
            crs=None,
        )
        gdf.plot(ax=ax, color=list(gdf["color"]), edgecolor="white", linewidth=0.3)

    # .boundary.plot handles MultiPolygons and holes (seam splits, lakes).
    for geom, kw in (outlines or []):
        gpd.GeoSeries([geom]).boundary.plot(ax=ax, **kw)

    for (x, y, marker, fc) in (markers or []):
        ax.scatter(x + 0.5, y + 0.5, s=90, marker=marker, facecolor=fc,
                   edgecolor="white", linewidth=0.8, zorder=6)

    if wrapx:
        for sx in (0, xsize):
            ax.axvline(sx, color="#d62728", linestyle="--", linewidth=1.4, zorder=7)
    if wrapy:
        for sy in (0, ysize):
            ax.axhline(sy, color="#d62728", linestyle="--", linewidth=1.4, zorder=7)

    ax.set_xlim(-0.5, xsize + 0.5)
    ax.set_ylim(-0.5, ysize + 0.5)
    ax.set_aspect("equal")
    ax.invert_yaxis()
    ax.set_title(title)
    ax.set_xlabel("x"); ax.set_ylabel("y")

    handles = [Patch(facecolor=c, edgecolor="white", label=lbl)
               for (lbl, c) in (legend or [])]
    if handles:
        ax.legend(handles=handles, loc="center left", bbox_to_anchor=(1.01, 0.5),
                  fontsize=8, frameon=False)

    fig.tight_layout()
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    return path
