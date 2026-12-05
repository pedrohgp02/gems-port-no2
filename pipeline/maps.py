# the two coast maps 07 draws, GEMS pixels coloured by land and sea class, and NO2 on the same pixel footprints, for one scan
# moved here from archive/gems_maps_assignment_style.py so the pipeline draws the maps itself, with the same styling as before
# GEMS files only carry each pixel's centre, so every footprint is drawn as a box of the nominal pixel size instead of its true shape

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
import matplotlib.colors as mcolors
import matplotlib.ticker as mticker
from matplotlib.collections import PolyCollection
from matplotlib.patches import Patch, Rectangle
from matplotlib.lines import Line2D
from scipy.ndimage import gaussian_filter
from global_land_mask import globe
import contextily as ctx
from common import QC, DLAT, DLON
import journal_style as js

# the pixel classes, how they're labelled, their colours, and how see-through each fill is
CLASS_ORDER = ["ocean", "coastal/mixed", "land"]
CLASS_LABELS = {"ocean": "Ocean", "coastal/mixed": "Mixed (coastal)", "land": "Land"}
CLASS_COLORS = {"ocean": js.CLASS["ocean"], "coastal/mixed": js.CLASS["mixed"], "land": js.CLASS["land"]}
CLASS_FILL = {"ocean": 0.28, "coastal/mixed": 0.85, "land": 0.18}
NO2_CMAP = plt.get_cmap("YlOrRd")
NO2_LABEL = "Tropospheric NO$_2$ (10$^{15}$ molec cm$^{-2}$)"

# the background tiles, a quiet grey map for the NO2 figure and satellite imagery for the class figure
BASEMAP = ctx.providers.Esri.WorldGrayCanvas
SATELLITE = ctx.providers.Esri.WorldImagery

# the whole study area, and the zoom on the Busan to Ulsan coast
STUDY_EXTENT = (124.3, 130.8, 33.2, 38.8)
PORT_EXTENT = (128.4, 130.3, 34.6, 36.35)

# room left above the panels for js.title_block, in inches
TITLE_IN = 0.95

# the ground sites and cities marked on the maps, with where each label sits
STATIONS = pd.DataFrame({"station_id": ["ULS", "BUS", "POH"], "name": ["Ulsan (Pandora)", "Busan", "Pohang"], "lon": [129.190, 129.075, 129.360], "lat": [35.582, 35.180, 36.020]})
STATION_HANDLE = Line2D([], [], marker="o", ls="none", markerfacecolor="white", markeredgecolor=js.INK, markeredgewidth=1.4, markersize=6.5, label="Ground site / city")
STATION_LABEL_OFFSETS = {"ULS": (8, 2, "left"), "BUS": (8, -6, "left"), "POH": (8, 2, "left")}


def load_scan(path):
    """One scan with the pipeline's strict QC, each pixel classed as ocean (land fraction 0.2 or less), land (0.8 or more) or mixed in between."""
    df = pd.read_parquet(path)
    df = df[(df.flag <= QC["flag_max"]) & (df.cloud_fraction < QC["cf_max"]) & (df.sza <= QC["sza_max"]) & (df.vza <= QC["vza_max"]) & df.no2_trop.notna()].reset_index(drop=True)
    df["lf"] = land_fraction(df.lat.values, df.lon.values)
    df["ptype"] = np.where(df.lf <= 0.2, "ocean", np.where(df.lf >= 0.8, "land", "coastal/mixed"))
    df["no2_trop_e15"] = df.no2_trop / 1e15
    return df


def land_fraction(la, lo):
    """
    The land share from five points across the pixel, the centre and 0.03 degrees out in each direction.
    It's rougher than common.land_fraction, but it's what the original maps used, so the pixel classes on the maps stay the same.
    """
    offs = [(0, 0), (-.03, 0), (.03, 0), (0, -.03), (0, .03)]
    fr = np.zeros(len(la))
    for d1, d2 in offs:
        fr += globe.is_land(np.clip(la + d1, -89, 89), np.clip(lo + d2, -179, 179)).astype(float)
    return fr / len(offs)


def scene_label(df):
    """One line describing the scan, with its time in Korea local time."""
    t = pd.to_datetime(df["scan_time_utc"].iloc[0])
    if t.tzinfo is None:
        t = t.tz_localize("UTC")
    t = t.tz_convert("Asia/Seoul")
    return f"GEMS L2 NO$_2$ v4.0.1 · {t:%d %b %Y, %H:%M} KST · single scan, QC-passed pixels only"


def pixel_footprints(df):
    """A box around each pixel centre, as an (n, 4, 2) array of lon and lat corners, which is the shape PolyCollection wants."""
    lo = df.lon.to_numpy()
    la = df.lat.to_numpy()
    dx, dy = DLON / 2, DLAT / 2
    lon = np.stack([lo - dx, lo + dx, lo + dx, lo - dx], axis=1)
    lat = np.stack([la - dy, la - dy, la + dy, la + dy], axis=1)
    return np.stack([lon, lat], axis=-1)


def deg_formatter(pos, neg, decimals):
    """Tick labels in degrees with a hemisphere letter, like 129.5°E."""
    return mticker.FuncFormatter(lambda v, _: f"{abs(v):.{decimals}f}°{pos if v >= 0 else neg}")


def setup_map(ax, extent, basemap=True, scalebar_km=10, source=BASEMAP, credit_in_axes=True):
    """One map panel stretched right for this latitude, with a basemap, degree ticks and a scale bar. The tiles need the internet, without it the map draws on white."""
    lo0, lo1, la0, la1 = extent
    ax.set_xlim(lo0, lo1)
    ax.set_ylim(la0, la1)
    ax.set_aspect(1 / np.cos(np.radians((la0 + la1) / 2)))
    if basemap:
        try:
            ctx.add_basemap(ax, crs="EPSG:4326", source=source, attribution=False, zorder=0)
            if credit_in_axes:
                ax.text(0.006, 0.008, source.attribution, transform=ax.transAxes, fontsize=6, color=js.INK_2, zorder=9, path_effects=[pe.withStroke(linewidth=2, foreground="white")])
        except Exception as e:
            print("basemap unavailable, drawing without it", e)
    decimals = 1 if (lo1 - lo0) > 0.5 else 2
    for axis, (pos, neg) in [(ax.xaxis, ("E", "W")), (ax.yaxis, ("N", "S"))]:
        axis.set_major_locator(mticker.MaxNLocator(4))
        axis.set_major_formatter(deg_formatter(pos, neg, decimals))
    ax.tick_params(labelsize=8.5, colors=js.MUTED, length=3)
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color(js.HAIRLINE)
    if scalebar_km:
        # the bar sits in the bottom right corner, white with a dark outline on imagery and the other way round on the grey map
        km_per_deg = 111.32 * np.cos(np.radians((la0 + la1) / 2))
        x1 = lo1 - 0.04 * (lo1 - lo0)
        x0 = x1 - scalebar_km / km_per_deg
        y = la0 + 0.05 * (la1 - la0)
        bar, outline = ("white", js.INK) if source is SATELLITE else (js.INK, "white")
        halo = [pe.withStroke(linewidth=3, foreground=outline)]
        ax.plot([x0, x1], [y, y], color=bar, lw=2.5, solid_capstyle="butt", zorder=8, path_effects=halo)
        ax.text((x0 + x1) / 2, y + 0.015 * (la1 - la0), f"{scalebar_km} km", ha="center", va="bottom", fontsize=9, color=bar, zorder=8, path_effects=halo)


def draw_coastline(ax, step=0.003, color=js.INK, halo=None):
    """The coastline, traced from the same land mask that classes the pixels, smoothed a little so it doesn't look pixelated."""
    lo0, lo1 = ax.get_xlim()
    la0, la1 = ax.get_ylim()
    glon, glat = np.meshgrid(np.arange(lo0, lo1 + step, step), np.arange(la0, la1 + step, step))
    land = gaussian_filter(globe.is_land(glat, glon).astype(float), sigma=1.5)
    cs = ax.contour(glon, glat, land, levels=[0.5], colors=color, linewidths=1.0, zorder=5)
    if halo:
        cs.set(path_effects=[pe.withStroke(linewidth=2.6, foreground=halo)])


def draw_stations(ax, stations=STATIONS, fontsize=9.5):
    """The ground sites and cities inside the panel, as white dots with haloed labels."""
    lo0, lo1 = ax.get_xlim()
    la0, la1 = ax.get_ylim()
    inside = stations[stations.lon.between(lo0, lo1) & stations.lat.between(la0, la1)]
    ax.scatter(inside.lon, inside.lat, s=36, marker="o", facecolor="white", edgecolor=js.INK, linewidth=1.4, zorder=6)
    for _, s in inside.iterrows():
        dx, dy, ha = STATION_LABEL_OFFSETS.get(s.station_id, (8, 2, "left"))
        ax.annotate(s["name"], (s.lon, s.lat), xytext=(dx, dy), textcoords="offset points", ha=ha, va="center", fontsize=fontsize, color=js.INK, zorder=7, path_effects=[pe.withStroke(linewidth=3, foreground="white")])


def pixel_class_map(coast):
    """fig1, the pixels coloured by class over satellite imagery, with the mixed pixels near solid so they stand out."""
    counts = coast.ptype.value_counts()
    verts = pixel_footprints(coast)
    is_mixed = coast.ptype.eq("coastal/mixed").to_numpy()
    face = np.array([mcolors.to_rgba(CLASS_COLORS[t], CLASS_FILL[t]) for t in coast.ptype])
    edge = np.array([mcolors.to_rgba(CLASS_COLORS[t], 0.95) if t != "coastal/mixed" else (1, 1, 1, 1) for t in coast.ptype])
    fig, axes = plt.subplots(1, 2, figsize=(13, 7))
    for ax, extent, bar_km in [(axes[0], STUDY_EXTENT, 50), (axes[1], PORT_EXTENT, 20)]:
        setup_map(ax, extent, scalebar_km=bar_km, source=SATELLITE, credit_in_axes=False)
        ax.add_collection(PolyCollection(verts[~is_mixed], facecolors=face[~is_mixed], edgecolors=edge[~is_mixed], linewidths=0.4, zorder=3))
        ax.add_collection(PolyCollection(verts[is_mixed], facecolors=face[is_mixed], edgecolors="white", linewidths=0.9, zorder=4))
        draw_coastline(ax, color="white", halo=js.INK)
        draw_stations(ax)
    lo0, lo1, la0, la1 = PORT_EXTENT
    axes[0].add_patch(Rectangle((lo0, la0), lo1 - lo0, la1 - la0, fill=False, edgecolor="white", lw=1.4, zorder=7, path_effects=[pe.withStroke(linewidth=3, foreground=js.INK)]))
    axes[0].set_title("a   Korean study area")
    axes[1].set_title("b   Busan to Ulsan coast (box in a)")
    handles = [Patch(facecolor=mcolors.to_rgba(CLASS_COLORS[t], CLASS_FILL[t]), edgecolor=CLASS_COLORS[t] if t != "coastal/mixed" else "white", linewidth=1.0, label=f"{CLASS_LABELS[t]}  (n = {counts.get(t, 0)})") for t in CLASS_ORDER]
    handles += [Line2D([], [], color="white", lw=1.0, path_effects=[pe.withStroke(linewidth=2.6, foreground=js.INK)], label="Coastline (land mask)"), STATION_HANDLE]
    fig.legend(handles=handles, loc="lower center", ncol=5, bbox_to_anchor=(0.5, 0.025), handlelength=1.4, columnspacing=1.8, title="Pixel class by land fraction   ocean <= 0.2  <  mixed  <  0.8 <= land", title_fontsize=10)
    fig.text(0.985, 0.006, "Imagery Esri WorldImagery", ha="right", va="bottom", fontsize=6.5, color=js.MUTED)
    js.title_block(fig, "GEMS pixels that straddle the Korean coastline", scene_label(coast), x=0.012)
    fig.subplots_adjust(left=0.05, right=0.985, top=1 - TITLE_IN / fig.get_figheight(), bottom=0.15, wspace=0.12)
    return fig


def no2_map(coast):
    """fig2, NO2 on the same footprints, the colour scale tops out at the 98th percentile so one hot pixel doesn't wash out the rest, mixed pixels outlined."""
    verts = pixel_footprints(coast)
    is_mixed = coast.ptype.eq("coastal/mixed").to_numpy()
    no2 = coast.no2_trop_e15.to_numpy()
    vmax = float(np.ceil(np.nanpercentile(no2, 98)))
    norm = mcolors.Normalize(vmin=0, vmax=max(vmax, 1))
    fig, axes = plt.subplots(1, 2, figsize=(13, 7.2))
    for ax, extent, bar_km in [(axes[0], STUDY_EXTENT, 50), (axes[1], PORT_EXTENT, 20)]:
        setup_map(ax, extent, scalebar_km=bar_km)
        pc = PolyCollection(verts, cmap=NO2_CMAP, norm=norm, edgecolors="white", linewidths=0.3, zorder=3)
        pc.set_array(no2)
        ax.add_collection(pc)
        ax.add_collection(PolyCollection(verts[is_mixed], facecolors="none", edgecolors=js.INK, linewidths=1.3, zorder=4))
        draw_coastline(ax)
        draw_stations(ax)
    lo0, lo1, la0, la1 = PORT_EXTENT
    axes[0].add_patch(Rectangle((lo0, la0), lo1 - lo0, la1 - la0, fill=False, edgecolor=js.INK, lw=1.2, zorder=7))
    axes[0].set_title("a   Korean study area")
    axes[1].set_title("b   Busan to Ulsan coast (box in a)")
    js.title_block(fig, "Tropospheric NO$_2$ on the GEMS pixel footprints", scene_label(coast), x=0.012)
    fig.subplots_adjust(left=0.05, right=0.985, top=1 - TITLE_IN / fig.get_figheight(), bottom=0.17, wspace=0.12)
    cax = fig.add_axes([0.12, 0.075, 0.36, 0.022])
    cbar = fig.colorbar(pc, cax=cax, orientation="horizontal", extend="max")
    cbar.set_label(NO2_LABEL, color=js.INK_2)
    cbar.outline.set_visible(False)
    cbar.ax.tick_params(length=0, labelsize=9.5)
    fig.legend(handles=[Patch(facecolor="none", edgecolor=js.INK, linewidth=1.3, label="Mixed (coastal) pixel"), Line2D([], [], color=js.INK, lw=1.0, label="Coastline (land mask)"), STATION_HANDLE], loc="center left", bbox_to_anchor=(0.545, 0.09), ncol=3, columnspacing=1.6)
    return fig
