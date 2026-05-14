#!/usr/bin/env python3
"""
SatSignal — Defense Demo
========================
A four-stage walkthrough of the SatSignal pipeline, designed for a 10-15
minute live defense alongside the verbal presentation.

Navigation
----------
    Overview                 — pitch + 25-location map + headline metrics
    Stage 1-2  Geometry      — registration & mask propagation
    Stage 3    Detection     — YOLO pipeline, debug panels, scoreboard
    Stage 4    Signal        — yearly aggregation vs Costco financials
    Methodology              — deviations from proposal, honest limitations

Run:
    streamlit run app.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pydeck as pdk
import streamlit as st
from PIL import Image


# ── paths ──────────────────────────────────────────────────────────────────────
ROOT = Path(__file__).resolve().parents[1]

LOCATION_YEAR_CSV  = ROOT / "data" / "final"        / "stage4_location_year.csv"
YEARLY_SIGNAL_CSV  = ROOT / "data" / "final"        / "stage4_yearly_signal.csv"
METRICS_JSON       = ROOT / "data" / "final"        / "stage4_metrics.json"
COUNTS_CSV         = ROOT / "data" / "detections"   / "counts.csv"
COUNT_METRICS_JSON = ROOT / "data" / "detections"   / "count_metrics.json"
COUNT_EVAL_CSV     = ROOT / "data" / "detections"   / "count_eval.csv"
CAE_RECON_CSV      = ROOT / "models" / "cae"        / "cae_recon_error.csv"
CAE_SUMMARY_JSON   = ROOT / "models" / "cae"        / "cae_summary.json"
CAE_HISTORY_JSON   = ROOT / "models" / "cae"        / "cae_history.json"
FINANCIAL_CSV      = ROOT / "data" / "financial"    / "yearly_financials.csv"

DEBUG_DIR          = ROOT / "data" / "detections"   / "debug"
MASK_VERIFY_DIR    = ROOT / "models" / "unet"       / "mask_verification"
TO_ANNOTATE_DIR    = ROOT / "data" / "to_annotate"
REG_DIR            = ROOT / "data" / "registered_naip"
ANNOTATIONS_DIR    = ROOT / "data" / "annotations"


# ── 25 Costco locations (lat/lon for the map) ──────────────────────────────────
# Order matches the {id:02d}_{location} convention used throughout the pipeline.
COSTCO_COORDS: dict[str, tuple[float, float, str]] = {
    "01_Issaquah_WA":          (47.5301, -122.0326, "Issaquah, WA"),
    "02_Kirkland_WA":          (47.6815, -122.2087, "Kirkland, WA"),
    "03_SeattleSodo_WA":       (47.5749, -122.3273, "Seattle SoDo, WA"),
    "04_Redmond_WA":           (47.6739, -122.1215, "Redmond, WA"),
    "05_Bellevue_WA":          (47.6101, -122.1881, "Bellevue, WA"),
    "06_TheWoodlands_TX":      (30.1659, -95.4613,  "The Woodlands, TX"),
    "07_Rockwall_TX":          (32.8923, -96.4592,  "Rockwall, TX"),
    "08_Plano_TX":             (33.0198, -96.6989,  "Plano, TX"),
    "09_Frisco_TX":            (33.1507, -96.8236,  "Frisco, TX"),
    "10_AustinSouth_TX":       (30.2086, -97.7910,  "Austin South, TX"),
    "11_NaplesNorth_FL":       (26.2382, -81.7984,  "Naples North, FL"),
    "12_Brandon_FL":           (27.9381, -82.3043,  "Brandon, FL"),
    "13_Orlando_FL":           (28.4779, -81.4078,  "Orlando, FL"),
    "14_Chicago_IL":           (41.9489, -87.6500,  "Chicago, IL"),
    "15_Naperville_IL":        (41.7508, -88.1535,  "Naperville, IL"),
    "16_Schaumburg_IL":        (42.0084, -88.0773,  "Schaumburg, IL"),
    "17_SanLeandro_CA":        (37.7079, -122.1828, "San Leandro, CA"),
    "18_RedwoodCity_CA":       (37.5050, -122.2630, "Redwood City, CA"),
    "19_SanJose_CA":           (37.3382, -121.8863, "San Jose, CA"),
    "20_Hayward_CA":           (37.6688, -122.0808, "Hayward, CA"),
    "21_Mountain_View_CA":     (37.4002, -122.0795, "Mountain View, CA"),
    "22_Tampa_FL":             (27.9506, -82.4572,  "Tampa, FL"),
    "23_Phoenix_AZ":           (33.4484, -112.0740, "Phoenix, AZ"),
    "24_Tucson_AZ":            (32.2226, -110.9747, "Tucson, AZ"),
    "25_Denver_CO":            (39.7392, -104.9903, "Denver, CO"),
}


# ── streamlit config ───────────────────────────────────────────────────────────
st.set_page_config(
    page_title="SatSignal — Defense Demo",
    layout="wide",
    initial_sidebar_state="expanded",
    menu_items={"About": "SatSignal — CV-based retail activity monitoring."},
)


# ── custom CSS — research terminal aesthetic ───────────────────────────────────
st.markdown("""
<style>
    /* fonts */
    @import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@300;400;500;700&family=Fraunces:opsz,wght@9..144,400;9..144,500;9..144,700;9..144,900&display=swap');

    :root {
        --bg:        #0a0e14;
        --panel:     #11161e;
        --panel2:    #161c26;
        --border:    #1f2734;
        --border-hi: #2a3445;
        --text:      #d4dae3;
        --text-dim:  #8590a2;
        --text-mute: #525c6b;
        --accent:    #7dd3c0;
        --bull:      #59c896;
        --bear:      #e5616f;
        --neutral:   #e8b86f;
        --serif:     'Fraunces', Georgia, serif;
        --mono:      'JetBrains Mono', 'SF Mono', Menlo, monospace;
    }

    /* global */
    .stApp {
        background: var(--bg);
        color: var(--text);
    }
    .main .block-container {
        padding-top: 1.2rem;
        padding-bottom: 2rem;
        max-width: 100%;
    }
    h1, h2, h3, h4 {
        font-family: var(--serif) !important;
        font-weight: 500 !important;
        letter-spacing: -0.01em;
        color: var(--text) !important;
    }
    p, div, span, label {
        font-family: var(--mono);
    }

    /* hero header */
    .hero {
        border-bottom: 1px solid var(--border);
        padding: 0 0 1.2rem 0;
        margin-bottom: 1.5rem;
    }
    .hero-eyebrow {
        font-family: var(--mono);
        font-size: 0.7rem;
        letter-spacing: 0.2em;
        color: var(--text-mute);
        text-transform: uppercase;
    }
    .hero-title {
        font-family: var(--serif);
        font-weight: 700;
        font-size: 2.4rem;
        line-height: 1.05;
        margin: 0.3rem 0 0.4rem 0;
        color: var(--text);
    }
    .hero-title em {
        font-style: italic;
        font-weight: 400;
        color: var(--accent);
    }
    .hero-sub {
        font-family: var(--mono);
        font-size: 0.82rem;
        color: var(--text-dim);
        max-width: 56rem;
        line-height: 1.55;
    }

    /* section labels */
    .section-label {
        font-family: var(--mono);
        font-size: 0.68rem;
        letter-spacing: 0.18em;
        color: var(--text-mute);
        text-transform: uppercase;
        border-top: 1px solid var(--border);
        padding-top: 0.7rem;
        margin: 1.5rem 0 0.7rem 0;
    }

    /* stat cards */
    .stat-grid {
        display: grid;
        gap: 1px;
        background: var(--border);
        border: 1px solid var(--border);
    }
    .stat {
        background: var(--panel);
        padding: 0.85rem 1rem;
    }
    .stat-label {
        font-family: var(--mono);
        font-size: 0.65rem;
        letter-spacing: 0.12em;
        color: var(--text-mute);
        text-transform: uppercase;
        margin-bottom: 0.35rem;
    }
    .stat-value {
        font-family: var(--serif);
        font-weight: 500;
        font-size: 1.5rem;
        color: var(--text);
        line-height: 1.1;
    }
    .stat-sub {
        font-family: var(--mono);
        font-size: 0.7rem;
        color: var(--text-dim);
        margin-top: 0.25rem;
    }

    /* signal badge */
    .badge {
        display: inline-block;
        font-family: var(--mono);
        font-size: 0.72rem;
        font-weight: 500;
        letter-spacing: 0.1em;
        padding: 0.25rem 0.7rem;
        text-transform: uppercase;
        border: 1px solid currentColor;
    }
    .badge-bull    { color: var(--bull); }
    .badge-bear    { color: var(--bear); }
    .badge-neutral { color: var(--neutral); }

    /* code-like pills */
    .pill {
        font-family: var(--mono);
        font-size: 0.7rem;
        padding: 0.15rem 0.5rem;
        background: var(--panel2);
        border: 1px solid var(--border);
        color: var(--text-dim);
        display: inline-block;
        margin-right: 0.3rem;
    }

    /* prose blocks for narrative */
    .prose {
        font-family: var(--mono);
        font-size: 0.82rem;
        line-height: 1.65;
        color: var(--text-dim);
        max-width: 60rem;
    }
    .prose strong { color: var(--text); font-weight: 500; }
    .prose .accent { color: var(--accent); }

    /* sidebar */
    section[data-testid="stSidebar"] {
        background: var(--panel) !important;
        border-right: 1px solid var(--border);
    }
    section[data-testid="stSidebar"] .stRadio > label,
    section[data-testid="stSidebar"] .stSelectbox > label {
        font-family: var(--mono);
        font-size: 0.68rem;
        letter-spacing: 0.12em;
        text-transform: uppercase;
        color: var(--text-mute) !important;
    }
    section[data-testid="stSidebar"] h2,
    section[data-testid="stSidebar"] h3 {
        font-family: var(--mono) !important;
        font-size: 0.75rem !important;
        letter-spacing: 0.15em;
        color: var(--text-mute) !important;
        text-transform: uppercase;
        font-weight: 500 !important;
    }

    /* tabs */
    .stTabs [data-baseweb="tab-list"] {
        gap: 0;
        border-bottom: 1px solid var(--border);
    }
    .stTabs [data-baseweb="tab"] {
        font-family: var(--mono);
        font-size: 0.75rem;
        letter-spacing: 0.08em;
        background: transparent;
        border-radius: 0;
        padding: 0.5rem 1rem;
        color: var(--text-mute);
        text-transform: uppercase;
    }
    .stTabs [aria-selected="true"] {
        color: var(--accent) !important;
        border-bottom: 2px solid var(--accent);
        background: transparent !important;
    }

    /* dataframes */
    .stDataFrame { font-family: var(--mono); font-size: 0.78rem; }

    /* metric override */
    [data-testid="stMetricLabel"] p {
        font-family: var(--mono);
        font-size: 0.65rem !important;
        letter-spacing: 0.12em;
        text-transform: uppercase;
        color: var(--text-mute) !important;
    }
    [data-testid="stMetricValue"] {
        font-family: var(--serif) !important;
        font-weight: 500 !important;
        color: var(--text) !important;
    }

    /* hide streamlit chrome */
    #MainMenu, footer, header { visibility: hidden; }

    /* divider */
    hr { border-color: var(--border) !important; margin: 1.5rem 0 !important; }

    /* images */
    img { border: 1px solid var(--border); }

    /* expander */
    [data-testid="stExpander"] {
        background: var(--panel);
        border: 1px solid var(--border);
    }
    [data-testid="stExpander"] summary {
        font-family: var(--mono);
        font-size: 0.78rem;
        color: var(--text-dim);
    }
</style>
""", unsafe_allow_html=True)


# ── data loading ───────────────────────────────────────────────────────────────
@st.cache_data
def load_all():
    loc_year = pd.read_csv(LOCATION_YEAR_CSV) if LOCATION_YEAR_CSV.exists() else pd.DataFrame()
    yearly   = pd.read_csv(YEARLY_SIGNAL_CSV)  if YEARLY_SIGNAL_CSV.exists()  else pd.DataFrame()
    counts   = pd.read_csv(COUNTS_CSV)         if COUNTS_CSV.exists()         else pd.DataFrame()
    cae      = pd.read_csv(CAE_RECON_CSV)      if CAE_RECON_CSV.exists()      else pd.DataFrame()
    fin      = pd.read_csv(FINANCIAL_CSV)      if FINANCIAL_CSV.exists()      else pd.DataFrame()
    count_eval = pd.read_csv(COUNT_EVAL_CSV)   if COUNT_EVAL_CSV.exists()     else pd.DataFrame()

    def _json(p): 
        return json.loads(p.read_text()) if p.exists() else {}

    return {
        "loc_year":   loc_year,
        "yearly":     yearly,
        "counts":     counts,
        "cae":        cae,
        "fin":        fin,
        "count_eval": count_eval,
        "metrics":    _json(METRICS_JSON),
        "count_metrics": _json(COUNT_METRICS_JSON),
        "cae_summary": _json(CAE_SUMMARY_JSON),
        "cae_history": _json(CAE_HISTORY_JSON),
    }


D = load_all()


# ── helpers ────────────────────────────────────────────────────────────────────
def find_debug_image(location: str, year: int) -> Path | None:
    """
    Find a debug JPG for the given location/year.

    Debug files are named:  naip_{year}_{id}_{location}_debug.jpg
    The location key from the sidebar is already "{id}_{location}"
    (e.g. "01_Issaquah_WA"), so we reconstruct the exact stem first.
    Only scan via glob if the exact path misses (handles any id-prefix quirks).
    Never fall back to a different location's image.
    """
    if not DEBUG_DIR.exists():
        return None

    # Exact match: naip_{year}_{location}_debug.jpg
    # location == "01_Issaquah_WA" -> naip_2021_01_Issaquah_WA_debug.jpg
    exact = DEBUG_DIR / f"naip_{year}_{location}_debug.jpg"
    if exact.exists():
        return exact

    # Soft match: glob by year, then require the full location tail bounded properly.
    # "01_Issaquah_WA" -> look for "_Issaquah_WA_debug" in filename.
    loc_tail = location.split("_", 1)[1] if "_" in location else location
    for m in sorted(DEBUG_DIR.glob(f"naip_{year}_*_debug.jpg")):
        if f"_{loc_tail}_debug" in m.name:
            return m

    # No match for this location/year — return None so the UI shows the info box
    # rather than silently showing the wrong location's image.
    return None


def find_mask_verify_page() -> Path | None:
    if not MASK_VERIFY_DIR.exists():
        return None
    pages = sorted(MASK_VERIFY_DIR.glob("page_*.png"))
    return pages[0] if pages else None


def signal_label_html(label: str, score: float) -> str:
    css = {"bullish": "badge-bull", "bearish": "badge-bear"}.get(label, "badge-neutral")
    return f'<span class="badge {css}">{label.upper()} · {score:+.2f}</span>'


def stat_card(label: str, value: str, sub: str = "") -> str:
    # Single-line HTML — Streamlit's markdown renderer treats indented multi-line
    # HTML strings as code blocks and prints the literal tags. Keep this flat.
    sub_html = f'<div class="stat-sub">{sub}</div>' if sub else ""
    return (
        f'<div class="stat">'
        f'<div class="stat-label">{label}</div>'
        f'<div class="stat-value">{value}</div>'
        f'{sub_html}'
        f'</div>'
    )


def stat_grid(cards: list[tuple[str, str, str]], cols: int = 4) -> None:
    """Render a row of stat cards using CSS grid."""
    parts = [
        f'<div class="stat-grid" style="grid-template-columns: repeat({cols}, 1fr);">'
    ]
    parts.extend(stat_card(label, value, sub) for label, value, sub in cards)
    parts.append("</div>")
    st.markdown("".join(parts), unsafe_allow_html=True)


def section(label: str) -> None:
    st.markdown(f'<div class="section-label">{label}</div>', unsafe_allow_html=True)


# ── sidebar — navigation ───────────────────────────────────────────────────────
with st.sidebar:
    st.markdown(
        '<div style="font-family: var(--serif); font-size: 1.4rem; font-weight: 700; '
        'color: var(--text); margin-bottom: 0.2rem;">SatSignal</div>'
        '<div style="font-family: var(--mono); font-size: 0.65rem; letter-spacing: 0.15em; '
        'color: var(--text-mute); text-transform: uppercase; margin-bottom: 1.5rem;">'
        'Defense Demo · Spring 2026</div>',
        unsafe_allow_html=True,
    )

    view = st.radio(
        "View",
        [
            "Overview",
            "Stage 1-2 · Geometry",
            "Stage 3 · Detection",
            "Stage 4 · Signal",
            "Methodology",
        ],
        label_visibility="visible",
    )

    st.markdown("---")

    # Year / location selectors (used by multiple views)
    if not D["loc_year"].empty:
        years     = sorted(D["loc_year"]["year"].dropna().astype(int).unique())
        locations = sorted(D["loc_year"]["location"].dropna().unique())

        st.markdown(
            '<div style="font-family: var(--mono); font-size: 0.65rem; letter-spacing: 0.12em; '
            'color: var(--text-mute); text-transform: uppercase; margin-top: 0.5rem;">'
            'Image Selector</div>',
            unsafe_allow_html=True,
        )
        sel_year = st.selectbox("Year", years, index=len(years) - 1, key="sel_year")
        sel_loc  = st.selectbox("Location", locations, key="sel_loc")
    else:
        sel_year, sel_loc = None, None
        st.warning("Data files missing — run pipeline first.")

    st.markdown("---")

    # Status indicator
    n_files = sum([
        LOCATION_YEAR_CSV.exists(),
        YEARLY_SIGNAL_CSV.exists(),
        COUNTS_CSV.exists(),
        CAE_RECON_CSV.exists(),
        FINANCIAL_CSV.exists(),
    ])
    status_color = "#59c896" if n_files == 5 else "#e8b86f"
    st.markdown(
        f'<div style="font-family: var(--mono); font-size: 0.65rem; '
        f'color: var(--text-mute); letter-spacing: 0.1em;">'
        f'<span style="color: {status_color};">●</span> {n_files}/5 artifacts loaded'
        f'</div>',
        unsafe_allow_html=True,
    )


# ═══════════════════════════════════════════════════════════════════════════════
#  VIEW 1 — OVERVIEW
# ═══════════════════════════════════════════════════════════════════════════════
if view == "Overview":
    st.markdown("""
    <div class="hero">
        <div class="hero-eyebrow">Saint Joseph University · Computer Vision · Spring 2026</div>
        <div class="hero-title">Sat<em>Signal</em>: a satellite-derived signal for retail activity</div>
        <div class="hero-sub">
            A four-stage computer-vision pipeline that estimates parking-lot occupancy from
            NAIP aerial imagery across 25 Costco locations, then aggregates the resulting
            signal across years and tests for correlation against Costco's reported revenue
            growth. The pipeline operates end-to-end with no manual intervention beyond
            initial mask annotation.
        </div>
    </div>
    """, unsafe_allow_html=True)

    # Headline stats
    yearly_df = D["yearly"]
    loc_year_df = D["loc_year"]
    cae_summary = D["cae_summary"]
    count_metrics = D["count_metrics"]

    n_locations = loc_year_df["location"].nunique() if not loc_year_df.empty else 25
    n_years     = yearly_df["year"].nunique()       if not yearly_df.empty else 0
    n_images    = len(D["counts"])                  if not D["counts"].empty else 0

    cae_n_params = cae_summary.get("config", {}).get("n_params", 0)
    cae_n_imgs   = cae_summary.get("data", {}).get("n_total", 0)

    map_mae = count_metrics.get("MAE")
    map_r2  = count_metrics.get("R2")
    map_acc = count_metrics.get("acc_hybrid")

    section("Pipeline · at a glance")
    stat_grid([
        ("Locations",         f"{n_locations}",  "Costco sites · 7 states"),
        ("NAIP Acquisitions", f"{n_images}",     f"{n_years} years covered"),
        ("Vehicle Detector",  "YOLOv8-n",        "curriculum-adapted"),
        ("Anomaly Channel",   "CAE 256²",        f"{cae_n_params/1e6:.1f}M params"),
    ], cols=4)

    section("Detector · CARPK test-set count evaluation")
    if count_metrics:
        stat_grid([
            ("MAE",          f"{map_mae:.2f}" if map_mae else "—",   "cars per image"),
            ("R²",           f"{map_r2:.3f}"  if map_r2  else "—",   "predicted vs true"),
            ("Acc · hybrid", f"{map_acc:.1%}" if map_acc else "—",   "max(±5 cars, ±10%)"),
            ("n",            f"{count_metrics.get('n_images', '—')}", "test images"),
        ], cols=4)

    # Map
    section("25 Costco locations · continental United States")
    # Use most-recent year's per-location count_z for coloring.
    # Averaging combined_z across all years produces near-zero by construction
    # (z-scores are zero-mean), so every dot ends up neutral.
    # Instead we use the raw count_z from the most recent observed year per
    # location — this reflects actual occupancy relative to that location's
    # own historical baseline, which is the meaningful directional signal.
    most_recent_z: dict[str, float] = {}
    most_recent_n: dict[str, int] = {}
    if not loc_year_df.empty and "count_z" in loc_year_df.columns:
        for loc in COSTCO_COORDS:
            sub = loc_year_df[loc_year_df["location"] == loc].sort_values("year")
            if not sub.empty:
                most_recent_z[loc] = float(sub.iloc[-1]["count_z"])
                most_recent_n[loc] = len(sub)

    map_rows = []
    for loc, (lat, lon, name) in COSTCO_COORDS.items():
        z     = most_recent_z.get(loc, 0.0)
        n_imgs = most_recent_n.get(loc, 0)
        if z > 0.3:
            color = [89, 200, 150, 220]    # bullish — green
        elif z < -0.3:
            color = [229, 97, 111, 220]    # bearish — red
        else:
            color = [232, 184, 111, 180]   # neutral  — amber
        map_rows.append({
            "lat": lat, "lon": lon, "location": loc, "name": name,
            "latest_count_z": round(z, 3), "n_imgs": n_imgs, "color": color,
            "radius": 20000 + abs(z) * 14000,
        })
    map_df = pd.DataFrame(map_rows)

    layer = pdk.Layer(
        "ScatterplotLayer",
        data=map_df,
        get_position=["lon", "lat"],
        get_radius="radius",
        get_fill_color="color",
        pickable=True,
        opacity=0.85,
        stroked=True,
        get_line_color=[180, 200, 220, 200],
        line_width_min_pixels=1,
    )
    view_state = pdk.ViewState(latitude=38.5, longitude=-98, zoom=3.4, pitch=20)
    tooltip = {
        "html": "<b>{name}</b><br/>id: {location}<br/>"
                "n_images: {n_imgs}<br/>"
                "latest count_z: {latest_count_z}",
        "style": {
            "background": "#11161e",
            "color": "#d4dae3",
            "font-family": "JetBrains Mono, monospace",
            "font-size": "11px",
            "border": "1px solid #2a3445",
            "padding": "8px",
        },
    }
    st.pydeck_chart(pdk.Deck(
        map_style="https://basemaps.cartocdn.com/gl/dark-matter-gl-style/style.json",
        initial_view_state=view_state,
        layers=[layer],
        tooltip=tooltip,
    ))

    st.markdown("""
    <div class="prose" style="margin-top: 0.8rem;">
        Color and radius reflect each location's YOLO count z-score for its most recent
        observed year relative to its own historical baseline.
        <span class="accent">Green</span> = above-average occupancy (count_z &gt; 0.3) —
        <span class="accent" style="color: var(--bear);">Red</span> = below-average occupancy (count_z &lt; −0.3) —
        Amber = within the neutral band.
    </div>
    """, unsafe_allow_html=True)

    # Pipeline narrative
    section("Four-stage pipeline · narrative")
    cols = st.columns(4)
    stages = [
        ("01", "Registration",
         "SIFT + RANSAC homography aligns every NAIP acquisition to its location's "
         "oldest reference frame. Histogram matching corrects radiometric drift across "
         "years. Registration failures fall back to raw imagery rather than being dropped."),
        ("02", "Masking",
         "Hand-drawn LabelMe polygons for one reference image per location are propagated "
         "to every registered acquisition. Parking-lot boundaries are physically fixed in "
         "time, so geometric registration makes one annotation valid for all years."),
        ("03", "Detection",
         "YOLOv8-nano fine-tuned on CARPK with a four-tier domain-adaptation curriculum "
         "(originals → resolution degradation → crops → NAIP simulation). Mask-aware "
         "contrast stretch, 5× upscale, and tiled two-scale inference recover ~8 px cars."),
        ("04", "Signal",
         "YOLO counts and CAE reconstruction errors are z-scored per location, blended "
         "0.75/0.25, aggregated to a yearly company-wide signal, and correlated against "
         "Costco's reported total-revenue YoY growth using Pearson, Spearman, and "
         "directional accuracy."),
    ]
    for col, (num, title, body) in zip(cols, stages):
        with col:
            st.markdown(
                f'<div style="border-left: 2px solid var(--accent); padding-left: 0.9rem; min-height: 200px;">'
                f'<div style="font-family: var(--mono); font-size: 0.65rem; color: var(--text-mute); letter-spacing: 0.2em;">STAGE {num}</div>'
                f'<div style="font-family: var(--serif); font-weight: 500; font-size: 1.15rem; color: var(--text); margin: 0.2rem 0 0.6rem 0;">{title}</div>'
                f'<div style="font-family: var(--mono); font-size: 0.75rem; line-height: 1.55; color: var(--text-dim);">{body}</div>'
                f'</div>',
                unsafe_allow_html=True,
            )


# ═══════════════════════════════════════════════════════════════════════════════
#  VIEW 2 — STAGE 1-2 · GEOMETRY
# ═══════════════════════════════════════════════════════════════════════════════
elif view == "Stage 1-2 · Geometry":
    st.markdown("""
    <div class="hero">
        <div class="hero-eyebrow">Stage 1-2 · Image Registration & Mask Propagation</div>
        <div class="hero-title">Geometric <em>alignment</em> across the temporal stack</div>
        <div class="hero-sub">
            Every NAIP acquisition for a location is co-registered to its earliest available
            frame using SIFT keypoint extraction, the Lowe ratio test, and RANSAC-based
            homography estimation. Per-channel histogram matching corrects illumination and
            atmospheric variation between acquisition dates.
        </div>
    </div>
    """, unsafe_allow_html=True)

    # SIFT / registration constants
    section("Registration parameters · stage1_registration.py")
    stat_grid([
        ("SIFT features",    "5,000",  "max keypoints per image"),
        ("Lowe ratio",       "0.75",   "match quality threshold"),
        ("RANSAC reproj.",   "5.0 px", "inlier distance"),
        ("Min inliers",      "10",     "below: fallback to raw"),
    ], cols=4)

    section("Fallback strategy · no silent drops")
    st.markdown("""
    <div class="prose">
        A common failure mode in registration pipelines is to <strong>silently discard</strong>
        images that produce too few SIFT matches. SatSignal explicitly rejects this design.
        When registration fails, the raw target image is still written to
        <span class="pill">registered_naip/</span> — with histogram matching applied if
        possible — and tagged as <span class="pill">[RHM]</span> or <span class="pill">[RAW]</span>
        in the run log. The downstream parking-lot mask is large enough that sub-pixel
        misalignment does not meaningfully affect car counts, and the Stage 3 mask-centre
        filter handles residual drift. <span class="accent">A slightly misaligned image
        is strictly more useful than a missing image.</span>
    </div>
    """, unsafe_allow_html=True)

    section("Mask propagation · stage2_propagate_masks.py")
    st.markdown("""
    <div class="prose">
        Because parking-lot boundaries are physically fixed in time and Stage 1 has aligned
        every image of a location to a common reference frame, a single hand-drawn LabelMe
        polygon per location is geometrically valid for all of that location's years. Three
        locations are tagged <span class="pill" style="color: var(--neutral);">FLAGGED</span> —
        TheWoodlands TX, Rockwall TX (highway-dominated crops) and Chicago IL (multi-level
        parking structure) — and routed through a centre-point filter at inference time to
        suppress false detections from adjacent highways and rooftop cars on parking decks.
    </div>
    """, unsafe_allow_html=True)

    # Visual: pick one location, show its mask overlay
    section("Live mask · overlay viewer")

    if sel_loc and TO_ANNOTATE_DIR.exists():
        annot_png  = TO_ANNOTATE_DIR / f"{sel_loc}.png"
        mask_png   = ANNOTATIONS_DIR / f"{sel_loc}_mask.png"

        cols = st.columns([1, 1], gap="small")
        with cols[0]:
            st.markdown('<div class="section-label" style="border: none; padding: 0; margin: 0 0 0.5rem 0;">REFERENCE NAIP</div>', unsafe_allow_html=True)
            if annot_png.exists():
                st.image(str(annot_png), use_container_width=True)
            else:
                st.info("Reference image not found for this selection.")
        with cols[1]:
            st.markdown('<div class="section-label" style="border: none; padding: 0; margin: 0 0 0.5rem 0;">LABELME MASK</div>', unsafe_allow_html=True)
            if mask_png.exists():
                st.image(str(mask_png), use_container_width=True)
            else:
                st.info("Mask not found for this selection.")

        # Try mask-verification page as a fallback rich visual
        verify_page = find_mask_verify_page()
        if verify_page:
            with st.expander("Verification overlay · all locations (sample page)"):
                st.image(str(verify_page), use_container_width=True)


# ═══════════════════════════════════════════════════════════════════════════════
#  VIEW 3 — STAGE 3 · DETECTION
# ═══════════════════════════════════════════════════════════════════════════════
elif view == "Stage 3 · Detection":
    st.markdown("""
    <div class="hero">
        <div class="hero-eyebrow">Stage 3 · Vehicle Detection</div>
        <div class="hero-title">A curriculum-trained YOLOv8 on <em>NAIP-scale</em> cars</div>
        <div class="hero-sub">
            CARPK is drone imagery: cars are ~30 px. NAIP is satellite imagery: cars are
            ~8-12 px. Naive transfer fails. SatSignal closes this gap with a four-tier
            augmentation curriculum applied at dataset construction time, then runs a
            five-stage inference pipeline that recovers small objects via cropping,
            upscaling, contrast enhancement, and tiled two-scale detection.
        </div>
    </div>
    """, unsafe_allow_html=True)

    # Detector eval stats
    cm = D["count_metrics"]
    if cm:
        section("Headline metrics · CARPK test set (count evaluation)")
        stat_grid([
            ("MAE",          f"{cm.get('MAE', 0):.2f}",       "cars per image"),
            ("RMSE",         f"{cm.get('RMSE', 0):.2f}",      "cars per image"),
            ("sMAPE",        f"{cm.get('sMAPE', 0):.1f} %",   "symmetric % error"),
            ("R²",           f"{cm.get('R2', 0):.4f}",        "pred vs true"),
        ], cols=4)
        stat_grid([
            ("Acc · ±5 cars",   f"{cm.get('acc_fixed_5', 0):.1%}",      "fixed tolerance"),
            ("Acc · ±10%",      f"{cm.get('acc_rel_10pct', 0):.1%}",    "relative tolerance"),
            ("Acc · hybrid",    f"{cm.get('acc_hybrid', 0):.1%}",       "max(±5, ±10%)"),
            ("Mean true count", f"{cm.get('mean_true_count', 0):.1f}",  f"pred {cm.get('mean_pred_count', 0):.1f}"),
        ], cols=4)

    # The big visual — debug panel for selected image
    section(f"Live detection · {sel_loc} · {sel_year}")

    # First check whether a NAIP acquisition even exists for this location/year.
    # If loc_year has no row → no NAIP, normal. If row exists but no debug image → pipeline issue.
    has_naip = False
    if sel_loc and sel_year and not D["loc_year"].empty:
        has_naip = not D["loc_year"][
            (D["loc_year"]["location"] == sel_loc) &
            (D["loc_year"]["year"] == sel_year)
        ].empty

    debug_img = find_debug_image(sel_loc, sel_year) if sel_loc else None
    if debug_img and debug_img.exists():
        st.image(
            str(debug_img),
            caption=f"Three-panel diagnostic · {debug_img.name}",
            use_container_width=True,
        )
        st.markdown("""
        <div class="prose" style="margin-top: 0.6rem;">
            <strong>Panel 1</strong> — registered NAIP with the parking-lot mask outline (cyan),
            crop bounding box (orange), and YOLO detections (green).
            <strong>Panel 2</strong> — grayscale view to verify small cars are visually present.
            <strong>Panel 3</strong> — the 5× upscaled crop actually fed to YOLO; cars here
            should appear at the ~24-30 px scale the curriculum trained on.
        </div>
        """, unsafe_allow_html=True)
    elif not has_naip:
        st.markdown(
            f'<div style="padding: 1.2rem 1.5rem; border: 1px solid var(--border); '
            f'background: var(--panel); font-family: var(--mono); font-size: 0.82rem; '
            f'color: var(--text-dim); line-height: 1.6;">'
            f'<span style="color: var(--text); font-weight: 500;">No NAIP acquisition</span> '
            f'for <span style="color: var(--accent);">{sel_loc}</span> in '
            f'<span style="color: var(--accent);">{sel_year}</span>. '
            f'NAIP imagery is collected on an irregular schedule — not every location is '
            f'captured every year. Select a different year or location to view a detection panel.'
            f'</div>',
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            f'<div style="padding: 1.2rem 1.5rem; border: 1px solid var(--border); '
            f'background: var(--panel); font-family: var(--mono); font-size: 0.82rem; '
            f'color: var(--text-dim); line-height: 1.6;">'
            f'<span style="color: var(--text); font-weight: 500;">Debug image not generated</span> '
            f'for <span style="color: var(--accent);">{sel_loc} · {sel_year}</span>. '
            f'A NAIP acquisition exists but the debug panel was not saved. '
            f'Re-run <span style="color: var(--accent);">stage3_inference.py --debug</span> to produce it.'
            f'</div>',
            unsafe_allow_html=True,
        )

    # Live count for this selection
    if sel_loc and sel_year and not D["loc_year"].empty:
        r = D["loc_year"][
            (D["loc_year"]["location"] == sel_loc)
            & (D["loc_year"]["year"] == sel_year)
        ]
        if not r.empty:
            row = r.iloc[0]
            section("This selection · detector + CAE output")
            stat_grid([
                ("YOLO count",   f"{row.get('car_count', 0):.0f}",   "vehicles detected"),
                ("count z-score",f"{row.get('count_z', 0):+.2f}",    "per-location norm"),
                ("CAE error",    f"{row.get('cae_error', 0):.5f}",   "reconstruction MSE"),
                ("CAE z-score",  f"{row.get('cae_z', 0):+.2f}",      "per-location norm"),
            ], cols=4)

    # Tabs for deeper drill-down
    section("Detector diagnostics")
    tab1, tab2, tab3 = st.tabs(["Curriculum strategy", "Inference pipeline", "Per-image scoreboard"])

    with tab1:
        st.markdown("""
        <div class="prose">
            The dataset constructed by <span class="pill">stage3_carpk_convert.py</span>
            encodes a four-tier curriculum:
        </div>
        """, unsafe_allow_html=True)
        curric = [
            ("Tier 0", "Original CARPK",          "Anchor — keeps detector honest on clean 30 px cars."),
            ("Tier 1", "Resolution degradation",  "0.50× → 0.10×. Down-then-up resampling reduces texture detail."),
            ("Tier 2", "Crop augmentation",       "Random sub-crops resized to 640 px. At 0.35× ratio, 30 px cars become ~10 px — the genuine NAIP scale."),
            ("Tier 3", "NAIP radiometric sim",    "Gaussian blur + contrast reduction + warm/cool channel shift + sensor noise. Applied to res-degraded images."),
        ]
        for tag, title, body in curric:
            st.markdown(
                f'<div style="display: flex; gap: 1.2rem; padding: 0.6rem 0; border-bottom: 1px solid var(--border);">'
                f'<div style="font-family: var(--mono); font-size: 0.7rem; letter-spacing: 0.1em; color: var(--accent); width: 5rem; flex-shrink: 0;">{tag}</div>'
                f'<div style="font-family: var(--mono); font-size: 0.8rem; color: var(--text); width: 10rem; flex-shrink: 0;">{title}</div>'
                f'<div style="font-family: var(--mono); font-size: 0.78rem; color: var(--text-dim); line-height: 1.55;">{body}</div>'
                f'</div>',
                unsafe_allow_html=True,
            )
        st.markdown("""
        <div class="prose" style="margin-top: 1rem;">
            <strong>Critical design choice:</strong> validation and test splits use Tier 0
            <em>only</em>. mAP is measured on clean CARPK, not on the curriculum-augmented
            distribution, which would inflate metrics. A small mAP drop versus naive CARPK-only
            training is expected and acceptable — the model now generalizes to satellite scale.
        </div>
        """, unsafe_allow_html=True)

    with tab2:
        st.markdown("""
        <div class="prose">
            <span class="pill">stage3_inference.py</span> applies five operations to recover
            ~8 px cars at NAIP resolution:
        </div>
        """, unsafe_allow_html=True)
        pipeline = [
            ("01", "Mask-aware stretch",  "Percentile stretch computed only over parking-lot pixels, so car contrast is not compressed by bright rooftop or road pixels outside the mask."),
            ("02", "CLAHE",               "Contrast-limited adaptive histogram equalization in LAB space, applied to the L channel."),
            ("03", "Mask + crop + 5× up", "Zero everything outside the mask, crop to mask bbox + 32 px pad, then bicubic 5× upscale. 8 px cars become ~40 px — well inside the curriculum's trained range."),
            ("04", "Two-scale pass",      "Each image (or tile) is run at imgsz=640 and 960. Results merged with greedy NMS at IoU 0.45."),
            ("05", "Tiled inference",     "If the upscaled crop exceeds 1280 px on a side, slice into 640 px tiles with 20% overlap. Each tile runs the two-scale pass independently."),
        ]
        for num, name, body in pipeline:
            st.markdown(
                f'<div style="display: flex; gap: 1.2rem; padding: 0.6rem 0; border-bottom: 1px solid var(--border);">'
                f'<div style="font-family: var(--mono); font-size: 0.7rem; letter-spacing: 0.1em; color: var(--text-mute); width: 2rem; flex-shrink: 0;">{num}</div>'
                f'<div style="font-family: var(--mono); font-size: 0.8rem; color: var(--text); width: 10rem; flex-shrink: 0;">{name}</div>'
                f'<div style="font-family: var(--mono); font-size: 0.78rem; color: var(--text-dim); line-height: 1.55;">{body}</div>'
                f'</div>',
                unsafe_allow_html=True,
            )

    with tab3:
        if not D["count_eval"].empty:
            df = D["count_eval"].copy()
            df = df.sort_values("abs_error", ascending=False).head(50)
            st.dataframe(
                df[["image", "true_count", "pred_count", "abs_error", "rel_error"]],
                use_container_width=True,
                height=400,
            )
            st.markdown("""
            <div class="prose" style="margin-top: 0.6rem;">
                Top 50 worst-error images on the CARPK test set, sorted by absolute error.
                This is the inverse of cherry-picking — these are the cases where the
                detector struggles most.
            </div>
            """, unsafe_allow_html=True)
        else:
            st.info("count_eval.csv not found.")


# ═══════════════════════════════════════════════════════════════════════════════
#  VIEW 4 — STAGE 4 · SIGNAL
# ═══════════════════════════════════════════════════════════════════════════════
elif view == "Stage 4 · Signal":
    st.markdown("""
    <div class="hero">
        <div class="hero-eyebrow">Stage 4 · Signal Aggregation & Financial Correlation</div>
        <div class="hero-title">From <em>pixels</em> to a directional financial signal</div>
        <div class="hero-sub">
            YOLO counts and CAE reconstruction errors are z-scored per location to remove
            site-specific scale effects, blended at a 0.75 / 0.25 weighting, aggregated across
            all 25 sites into a single company-year score, and tested for correlation against
            Costco's reported total-revenue year-over-year growth.
        </div>
    </div>
    """, unsafe_allow_html=True)

    yearly = D["yearly"]
    metrics = D["metrics"]

    if yearly.empty:
        st.warning("Yearly signal CSV not found.")
        st.stop()

    # Selected year
    yr_row = yearly[yearly["year"] == sel_year]
    if not yr_row.empty:
        yr = yr_row.iloc[0]
        label = yr.get("signal_label", "neutral")
        score = float(yr.get("mean_combined_z", 0))
        section(f"Year selected · {sel_year}")

        col1, col2 = st.columns([1, 3])
        with col1:
            st.markdown(
                f'<div style="padding: 1.5rem 0;">{signal_label_html(label, score)}</div>',
                unsafe_allow_html=True,
            )
        with col2:
            stat_grid([
                ("count z̄",      f"{yr.get('mean_count_z', 0):+.2f}",          "across locations"),
                ("cae z̄",        f"{yr.get('mean_cae_z', 0):+.2f}",            "across locations"),
                ("combined z̄",   f"{yr.get('mean_combined_z', 0):+.2f}",       "0.75·count + 0.25·cae"),
                ("revenue YoY",  f"{yr.get('total_revenue_yoy_pct', 0):+.2f} %", "Costco · reported"),
            ], cols=4)

    # Charts
    section("Signal vs Costco revenue · multi-year")
    chart_df = yearly.copy().sort_values("year").set_index("year")

    tab1, tab2, tab3, tab4 = st.tabs([
        "Combined signal",
        "YOLO occupancy",
        "CAE visual change",
        "All signals (overlay)",
    ])

    with tab1:
        if "mean_combined_z" in chart_df.columns:
            st.line_chart(
                chart_df[["mean_combined_z", "total_revenue_yoy_pct"]].dropna(how="all"),
                use_container_width=True,
                height=320,
            )
            st.markdown("""
            <div class="prose">
                Blue: weighted combined z-score across 25 sites.
                Red: Costco total-revenue YoY %. Both series are mean-aggregated company-wide
                for each fiscal year.
            </div>
            """, unsafe_allow_html=True)

    with tab2:
        if "mean_count_z" in chart_df.columns:
            st.line_chart(
                chart_df[["mean_count_z", "total_revenue_yoy_pct"]].dropna(how="all"),
                use_container_width=True,
                height=320,
            )

    with tab3:
        if "mean_cae_z" in chart_df.columns:
            st.line_chart(
                chart_df[["mean_cae_z", "total_revenue_yoy_pct"]].dropna(how="all"),
                use_container_width=True,
                height=320,
            )

    with tab4:
        cols_to_show = [c for c in
            ["mean_count_z", "mean_cae_z", "mean_combined_z", "total_revenue_yoy_pct"]
            if c in chart_df.columns]
        if cols_to_show:
            st.line_chart(chart_df[cols_to_show].dropna(how="all"),
                          use_container_width=True, height=320)

    # Correlation summary
    section("Correlation summary · all signals × financial targets")
    if metrics:
        rows = []
        sig_names = {
            "mean_count_z":   "YOLO Occupancy",
            "mean_cae_z":     "CAE Visual Change",
            "mean_combined_z":"Combined (0.75/0.25)",
        }
        for sig, disp in sig_names.items():
            try:
                m = metrics["signals"][sig]["total_revenue_yoy_pct"]
                rows.append({
                    "Signal":               disp,
                    "n":                    m.get("n"),
                    "Pearson r":            None if m.get("pearson") is None else round(m["pearson"], 3),
                    "Spearman ρ":           None if m.get("spearman") is None else round(m["spearman"], 3),
                    "Directional Accuracy": None if m.get("directional_accuracy") is None else f"{m['directional_accuracy']:.0%}",
                })
            except Exception:
                pass
        if rows:
            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    # Honest caveats
    section("Honest interpretation · what this number means and does not mean")
    st.markdown("""
    <div class="prose">
        <strong>Directional accuracy</strong> — the fraction of years where the sign of the
        signal matches the sign of revenue YoY growth — is the headline metric, not Pearson
        r. With <span class="accent">n ≈ 8-9 years</span> of overlap, Pearson r has wide
        confidence bands and small per-year shifts move it substantially.
        <br/><br/>
        The signal is not, and is not claimed to be, a trading signal. Annual company-wide
        revenue is driven by many non-visual factors: store openings, membership growth,
        pricing, supply chain, e-commerce mix. Parking occupancy is one observable slice
        of in-store activity, and the correlation reported here is the answer to a single
        narrow question: <em>does aggregated parking-lot occupancy, observed once a year via
        public satellite imagery, track in the same direction as reported retail growth?</em>
    </div>
    """, unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════════════
#  VIEW 5 — METHODOLOGY
# ═══════════════════════════════════════════════════════════════════════════════
elif view == "Methodology":
    st.markdown("""
    <div class="hero">
        <div class="hero-eyebrow">Methodology · Deviations · Limitations</div>
        <div class="hero-title">What changed, why, and what we cannot claim</div>
        <div class="hero-sub">
            A defense is more credible when it states limitations upfront. This section
            documents every deviation from the initial proposal and the bounds on what
            the resulting signal can and cannot show.
        </div>
    </div>
    """, unsafe_allow_html=True)

    section("Deviations from proposal · with rationale")
    deviations = [
        ("Scope",
         "Proposed: 5 Costco / Walmart locations · 2022-2024.",
         "Built: 25 Costco locations · 2015-2023. Scope was expanded for statistical power."),
        ("Segmentation",
         "Proposed: U-Net + ResNet-18 fine-tuned on NAIP chips.",
         "Built: hand-drawn LabelMe masks propagated via Stage 1 registration. "
         "Parking-lot boundaries are temporally fixed, so one annotation per location is "
         "geometrically sufficient. Training a U-Net on 25 hand-drawn masks would either "
         "overfit catastrophically or require the same annotation work as the propagation "
         "approach without adding evaluation signal."),
        ("Aggregation period",
         "Proposed: quarterly aggregation.",
         "Built: yearly aggregation. NAIP delivers approximately one image per location per "
         "year, making quarterly aggregation infeasible without ingesting a different "
         "imagery source (e.g. PlanetScope, Sentinel-2) outside the scope of this course."),
        ("Financial target",
         "Proposed: Pearson correlation against quarterly EPS surprise (beat / miss).",
         "Built: directional accuracy + Pearson + Spearman against Costco total-revenue "
         "YoY %. Revenue is observable from 10-Ks; consensus EPS estimates for 2015-2018 "
         "are difficult to source reliably and would have introduced their own uncertainty "
         "into an already exploratory analysis."),
        ("Hardware dashboard",
         "Proposed: ESP32 + LED + buzzer + servo dial.",
         "Built: software-only dashboard (this Streamlit demo). The pipeline is the project; "
         "the LED would not have added evaluation insight beyond a binary indicator that is "
         "already present here as a colored badge."),
    ]
    for label, proposed, built in deviations:
        st.markdown(
            f'<div style="border-left: 2px solid var(--accent); padding: 0.6rem 0 0.6rem 1rem; margin-bottom: 1.2rem;">'
            f'<div style="font-family: var(--mono); font-size: 0.7rem; letter-spacing: 0.15em; color: var(--accent); text-transform: uppercase;">{label}</div>'
            f'<div style="font-family: var(--mono); font-size: 0.78rem; color: var(--text-mute); margin: 0.3rem 0; line-height: 1.5;">{proposed}</div>'
            f'<div style="font-family: var(--mono); font-size: 0.8rem; color: var(--text); line-height: 1.6;">{built}</div>'
            f'</div>',
            unsafe_allow_html=True,
        )

    section("Limitations · what we explicitly do not claim")
    limits = [
        "We do not claim NAIP-level ground-truth car-detection accuracy. The CARPK MAE / sMAPE / R² values reported are measured on the CARPK test set as a proxy. Producing NAIP ground-truth boxes was outside the time budget of a four-week project.",
        "We do not claim the financial correlation is causal, stable over time, or trade-actionable. With n ≈ 8-9 yearly observations, confidence intervals are wide and the result is exploratory.",
        "We do not claim the pipeline generalizes to retailers with different lot geometry (Walmart, Target). It was validated only on Costco big-box format lots.",
        "We do not claim the CAE captures a specific failure mode (vandalism, construction, inventory pile-ups). It produces a per-image scalar that has positive predictive value when combined with the count signal, no more.",
    ]
    for lim in limits:
        st.markdown(
            f'<div style="display: flex; gap: 1rem; padding: 0.5rem 0;">'
            f'<div style="font-family: var(--mono); color: var(--text-mute); flex-shrink: 0;">—</div>'
            f'<div style="font-family: var(--mono); font-size: 0.8rem; color: var(--text-dim); line-height: 1.6;">{lim}</div>'
            f'</div>',
            unsafe_allow_html=True,
        )

    section("Code · file inventory")
    files = [
        ("stage1_registration.py",        "SIFT → Lowe → RANSAC + histogram match · no-drop fallback"),
        ("stage2_annotate_prep.py",       "Export reference frames as PNG for LabelMe"),
        ("stage2_mask_convert.py",        "LabelMe JSON → binary parking-lot mask"),
        ("stage2_propagate_masks.py",     "Copy mask to every registered TIF of the same location"),
        ("stage2_verify_masks.py",        "Render side-by-side overlay pages for visual QA"),
        ("stage3_carpk_convert.py",       "CARPK → YOLO + 4-tier domain-adaptation curriculum"),
        ("stage3_train.py",               "YOLOv8-n fine-tune · 60 ep · Adam · lr 5e-4"),
        ("stage3_inference.py",           "Mask-aware + 5× upscale + two-scale + tiled YOLO"),
        ("stage3_evaluate.py",            "MAE / RMSE / sMAPE / R² / tolerance accuracy on CARPK"),
        ("stage4_financials.py",          "Costco 10-K hardcoded + yfinance daily prices"),
        ("stage4_cae.py",                 "CAE 256² · masked-MSE · per-image reconstruction errors"),
        ("stage4_signal.py",              "z-score · 0.75/0.25 blend · Pearson/Spearman/DirAcc"),
    ]
    for fn, desc in files:
        st.markdown(
            f'<div style="display: flex; gap: 1.5rem; padding: 0.45rem 0; border-bottom: 1px solid var(--border);">'
            f'<div style="font-family: var(--mono); font-size: 0.78rem; color: var(--accent); width: 18rem; flex-shrink: 0;">{fn}</div>'
            f'<div style="font-family: var(--mono); font-size: 0.78rem; color: var(--text-dim); line-height: 1.5;">{desc}</div>'
            f'</div>',
            unsafe_allow_html=True,
        )