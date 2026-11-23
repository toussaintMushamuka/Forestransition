import folium
import numpy as np
import seaborn as sns
import streamlit as st
from streamlit_folium import st_folium
from pathlib import Path
BASE_DIR = Path(__file__).resolve().parent




# ==========================================
# 1. CONSTANTS & CONFIGURATIONS
# ==========================================
# Geographic references for the larger grid area
ref_lat_N, ref_lat_S = 5.0, -12.0
ref_lon_E, ref_lon_W = 30.83550, 19.9792075

# Geographic references for the new smaller area
new_lat_N, new_lat_S = 0.1084, -1.6800
new_lon_E, new_lon_W = 29.6043, 29.1500

N_YEARS = 9
GRID_ROWS, GRID_COLS = 179, 38

# Map Configs
GOOGLE_TILES = 'https://mt1.google.com/vt/lyrs=m&x={x}&y={y}&z={z}'
GOOGLE_ATTR = 'Google'

st.set_page_config(page_title="Forest Transition Clusters", layout="wide", initial_sidebar_state="collapsed")

PAGE_LAYOUT = """
    <style>
        [data-testid="stMainBlockContainer"] {
            padding-top: var(--app-header-height, 60px);
            padding-bottom: 1rem;
        }
        [data-testid="stMainBlockContainer"] > [data-testid="stVerticalBlock"] > div:has(> .st-key-map_controls) {
            position: sticky;
            top: var(--app-header-height, 60px);
            z-index: 10;
        }
        .st-key-map_controls {
            max-height: min(45dvh, calc(100dvh - var(--app-header-height, 60px) - 200px));
            overflow-y: auto;
            background: var(--app-background, #fff);
        }
        .st-key-map_controls h1 {
            font-size: clamp(1.4rem, 3vw, 2rem);
            padding: 0.5rem 0;
        }
        .st-key-map_viewport iframe {
            display: block;
            height: max(180px, calc(100dvh - var(--app-header-height, 60px) - var(--map-controls-height, 200px) - 1rem)) !important;
        }
    </style>
    <script>
        if (!window.forestMapLayout) {
            const root = document.documentElement;
            let controls = null;
            let appHeader = null;
            const update = () => {
                if (!controls) return;
                root.style.setProperty("--map-controls-height", `${controls.offsetHeight}px`);
                root.style.setProperty("--app-header-height", `${appHeader?.offsetHeight ?? 0}px`);
                root.style.setProperty("--app-background", getComputedStyle(document.body).backgroundColor);
            };
            const resizeObserver = new ResizeObserver(update);
            const connect = () => {
                const nextControls = document.querySelector(".st-key-map_controls");
                const nextHeader = document.querySelector('[data-testid="stHeader"]');
                if (controls === nextControls && appHeader === nextHeader) return;
                resizeObserver.disconnect();
                controls = nextControls;
                appHeader = nextHeader;
                if (controls) resizeObserver.observe(controls);
                if (appHeader) resizeObserver.observe(appHeader);
                update();
            };
            new MutationObserver(connect).observe(document.body, {childList: true, subtree: true});
            window.addEventListener("resize", update);
            window.forestMapLayout = true;
            connect();
        }
    </script>
    """

# ==========================================
# 2. DATA LOADING (CACHED)
# ==========================================
BASE_DIR = Path(__file__).resolve().parent

@st.cache_data
def load_labels():
    labels_path = BASE_DIR / "final_labels.npy"
    labels = np.load(labels_path)

    expected_size = N_YEARS * GRID_ROWS * GRID_COLS

    if labels.size != expected_size:
        raise ValueError(
            f"final_labels.npy has {labels.size} values; expected "
            f"{N_YEARS} years x {GRID_ROWS} x {GRID_COLS} = {expected_size}."
        )

    labels_per_year = labels.reshape(N_YEARS, -1)
    cluster_maps = labels_per_year.reshape(N_YEARS, GRID_ROWS, GRID_COLS)
    n_clusters = int(labels.max()) + 1

    return cluster_maps, n_clusters


@st.cache_data
def compute_grid_box():
    """Snap the smaller area to the reference grid lines and return bounds + indices."""
    grid_lats = np.linspace(ref_lat_S, ref_lat_N, 1702)
    grid_lons = np.linspace(ref_lon_W, ref_lon_E, 903)
    idx_lat_S = int(np.argmin(np.abs(grid_lats - new_lat_S)))
    idx_lat_N = int(np.argmin(np.abs(grid_lats - new_lat_N)))
    idx_lon_W = int(np.argmin(np.abs(grid_lons - new_lon_W)))
    idx_lon_E = int(np.argmin(np.abs(grid_lons - new_lon_E)))
    bounds = (grid_lats[idx_lat_S], grid_lats[idx_lat_N],
              grid_lons[idx_lon_W], grid_lons[idx_lon_E])
    indices = (idx_lat_S, idx_lat_N, idx_lon_W, idx_lon_E, len(grid_lats) - 1, len(grid_lons) - 1)
    return bounds, indices


try:
    cluster_maps, n_clusters = load_labels()
except FileNotFoundError:
    st.error("Could not find **final_labels.npy** next to app.py. Place the file alongside this script and reload.")
    st.stop()
except ValueError as exc:
    st.error(str(exc))
    st.stop()

(grid_lat_S_val, grid_lat_N_val, grid_lon_W_val, grid_lon_E_val), \
    (idx_lat_S, idx_lat_N, idx_lon_W, idx_lon_E, max_lat_idx, max_lon_idx) = compute_grid_box()

# Request exactly n_clusters colors so labels never index past the palette
# (slicing a fixed-size palette like sns.color_palette("Set2")[:n] silently
# truncates instead of raising when n_clusters > 8).
cmap_colors = sns.color_palette("Set2", n_clusters)
rgba_colors = np.array([list(c) + [1.0] for c in cmap_colors])

# ==========================================
# 3. CONTROL BAR (ABOVE THE MAP)
# ==========================================
# Initialize per-cluster checkbox state once. Using session_state + on_change
# callbacks (rather than passing value=show_all to each checkbox) is required
# here: a widget's `value` argument only seeds its *first* render, so without
# callbacks toggling "Select all" would stop affecting the individual cluster
# checkboxes after the initial page load.
for c in range(n_clusters):
    st.session_state.setdefault(f"cluster_{c}", True)
st.session_state.setdefault("cluster_select_all", True)


def _toggle_all_clusters():
    new_val = st.session_state.cluster_select_all
    for c in range(n_clusters):
        st.session_state[f"cluster_{c}"] = new_val


def _sync_select_all():
    st.session_state.cluster_select_all = all(
        st.session_state[f"cluster_{c}"] for c in range(n_clusters)
    )


with st.container(key="map_controls"):
    st.title("Forest Transition Clusters")
    year = st.slider("Year", min_value=1, max_value=N_YEARS, value=6)

    selected_clusters = []
    with st.container(horizontal=True, vertical_alignment="center", gap="medium"):
        st.markdown("**Clusters:**")
        st.checkbox("Select all", key="cluster_select_all", on_change=_toggle_all_clusters)
        for c in range(n_clusters):
            with st.container(horizontal=True, width="content", vertical_alignment="center", gap="small"):
                r, g, b = (int(255 * x) for x in cmap_colors[c][:3])
                swatch = f'<span style="display:inline-block;width:12px;height:12px;background:rgb({r},{g},{b});border:1px solid #555;border-radius:2px;"></span>'
                st.markdown(swatch, unsafe_allow_html=True)
                checked = st.checkbox(f"Cluster {c}", key=f"cluster_{c}", on_change=_sync_select_all)
                if checked:
                    selected_clusters.append(c)

    if not selected_clusters:
        st.warning("No clusters selected — the overlay is empty.")

# ==========================================
# 4. BUILD MAP FOR SELECTED YEAR / CLUSTERS
# ==========================================
DEFAULT_ZOOM = 9
DEFAULT_CENTER = [(new_lat_N + new_lat_S) / 2, (new_lon_E + new_lon_W) / 2]

# Remember the user's last zoom level so it can be restored below. Every
# control change (year/cluster) rebuilds the image overlay, which changes the
# map component's content hash and forces Streamlit to remount it from
# scratch — so the only way to keep the zoom stable is to re-create the map
# starting from the last known zoom instead of the hardcoded default.
#
# Note: only zoom is tracked, not pan position. Also tracking/replaying the
# live center creates a feedback loop — Leaflet nudges the actual center very
# slightly on every remount (to fit the container), that nudge gets fed back
# in as the next "location", which changes the content hash and triggers
# another remount, cascading for several seconds before it settles. Keeping
# location fixed at DEFAULT_CENTER avoids that cascade entirely.
st.session_state.setdefault("map_zoom", DEFAULT_ZOOM)


def build_map(year_idx, clusters_to_show, zoom):
    m = folium.Map(location=DEFAULT_CENTER, zoom_start=zoom, tiles=GOOGLE_TILES, attr=GOOGLE_ATTR)
    m.get_root().header.add_child(folium.Element("""
        <style>
            html, body, #root, #parent, .float-child, #map_div {
                height: 100% !important;
            }
        </style>
    """))

    folium.Rectangle(
        bounds=[[grid_lat_S_val, grid_lon_W_val], [grid_lat_N_val, grid_lon_E_val]],
        color='red', fill=False, weight=2, dash_array='5, 5',
        tooltip='Grid Indexed Box'
    ).add_to(m)

    cluster_map = cluster_maps[year_idx]
    colored_map = rgba_colors[cluster_map].copy()

    # Hide clusters that are not selected by making them fully transparent
    visible = np.isin(cluster_map, clusters_to_show) if clusters_to_show else np.zeros_like(cluster_map, dtype=bool)
    colored_map[~visible, 3] = 0.0

    folium.raster_layers.ImageOverlay(
        image=colored_map,
        bounds=[[grid_lat_S_val, grid_lon_W_val], [grid_lat_N_val, grid_lon_E_val]],
        opacity=0.65,
        name=f'Cluster Labels (Year {year_idx + 1})',
    ).add_to(m)

    return m


# ==========================================
# 5. FULL-SCREEN MAP
# ==========================================
m = build_map(year - 1, selected_clusters, st.session_state.map_zoom)
with st.container(key="map_viewport"):
    map_state = st_folium(
        m,
        height=600,
        use_container_width=True,
        returned_objects=["zoom"],
        zoom=st.session_state.map_zoom,
        pixelated=True,
        key="cluster_map",
    )

# Persist the live zoom so the *next* rerun (e.g. triggered by the slider or a
# checkbox) rebuilds the map at the same zoom instead of resetting it.
if map_state and map_state.get("zoom") is not None:
    st.session_state.map_zoom = map_state["zoom"]

# Per-cluster pixel counts for the selected year, regardless of current selection
year_map = cluster_maps[year - 1]
total_px = year_map.size
st.caption(f"Cluster composition — Year {year} ({total_px} grid cells)")
stat_cols = st.columns(n_clusters)
for c, col in enumerate(stat_cols):
    count = int(np.sum(year_map == c))
    col.metric(f"Cluster {c}", f"{count}", f"{100 * count / total_px:.1f}%")

with st.expander("Grid index details"):
    st.write(f"Latitudinal indices (South → North): {idx_lat_S} to {idx_lat_N} (out of {max_lat_idx})")
    st.write(f"Longitudinal indices (West → East): {idx_lon_W} to {idx_lon_E} (out of {max_lon_idx})")

st.html(PAGE_LAYOUT, unsafe_allow_javascript=True)
