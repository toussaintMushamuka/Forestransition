import folium
import numpy as np
import seaborn as sns


############

final_labels=np.load("final_labels.npy")  # Load the final_labels array from the .npy file

# ==========================================
# 1. CONSTANTS & CONFIGURATIONS
# ==========================================
# Geographic references for the larger grid area
ref_lat_N, ref_lat_S = 5.0, -12.0
ref_lon_E, ref_lon_W = 30.83550, 19.9792075
extent = [ref_lon_W, ref_lon_E, ref_lat_S, ref_lat_N]

# Geographic references for the new smaller area
new_lat_N, new_lat_S = 0.1084, -1.6800
new_lon_E, new_lon_W = 29.6043, 29.1500

# Map Configs
GOOGLE_TILES = 'https://mt1.google.com/vt/lyrs=m&x={x}&y={y}&z={z}'
GOOGLE_ATTR = 'Google'

# ==========================================
# 2. UTILITY FUNCTIONS
# ==========================================
def get_distance_km(lat1, lon1, lat2, lon2):
    """Calculate the great-circle distance between two points in km."""
    R = 6371.0
    dlat = np.radians(lat2 - lat1)
    dlon = np.radians(lon2 - lon1)
    a = np.sin(dlat/2)**2 + np.cos(np.radians(lat1)) * np.cos(np.radians(lat2)) * np.sin(dlon/2)**2
    c = 2 * np.arctan2(np.sqrt(a), np.sqrt(1-a))
    return R * c

def haversine_destination(lat, lon, distance_km, bearing):
    """Calculate destination coordinates given a start point, distance, and bearing."""
    R = 6371.0
    bearing_rad = np.radians(bearing)
    lat_rad = np.radians(lat)
    lon_rad = np.radians(lon)
    ad = distance_km / R
    dest_lat = np.arcsin(np.sin(lat_rad) * np.cos(ad) +
                         np.cos(lat_rad) * np.sin(ad) * np.cos(bearing_rad))
    dest_lon = lon_rad + np.arctan2(np.sin(bearing_rad) * np.sin(ad) * np.cos(lat_rad),
                                    np.cos(ad) - np.sin(lat_rad) * np.sin(dest_lat))
    return np.degrees(dest_lat), np.degrees(dest_lon)

def create_base_map(lat, lon, zoom):
    """Initializes a Folium map with Google tiles."""
    return folium.Map(location=[lat, lon], zoom_start=zoom, 
                      tiles=GOOGLE_TILES, attr=GOOGLE_ATTR)

def add_boundary_with_ticks(m_obj, lat_N, lat_S, lon_E, lon_W, fill_color, tick_color_tb, tick_color_lr, tooltip):
    """Draws a semi-transparent rectangle and adds 1km ticks along its borders."""
    # Add area rectangle
    folium.Rectangle(
        bounds=[[lat_S, lon_W], [lat_N, lon_E]],
        stroke=False, fill=True, fill_color=fill_color,
        fill_opacity=0.15, tooltip=tooltip
    ).add_to(m_obj)

    # Segment distances
    d_top = get_distance_km(lat_N, lon_W, lat_N, lon_E)
    d_bot = get_distance_km(lat_S, lon_W, lat_S, lon_E)
    d_left = get_distance_km(lat_S, lon_W, lat_N, lon_W)
    d_right = get_distance_km(lat_S, lon_E, lat_N, lon_E)

    # Top border ticks (West to East)
    for d in range(0, int(d_top) + 1):
        lat, lon = haversine_destination(lat_N, lon_W, d, 90)
        if lon <= lon_E:
            folium.CircleMarker([lat, lon], radius=2, color=tick_color_tb, fill=True, tooltip=f'{tooltip} Top: {d}km').add_to(m_obj)
            
    # Bottom border ticks (West to East)
    for d in range(0, int(d_bot) + 1):
        lat, lon = haversine_destination(lat_S, lon_W, d, 90)
        if lon <= lon_E:
            folium.CircleMarker([lat, lon], radius=2, color=tick_color_tb, fill=True, tooltip=f'{tooltip} Bottom: {d}km').add_to(m_obj)
            
    # Left border ticks (South to North)
    for d in range(0, int(d_left) + 1):
        lat, lon = haversine_destination(lat_S, lon_W, d, 0)
        if lat <= lat_N:
            folium.CircleMarker([lat, lon], radius=2, color=tick_color_lr, fill=True, tooltip=f'{tooltip} Left: {d}km').add_to(m_obj)
            
    # Right border ticks (South to North)
    for d in range(0, int(d_right) + 1):
        lat, lon = haversine_destination(lat_S, lon_E, d, 0)
        if lat <= lat_N:
            folium.CircleMarker([lat, lon], radius=2, color=tick_color_lr, fill=True, tooltip=f'{tooltip} Right: {d}km').add_to(m_obj)

# ==========================================
# 3. MAIN MAP: LARGER ZONE WITH GRID OVERLAY
# ==========================================
center_lat = (ref_lat_N + ref_lat_S) / 2
center_lon = (ref_lon_E + ref_lon_W) / 2

m = create_base_map(center_lat, center_lon, zoom=5)

# Draw Larger Area and New Smaller Area with Ticks
add_boundary_with_ticks(m, ref_lat_N, ref_lat_S, ref_lon_E, ref_lon_W, 
                        fill_color='#ffff00', tick_color_tb='red', tick_color_lr='blue', tooltip='Grid Area')
add_boundary_with_ticks(m, new_lat_N, new_lat_S, new_lon_E, new_lon_W, 
                        fill_color='#00ff00', tick_color_tb='green', tick_color_lr='green', tooltip='New Area')

# Generate Grid Lines (1702 horizontal, 903 vertical)
grid_lats = np.linspace(ref_lat_S, ref_lat_N, 1702) 
grid_lons = np.linspace(ref_lon_W, ref_lon_E, 903)  

for lat in grid_lats:
    folium.PolyLine([(lat, ref_lon_W), (lat, ref_lon_E)], color='blue', weight=0.5, opacity=0.3).add_to(m)

for lon in grid_lons:
    folium.PolyLine([(ref_lat_S, lon), (ref_lat_N, lon)], color='blue', weight=0.5, opacity=0.3).add_to(m)

# Save Large Map
m.save("zone_larger_map.html")

# ==========================================
# 4. COMPUTE GRID INDEXES
# ==========================================
idx_lat_S = np.argmin(np.abs(grid_lats - new_lat_S))
idx_lat_N = np.argmin(np.abs(grid_lats - new_lat_N))
idx_lon_W = np.argmin(np.abs(grid_lons - new_lon_W))
idx_lon_E = np.argmin(np.abs(grid_lons - new_lon_E))

print("--- Green Box Grid Indexes ---")
print(f"Latitudinal indices (South -> North): {idx_lat_S} to {idx_lat_N} (out of {len(grid_lats) - 1})")
print(f"Longitudinal indices (West -> East): {idx_lon_W} to {idx_lon_E} (out of {len(grid_lons) - 1})")

grid_lat_S_val = grid_lats[idx_lat_S]
grid_lat_N_val = grid_lats[idx_lat_N]
grid_lon_W_val = grid_lons[idx_lon_W]
grid_lon_E_val = grid_lons[idx_lon_E]

# ==========================================
# 5. VERIFICATION MAP: OVERLAYS
# ==========================================
m2 = create_base_map((new_lat_N + new_lat_S) / 2, (new_lon_E + new_lon_W) / 2, zoom=9)

# Draw Original Box vs Grid Computed Box
# folium.Rectangle(bounds=[[new_lat_S, new_lon_W], [new_lat_N, new_lon_E]],
#                  color='green', fill=False, weight=5, tooltip='Original Green Box').add_to(m2)

folium.Rectangle(bounds=[[grid_lat_S_val, grid_lon_W_val], [grid_lat_N_val, grid_lon_E_val]],
                 color='red', fill=False, weight=2, dash_array='5, 5', tooltip='Grid Indexed Box').add_to(m2)

# Overlay Cluster Labels
if 'final_labels' in globals():
    labels_per_year = final_labels.reshape(9, -1)
    n_clusters_val = len(np.unique(final_labels))
    cmap_colors = sns.color_palette("Set2")[:n_clusters_val]
    rgba_colors = np.array([list(c) + [1.0] for c in cmap_colors])

    for year_idx in range(9):
        cluster_map = labels_per_year[year_idx].reshape(179, 38)
        colored_map = rgba_colors[cluster_map]
        
        folium.raster_layers.ImageOverlay(
            image=colored_map,
            bounds=[[grid_lat_S_val, grid_lon_W_val], [grid_lat_N_val, grid_lon_E_val]],
            opacity=0.65,
            name=f'Cluster Labels (Year {year_idx + 1})',
            show=(year_idx == 5) # Only Year 9 visible by default
        ).add_to(m2)

folium.LayerControl().add_to(m2)

# Save & Display
m2.save("verification_map.html")
m2
