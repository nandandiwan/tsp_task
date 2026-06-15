"""
geo_generator.py
================
Realistic TSP instance generation with city geography and configurable cost metrics.

Two modes
---------
SYNTHETIC (default, no internet required):
    Uses real district coordinates from `cities.py`, samples node positions
    from Gaussian blobs, computes road distances via a calibrated
    Haversine × road-factor model, then applies a CostConfig to produce
    the final distance matrix that LKH optimises.

REAL (requires osmnx + internet):
    Pulls actual road network from OSM, snaps nodes, runs all-pairs
    shortest-path, then applies the same CostConfig layer on top.

Cost metrics  (CostConfig)
--------------------------
base            "distance" | "travel_time"
                distance    → raw road metres (default)
                travel_time → metres / speed → seconds
                              (speed varies by district congestion)

priority_weight float [0, 1]
                0   → ignore priority, pure base cost
                > 0 → cost(i→j) += priority_weight
                                   × (1 - priority_j)
                                   × mean_dist
                      Low-priority destinations become artificially
                      costlier — LKH routes to urgent stops first.

time_window_penalty  float [0, ∞)
                0   → ignore time windows
                > 0 → nodes with narrow time windows attract more
                      routing pressure:
                      cost(i→j) += penalty × (1/window_hours_j) × mean_dist
                      Tight windows (e.g. 9-10am only) become "sticky",
                      encouraging early visits.

congestion_hour float | None
                If set, applies a rush-hour speed multiplier when
                base="travel_time". 8.0 = morning rush, 17.5 = evening.

Quick-start examples
--------------------
    from tsp.geo_generator import synthetic_city_instance, CostConfig
    from tsp.cities import LONDON

    # Pure road distance (default)
    inst = synthetic_city_instance(LONDON, 50, seed=0)

    # Travel time, no extras
    inst = synthetic_city_instance(LONDON, 50, seed=0,
               cost=CostConfig(base="travel_time"))

    # Priority-weighted travel time during morning rush
    inst = synthetic_city_instance(LONDON, 50, seed=0,
               cost=CostConfig(base="travel_time",
                               priority_weight=0.3,
                               congestion_hour=8.0))

    # Full mix: travel time + priority + time-window pressure
    inst = synthetic_city_instance(LONDON, 50, seed=0,
               cost=CostConfig(base="travel_time",
                               priority_weight=0.3,
                               time_window_penalty=0.2,
                               congestion_hour=8.0))
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Optional, List

import numpy as np

from .cities import CityConfig, POI_TYPES, POI_TIME_WINDOWS, ALL_CITIES
from .generator import TSPInstance, haversine_distance_matrix


# =========================================================================== #
# CostConfig — the single place to define what gets optimised
# =========================================================================== #

@dataclass
class CostConfig:
    """Controls what the distance matrix (and hence LKH) optimises.

    Attributes
    ----------
    base : "distance" | "travel_time"
        The physical quantity used as the base cost.
        - "distance"    : road distance in metres. LKH minimises total km.
        - "travel_time" : road distance ÷ speed → seconds.
                          Speed is derived from district congestion factors
                          (congested districts = slower speeds).
                          If congestion_hour is set, a rush-hour multiplier
                          is applied on top.

    priority_weight : float, default 0.0
        Blend priority urgency into edge costs (MULTIPLICATIVELY).
        Formula:
            urgency_gap_k = 1 - priority_k                      # 0 = urgent, 1 = low-pri
            mult(i, j)    = 1 + priority_weight × (urgency_gap_i + urgency_gap_j) / 2
            cost(i→j)    *= mult(i, j)
        Why multiplicative? An additive per-destination surcharge would
        be tour-invariant in symmetric TSP (each node is visited exactly
        once, so the sum is constant regardless of route). Making the
        surcharge live on the *edge* — and proportional to the edge's
        own length — means edges that link two low-priority nodes become
        disproportionately expensive, so LKH avoids long stretches
        through low-priority territory and routes more directly through
        urgent clusters.
        At 0.0 → pure base cost, priority ignored.
        At 0.3 → edges between two low-priority nodes cost up to +30 %;
                 edges between two urgent nodes are unchanged.
        Sensible range: 0.1 – 0.5.

    time_window_penalty : float, default 0.0
        Routing pressure from narrow service time windows (MULTIPLICATIVE).
        Formula:
            window_hours_k = close_h_k - open_h_k
            tightness_k    = (1 / window_hours_k) / mean_tightness   # normalised
            mult(i, j)     = 1 + time_window_penalty × (tightness_i + tightness_j) / 2
            cost(i→j)     *= mult(i, j)
        Same multiplicative reasoning as priority_weight above. Edges
        between two tight-window nodes become more expensive, so the
        optimal tour avoids stitching narrow-window stops together
        when there is a cheaper alternative.
        At 0.0 → time windows are just node features, not costs.
        At 0.2 → an edge between two of the tightest-window nodes is
                 ~20 % more expensive than a baseline edge.
        Sensible range: 0.1 – 0.3.

    congestion_hour : float or None
        If set (e.g. 8.0 for 8am, 17.5 for 5:30pm), apply a rush-hour
        speed multiplier when base="travel_time".
        Rush-hour slows down already-congested districts more than quiet ones.
        Has no effect when base="distance".
    """
    base: str = "distance"
    priority_weight: float = 0.0
    time_window_penalty: float = 0.0
    congestion_hour: Optional[float] = None

    def __post_init__(self):
        if self.base not in ("distance", "travel_time"):
            raise ValueError(f"base must be 'distance' or 'travel_time', got {self.base!r}")
        if not 0.0 <= self.priority_weight <= 1.0:
            raise ValueError("priority_weight must be in [0, 1]")
        if self.time_window_penalty < 0:
            raise ValueError("time_window_penalty must be >= 0")


# Presets for convenience.
# Multipliers tuned so each preset visibly perturbs the LKH tour relative
# to pure distance — see `__main__` in this file for a sanity print.
COST_DISTANCE      = CostConfig()
COST_TRAVEL_TIME   = CostConfig(base="travel_time")
COST_PRIORITY      = CostConfig(priority_weight=1.0)
COST_MORNING_RUSH  = CostConfig(base="travel_time", priority_weight=0.6,
                                time_window_penalty=0.4, congestion_hour=8.0)
COST_EVENING_RUSH  = CostConfig(base="travel_time", priority_weight=0.6,
                                time_window_penalty=0.4, congestion_hour=17.5)


# =========================================================================== #
# Cost matrix builder  (the core logic)
# =========================================================================== #

# Average speed (km/h) for a "congestion=1.0" district (inner city baseline)
_BASE_SPEED_KMH = 28.0

# Rush-hour speed multiplier curve:  congestion_factor → speed_reduction
# Higher congestion = stronger rush-hour effect
_RUSH_CONGESTION_BOOST = 0.35   # max extra slowdown fraction at peak rush

def _rush_hour_multiplier(hour: float) -> float:
    """Speed multiplier (< 1 = slower) as a function of time of day.
    Peaks at 8am and 5:30pm, returns 1.0 at off-peak hours.
    """
    # Two Gaussian dips: morning peak (8am) and evening peak (17.5)
    am = np.exp(-0.5 * ((hour - 8.0) / 1.5) ** 2)
    pm = np.exp(-0.5 * ((hour - 17.5) / 1.5) ** 2)
    peak = max(am, pm)
    return 1.0 - _RUSH_CONGESTION_BOOST * peak   # 0.65 → 1.0


def build_cost_matrix(
    road_dist_m: np.ndarray,        # (n, n) symmetric road distances, metres
    priorities: np.ndarray,         # (n,)   in [0, 1]
    open_h: np.ndarray,             # (n,)   opening hour
    close_h: np.ndarray,            # (n,)   closing hour
    district_indices: np.ndarray,   # (n,)   district membership
    city: CityConfig,
    cost: CostConfig,
) -> np.ndarray:
    """Transform the raw road-distance matrix into the cost matrix LKH sees.

    This is a pure function — it does not modify road_dist_m in place.
    The result is always symmetric (LKH requirement).

    Parameters
    ----------
    road_dist_m : (n, n) symmetric matrix in metres
    priorities  : (n,) urgency scores, 0=low, 1=high
    open_h / close_h : (n,) service time windows in hours
    district_indices : (n,) index into city.districts
    city : CityConfig
    cost : CostConfig

    Returns
    -------
    (n, n) symmetric cost matrix ready for LKH
    """
    n = len(priorities)
    congestion = np.array([city.districts[i].congestion for i in district_indices])

    # ------------------------------------------------------------------ #
    # Step 1: base cost
    # ------------------------------------------------------------------ #
    if cost.base == "distance":
        base = road_dist_m.copy()

    else:  # travel_time
        # Speed per node (km/h) = base / congestion, so high congestion → slow
        node_speed = _BASE_SPEED_KMH / congestion   # (n,)

        # Edge speed = harmonic mean of the two endpoint speeds
        edge_speed = 2 * (node_speed[:, None] * node_speed[None, :]) / (
            node_speed[:, None] + node_speed[None, :] + 1e-9
        )  # (n, n)

        if cost.congestion_hour is not None:
            rush = _rush_hour_multiplier(cost.congestion_hour)
            # Rush-hour disproportionately hits already-congested districts
            rush_factor = 1.0 - (1.0 - rush) * ((congestion - 1.0) / max(congestion.max() - 1.0, 1e-9))
            edge_rush = (rush_factor[:, None] + rush_factor[None, :]) / 2.0
            edge_speed = edge_speed * edge_rush

        # road_dist_m (metres) / (edge_speed km/h × 1000/3600) → seconds
        base = road_dist_m / (edge_speed * 1000.0 / 3600.0 + 1e-9)

    np.fill_diagonal(base, 0.0)

    # ------------------------------------------------------------------ #
    # Step 2: priority surcharge — MULTIPLICATIVE on edge cost.
    # An additive per-destination surcharge would be constant over any
    # Hamiltonian tour in symmetric TSP, so the optimum would not change.
    # By scaling each edge by a factor that depends on BOTH endpoints'
    # urgency, edges that link two low-priority nodes become
    # disproportionately expensive and LKH chooses a different tour.
    # ------------------------------------------------------------------ #
    cost_m = base.copy()
    if cost.priority_weight > 0:
        urgency_gap = 1.0 - priorities                       # (n,) 0=urgent, 1=low
        edge_pri_mult = 1.0 + cost.priority_weight * (
            urgency_gap[:, None] + urgency_gap[None, :]
        ) / 2.0                                              # (n, n) symmetric
        cost_m = cost_m * edge_pri_mult

    # ------------------------------------------------------------------ #
    # Step 3: time-window pressure — MULTIPLICATIVE (same reasoning).
    # ------------------------------------------------------------------ #
    if cost.time_window_penalty > 0:
        window_hours = np.clip(close_h - open_h, 0.5, 24.0)
        tightness = 1.0 / window_hours
        tightness_norm = tightness / tightness.mean()        # mean(tightness_norm) = 1
        edge_tw_mult = 1.0 + cost.time_window_penalty * (
            tightness_norm[:, None] + tightness_norm[None, :]
        ) / 2.0
        cost_m = cost_m * edge_tw_mult

    # ------------------------------------------------------------------ #
    # Symmetrize (already symmetric by construction) and zero diagonal
    # ------------------------------------------------------------------ #
    cost_m = (cost_m + cost_m.T) / 2.0
    np.fill_diagonal(cost_m, 0.0)
    return cost_m


# =========================================================================== #
# Haversine bearing
# =========================================================================== #

def _bearing_matrix(coords: np.ndarray) -> np.ndarray:
    lat = np.radians(coords[:, 0])
    lon = np.radians(coords[:, 1])
    lat1, lat2 = lat[:, None], lat[None, :]
    dlon = lon[None, :] - lon[:, None]
    x = np.sin(dlon) * np.cos(lat2)
    y = np.cos(lat1) * np.sin(lat2) - np.sin(lat1) * np.cos(lat2) * np.cos(dlon)
    return np.degrees(np.arctan2(x, y)) % 360


# =========================================================================== #
# Raw road distance matrix (no cost config applied yet)
# =========================================================================== #

def synthetic_road_distance_matrix(
    coords: np.ndarray,
    district_indices: np.ndarray,
    city: CityConfig,
    rng: np.random.Generator,
):
    """Compute symmetric + asymmetric raw road-distance matrices (metres).

    Returns (road_dist_sym, road_dist_asym).
    road_dist_sym  → used as input to build_cost_matrix + for tour_length
    road_dist_asym → stored in extra for use as a GNN edge feature
    """
    d_h = haversine_distance_matrix(coords[:, [1, 0]])   # km, (lon, lat) order
    congestion = np.array([city.districts[i].congestion for i in district_indices])
    cong_matrix = (congestion[:, None] + congestion[None, :]) / 2.0
    road_factor = city.base_road_factor * cong_matrix

    noise_scale = city.asymmetry_sigma * d_h
    noise = rng.normal(0, noise_scale)
    road_km = np.clip(d_h * road_factor + noise, d_h, None)
    np.fill_diagonal(road_km, 0.0)

    road_m = road_km * 1000.0
    road_m_sym = (road_m + road_m.T) / 2.0
    np.fill_diagonal(road_m_sym, 0.0)
    return road_m_sym, road_m


# =========================================================================== #
# Node sampling + POI assignment
# =========================================================================== #

def _sample_nodes(city: CityConfig, n: int, rng: np.random.Generator):
    weights = np.array([d.weight for d in city.districts])
    weights /= weights.sum()
    district_counts = rng.multinomial(n, weights)

    coords_list, district_idx_list = [], []
    for d_idx, (district, count) in enumerate(zip(city.districts, district_counts)):
        if count == 0:
            continue
        lats = rng.normal(district.lat, district.spread_deg, size=count)
        lons = rng.normal(district.lon, district.spread_deg, size=count)
        coords_list.append(np.column_stack([lats, lons]))
        district_idx_list.extend([d_idx] * count)

    coords = np.vstack(coords_list)
    district_indices = np.array(district_idx_list)
    order = rng.permutation(n)
    return coords[order], district_indices[order]


def _assign_poi_features(city: CityConfig, district_indices: np.ndarray,
                          rng: np.random.Generator):
    n = len(district_indices)
    poi_types  = np.zeros(n, dtype=int)
    poi_names  = []
    open_hours  = np.zeros(n)
    close_hours = np.zeros(n)
    priorities  = rng.uniform(0.1, 1.0, size=n)

    for i, d_idx in enumerate(district_indices):
        character = city.districts[d_idx].character
        dist_pois = city.poi_distributions.get(character, [("delivery", 1.0)])
        names = [p[0] for p in dist_pois]
        probs = np.array([p[1] for p in dist_pois], dtype=float)
        probs /= probs.sum()
        chosen = rng.choice(names, p=probs)
        poi_types[i] = POI_TYPES[chosen]
        poi_names.append(chosen)
        o, c = POI_TIME_WINDOWS[chosen]
        open_hours[i]  = o
        close_hours[i] = c

    return poi_types, poi_names, priorities, open_hours, close_hours


# =========================================================================== #
# Synthetic generator
# =========================================================================== #

def synthetic_city_instance(
    city: CityConfig,
    n: int,
    seed: Optional[int] = None,
    name: Optional[str] = None,
    cost: CostConfig = CostConfig(),
) -> TSPInstance:
    """Generate a synthetic city TSP instance with configurable cost metric.

    Parameters
    ----------
    city  : CityConfig   (LONDON, MANHATTAN, PARIS, …)
    n     : int          number of nodes
    seed  : int | None
    cost  : CostConfig   what LKH optimises (distance, travel_time, priority …)

    Returns a TSPInstance where:
      .dist_matrix  — the COST matrix that LKH sees
      .extra["road_dist_m"]  — raw road distances (metres), always available
    """
    rng = np.random.default_rng(seed)

    coords, district_indices = _sample_nodes(city, n, rng)
    road_dist_sym, road_dist_asym = synthetic_road_distance_matrix(
        coords, district_indices, city, rng
    )
    poi_types, poi_names, priorities, open_h, close_h = _assign_poi_features(
        city, district_indices, rng
    )

    cost_matrix = build_cost_matrix(
        road_dist_sym, priorities, open_h, close_h,
        district_indices, city, cost
    )
    district_names = [city.districts[i].name for i in district_indices]

    return TSPInstance(
        coords=coords,
        dist_matrix=cost_matrix,
        name=name or f"{city.name.lower()}_n{n}_seed{seed}",
        kind="geo",
        extra={
            "city":           city.name,
            "seed":           seed,
            "cost_config":    cost,          # ← record what was used
            "road_dist_m":    road_dist_sym, # ← raw metres, for reference
            "asym_dist_m":    road_dist_asym,
            "district_idx":   district_indices,
            "district_name":  district_names,
            "poi_type":       poi_types,
            "poi_type_name":  poi_names,
            "priority":       priorities,
            "open_h":         open_h,
            "close_h":        close_h,
            "mode":           "synthetic",
        },
    )


# =========================================================================== #
# Real OSMnx generator
# =========================================================================== #

def real_city_instance(
    city: CityConfig,
    n: int,
    seed: Optional[int] = None,
    name: Optional[str] = None,
    cost: CostConfig = CostConfig(),
    osm_weight: str = "length",   # "length" | "travel_time" (OSMnx attribute)
) -> TSPInstance:
    """Like synthetic_city_instance but uses real OSMnx road network.

    Falls back to synthetic mode if OSMnx is unavailable.
    osm_weight controls the edge attribute used in shortest-path
    ("length" in metres, "travel_time" in seconds after adding speeds).
    The CostConfig is then applied on top of those OSMnx distances.
    """
    try:
        import osmnx as ox
        import networkx as nx
    except ImportError:
        warnings.warn("osmnx not installed, falling back to synthetic mode.")
        return synthetic_city_instance(city, n, seed, name, cost)

    rng = np.random.default_rng(seed)

    try:
        G = ox.graph_from_place(city.osm_query, network_type="drive")
    except Exception as e:
        warnings.warn(f"OSMnx unavailable ({e}), falling back to synthetic mode.")
        return synthetic_city_instance(city, n, seed, name, cost)

    if osm_weight == "travel_time":
        G = ox.add_edge_speeds(G)
        G = ox.add_edge_travel_times(G)

    coords, district_indices = _sample_nodes(city, n, rng)
    snapped_ids, snapped_coords = [], []
    for lat, lon in coords:
        nid = ox.nearest_nodes(G, lon, lat)
        snapped_ids.append(nid)
        snapped_coords.append((G.nodes[nid]["y"], G.nodes[nid]["x"]))
    snapped_coords = np.array(snapped_coords)

    road_dist_m = np.zeros((n, n))
    for i, src in enumerate(snapped_ids):
        lengths = nx.single_source_dijkstra_path_length(G, src, weight=osm_weight)
        for j, dst in enumerate(snapped_ids):
            road_dist_m[i, j] = lengths.get(dst, np.inf)

    # Fallback for unreachable pairs
    hav = haversine_distance_matrix(snapped_coords[:, [1, 0]]) * 1000
    mask = np.isinf(road_dist_m) | (road_dist_m == 0)
    np.fill_diagonal(mask, False)
    road_dist_m[mask] = hav[mask] * city.base_road_factor

    # Symmetrize raw distances before cost layer
    road_dist_sym = (road_dist_m + road_dist_m.T) / 2.0
    np.fill_diagonal(road_dist_sym, 0.0)

    poi_types, poi_names, priorities, open_h, close_h = _assign_poi_features(
        city, district_indices, rng
    )
    cost_matrix = build_cost_matrix(
        road_dist_sym, priorities, open_h, close_h,
        district_indices, city, cost
    )
    district_names = [city.districts[i].name for i in district_indices]

    return TSPInstance(
        coords=snapped_coords,
        dist_matrix=cost_matrix,
        name=name or f"{city.name.lower()}_real_n{n}_seed{seed}",
        kind="geo",
        extra={
            "city":          city.name,
            "seed":          seed,
            "cost_config":   cost,
            "road_dist_m":   road_dist_sym,
            "asym_dist_m":   road_dist_m,
            "district_idx":  district_indices,
            "district_name": district_names,
            "poi_type":      poi_types,
            "poi_type_name": poi_names,
            "priority":      priorities,
            "open_h":        open_h,
            "close_h":       close_h,
            "osm_node_ids":  snapped_ids,
            "mode":          "real",
            "osm_weight":    osm_weight,
        },
    )


# =========================================================================== #
# Batch generation
# =========================================================================== #

def batch_geo_instances(
    city: CityConfig,
    n_instances: int,
    n_nodes: int,
    base_seed: int = 0,
    real: bool = False,
    cost: CostConfig = CostConfig(),
) -> List[TSPInstance]:
    fn = real_city_instance if real else synthetic_city_instance
    return [fn(city, n_nodes, seed=base_seed + i, cost=cost) for i in range(n_instances)]


# =========================================================================== #
# Node feature extractor (for geo_data.py)
# =========================================================================== #

def geo_extra_node_features(inst: TSPInstance) -> np.ndarray:
    """Return (n, 4): [poi_type_norm, priority, open_h_norm, close_h_norm]."""
    n = inst.n
    ex = inst.extra
    poi     = ex.get("poi_type",  np.zeros(n))
    pri     = ex.get("priority",  np.ones(n) * 0.5)
    open_h  = ex.get("open_h",   np.zeros(n))
    close_h = ex.get("close_h",  np.ones(n) * 24)
    return np.column_stack([
        poi / max(len(POI_TYPES) - 1, 1),
        pri,
        open_h  / 24.0,
        close_h / 24.0,
    ]).astype(np.float32)


# =========================================================================== #
# Self-test
# =========================================================================== #

if __name__ == "__main__":
    from .cities import LONDON

    configs_to_test = [
        ("distance only",              CostConfig()),
        ("travel time",                CostConfig(base="travel_time")),
        ("priority weighted",          CostConfig(priority_weight=0.3)),
        ("morning rush, full mix",     COST_MORNING_RUSH),
    ]

    base_inst = synthetic_city_instance(LONDON, n=50, seed=0)
    print(f"Base instance:  max road dist = {base_inst.extra['road_dist_m'].max()/1000:.1f} km\n")

    for label, cfg in configs_to_test:
        inst = synthetic_city_instance(LONDON, n=50, seed=0, cost=cfg)
        d = inst.dist_matrix
        print(f"{label:35s}  mean cost={d[d>0].mean():8.1f}  max={d.max():8.1f}  "
              f"cost_config={cfg}")