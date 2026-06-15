"""
cities.py
=========
Configuration objects for real-world city instances.

Each city defines:
- Named districts with real lat/lon centroids and spread
- A road factor: how much longer actual road distances are vs Haversine
  (calibrated from real data: London ~1.38, Manhattan ~1.25, Paris ~1.32)
- District-specific congestion multipliers
- POI type distributions per district character (commercial, residential, etc.)
- Asymmetry level: approximates one-way street density

These configs drive the synthetic generator and are also used by the
real OSMnx generator to define sampling regions / POI filters.
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Dict, List, Tuple


@dataclass
class DistrictConfig:
    name: str
    lat: float                    # centre latitude
    lon: float                    # centre longitude
    spread_deg: float             # Gaussian std in degrees (~0.01 deg ≈ 1km)
    character: str                # "commercial", "residential", "mixed", "transport"
    congestion: float = 1.0       # multiplier on base road factor (>1 = slower)
    weight: float = 1.0           # relative probability of sampling a node here


@dataclass
class CityConfig:
    name: str
    country: str
    base_road_factor: float       # mean(road_dist / haversine) across the city
    asymmetry_sigma: float        # std of per-edge asymmetric noise (fraction of distance)
    osm_query: str                # query string for ox.graph_from_place
    districts: List[DistrictConfig] = field(default_factory=list)

    # POI type distribution per district character
    # keys: district character -> list of (poi_type_name, weight)
    poi_distributions: Dict[str, List[Tuple[str, float]]] = field(default_factory=dict)


# ------------------------------------------------------------------ #
# POI types and their integer codes (used as node features)
# ------------------------------------------------------------------ #

POI_TYPES = {
    "delivery":   0,
    "restaurant": 1,
    "shop":       2,
    "office":     3,
    "hospital":   4,
    "school":     5,
}

# Default time windows (start_h, end_h) per POI type
POI_TIME_WINDOWS = {
    "delivery":   (8,  20),
    "restaurant": (11, 22),
    "shop":       (9,  18),
    "office":     (8,  17),
    "hospital":   (0,  24),
    "school":     (8,  16),
}

_COMMERCIAL_POIS = [
    ("office", 0.40), ("shop", 0.30), ("restaurant", 0.20), ("delivery", 0.10)
]
_RESIDENTIAL_POIS = [
    ("delivery", 0.50), ("shop", 0.25), ("restaurant", 0.15), ("school", 0.10)
]
_MIXED_POIS = [
    ("delivery", 0.30), ("shop", 0.25), ("restaurant", 0.25), ("office", 0.20)
]
_TRANSPORT_POIS = [
    ("delivery", 0.55), ("office", 0.25), ("shop", 0.20)
]

_DEFAULT_POI_DIST = {
    "commercial": _COMMERCIAL_POIS,
    "residential": _RESIDENTIAL_POIS,
    "mixed": _MIXED_POIS,
    "transport": _TRANSPORT_POIS,
}


# ------------------------------------------------------------------ #
# London
# Road factor 1.38 calibrated from TfL journey time data.
# Districts cover Inner London (zone 1-2 roughly).
# ------------------------------------------------------------------ #

LONDON = CityConfig(
    name="London",
    country="UK",
    base_road_factor=1.38,
    asymmetry_sigma=0.06,   # ~6% asymmetry between i→j and j→i (one-ways)
    osm_query="Greater London, UK",
    poi_distributions=_DEFAULT_POI_DIST,
    districts=[
        DistrictConfig("City of London",  51.5155, -0.0922, 0.005, "commercial",  congestion=1.35, weight=1.5),
        DistrictConfig("Canary Wharf",    51.5054, -0.0235, 0.008, "commercial",  congestion=1.10, weight=1.0),
        DistrictConfig("West End",        51.5137, -0.1337, 0.010, "mixed",       congestion=1.40, weight=2.0),
        DistrictConfig("Shoreditch",      51.5247, -0.0793, 0.007, "mixed",       congestion=1.15, weight=1.2),
        DistrictConfig("Brixton",         51.4613, -0.1156, 0.008, "residential", congestion=1.10, weight=1.0),
        DistrictConfig("Camden",          51.5390, -0.1426, 0.007, "mixed",       congestion=1.20, weight=1.2),
        DistrictConfig("Greenwich",       51.4769,  0.0005, 0.009, "mixed",       congestion=1.05, weight=0.8),
        DistrictConfig("Hackney",         51.5450, -0.0553, 0.008, "residential", congestion=1.05, weight=1.0),
        DistrictConfig("Islington",       51.5386, -0.1028, 0.006, "residential", congestion=1.10, weight=0.9),
        DistrictConfig("Chelsea",         51.4871, -0.1698, 0.007, "mixed",       congestion=1.15, weight=1.0),
        DistrictConfig("Waterloo",        51.5036, -0.1143, 0.005, "transport",   congestion=1.25, weight=1.1),
        DistrictConfig("Stratford",       51.5423, -0.0029, 0.008, "mixed",       congestion=1.00, weight=0.8),
    ],
)


# ------------------------------------------------------------------ #
# Manhattan
# Road factor 1.25 — grid layout keeps detours short.
# Strong asymmetry from one-way avenues.
# ------------------------------------------------------------------ #

MANHATTAN = CityConfig(
    name="Manhattan",
    country="US",
    base_road_factor=1.25,
    asymmetry_sigma=0.10,   # higher: one-way avenues are very directional
    osm_query="Manhattan, New York City, New York, USA",
    poi_distributions=_DEFAULT_POI_DIST,
    districts=[
        DistrictConfig("Midtown",          40.7549, -73.9840, 0.007, "commercial",  congestion=1.50, weight=2.5),
        DistrictConfig("Financial District",40.7074,-74.0113, 0.005, "commercial",  congestion=1.30, weight=1.5),
        DistrictConfig("Upper East Side",  40.7736, -73.9566, 0.008, "residential", congestion=1.10, weight=1.2),
        DistrictConfig("Upper West Side",  40.7870, -73.9754, 0.007, "mixed",       congestion=1.10, weight=1.0),
        DistrictConfig("SoHo",             40.7238, -74.0027, 0.005, "mixed",       congestion=1.30, weight=1.2),
        DistrictConfig("East Village",     40.7265, -73.9815, 0.005, "mixed",       congestion=1.15, weight=1.0),
        DistrictConfig("Harlem",           40.8116, -73.9465, 0.009, "residential", congestion=1.05, weight=1.0),
        DistrictConfig("Chelsea",          40.7465, -74.0014, 0.006, "mixed",       congestion=1.20, weight=1.1),
        DistrictConfig("Hell's Kitchen",   40.7638, -73.9918, 0.005, "mixed",       congestion=1.25, weight=0.9),
        DistrictConfig("Tribeca",          40.7163, -74.0086, 0.004, "commercial",  congestion=1.15, weight=0.8),
    ],
)


# ------------------------------------------------------------------ #
# Paris
# Road factor 1.32 — Haussmann grid in centre, organic in outskirts.
# ------------------------------------------------------------------ #

PARIS = CityConfig(
    name="Paris",
    country="France",
    base_road_factor=1.32,
    asymmetry_sigma=0.07,
    osm_query="Paris, France",
    poi_distributions=_DEFAULT_POI_DIST,
    districts=[
        DistrictConfig("1er - Louvre",     48.8606,  2.3410, 0.005, "mixed",       congestion=1.30, weight=1.5),
        DistrictConfig("4e - Marais",      48.8536,  2.3550, 0.005, "mixed",       congestion=1.20, weight=1.3),
        DistrictConfig("6e - Saint-Germain",48.8490, 2.3340, 0.005, "mixed",       congestion=1.25, weight=1.2),
        DistrictConfig("8e - Champs-Elysées",48.8738,2.3014, 0.006, "commercial",  congestion=1.45, weight=1.5),
        DistrictConfig("9e - Opéra",       48.8759,  2.3397, 0.005, "commercial",  congestion=1.35, weight=1.2),
        DistrictConfig("11e - Bastille",   48.8586,  2.3765, 0.007, "mixed",       congestion=1.15, weight=1.2),
        DistrictConfig("13e - Gobelins",   48.8283,  2.3619, 0.008, "residential", congestion=1.00, weight=1.0),
        DistrictConfig("15e - Vaugirard",  48.8416,  2.2989, 0.009, "residential", congestion=1.00, weight=1.0),
        DistrictConfig("18e - Montmartre", 48.8867,  2.3431, 0.006, "mixed",       congestion=1.10, weight=1.0),
        DistrictConfig("20e - Belleville", 48.8661,  2.4020, 0.007, "residential", congestion=1.00, weight=0.9),
        DistrictConfig("La Défense",       48.8920,  2.2358, 0.007, "commercial",  congestion=1.10, weight=0.8),
    ],
)

ALL_CITIES = {
    "london":    LONDON,
    "manhattan": MANHATTAN,
    "paris":     PARIS,
}