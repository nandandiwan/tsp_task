"""
wildfire_generator.py
=====================
Part 3 — wildfire aerial-reconnaissance TSP instances.

A ``WildfireInstance`` models a single spotter aircraft / long-endurance
UAV planning one mission over an active fire complex. The aircraft must
overfly ``n`` observation waypoints, each of which carries a *priority*
(how important it is to image, derived from fire activity + structure
threat) and a *smoke density* (how degraded the sensor will be along
that part of the route).

What makes this different from a Euclidean TSP
----------------------------------------------
Two cost components push the optimal tour *away from* the spatial nearest
neighbour heuristic that dominates pure Euclidean TSP at scale:

1. **Smoke-weighted travel.** Each edge's cost is
   ``d(i, j) · (1 + α · ½(smoke[i] + smoke[j]))``. Pushing the aircraft
   through a heavy plume is slower; a slightly longer detour around the
   plume can be cheaper.
2. **Priority-weighted delay.** Cost grows with how *late* a high-priority
   waypoint is observed:
   ``λ · Σᵢ priority[tour[i]] · cum_time_to_reach[i]``.
   Visiting a low-priority but spatially-near waypoint first while a
   high-priority waypoint waits is exactly the kind of mistake a
   spatial-NN heuristic makes.

The first term is *edge-local* (a 2-opt swap changes it in O(1)).
The second is *position-dependent* — a 2-opt swap reversing positions
``[i+1..j]`` changes the cum-time of every waypoint in that segment.
The downstream solver design decision (see Phase B in the notebook
follow-up) is to:

  * use the **smoke-weighted travel cost only** during the cheap
    O(n·k)-per-pass NL-2-opt polish, and
  * make the **learned construction** responsible for getting the
    priority structure right *before* polish.

That split is why ML can earn its keep on this problem: spatial-NN by
construction cannot see priority; a GNN that takes priority as a node
feature absolutely can.

Geographic backdrop
-------------------
A synthetic "California-style" rectangular burn region (default
50 km × 50 km) with:

  * **Fire-lines** — 1-D piecewise-linear curves; most waypoints are
    sampled in a narrow band around them. Models the active perimeter
    of a fire-complex.
  * **Structures** — a small number of point clusters (towns / cabins)
    that drive up the priority of nearby waypoints.
  * **Smoke plumes** — Gaussian plumes emanating *downwind* from every
    point along every fire-line, summed into a smoke density field.
  * **Spot fires** — a small fraction of waypoints sampled uniformly
    away from the fire-lines (ember-storm outliers).

Wind direction is a single argument; everything downstream — plume
direction, plume elongation — derives from it.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Union

import numpy as np


# --------------------------------------------------------------------------- #
# Core data structure
# --------------------------------------------------------------------------- #

@dataclass
class WildfireInstance:
    """Single-aircraft wildfire reconnaissance TSP instance.

    The same minimum surface area as ``LargeTSPInstance`` (coords +
    lazy distance + cached k-NN) so any existing neighbourhood-based
    heuristic continues to work. Two extra per-node feature arrays
    (``priority``, ``smoke``) drive the wildfire-specific cost, which
    is *not* a simple sum of edge weights — see ``tour_cost``.

    Cost coefficients
    -----------------
    ``smoke_alpha`` is the multiplier on the smoke factor in the
    travel cost (``1 + α · avg_smoke`` per edge). ``priority_lambda``
    is the per-unit weight on the priority-delay term, sized so that
    at generation defaults the two cost components are within an
    order of magnitude of each other (otherwise one would dominate
    and the problem reduces to plain Euclidean or plain priority
    sorting).
    """

    # Geometry + features
    coords:   np.ndarray                              # (n, 2)
    priority: np.ndarray                              # (n,), in [0, 1]
    smoke:    np.ndarray                              # (n,), in [0, 1]

    # Cost coefficients
    # priority_lambda is scaled by 1/n inside ``tour_cost``, so this knob
    # stays meaningful across instance sizes. At priority_lambda ≈ 5.0
    # and smoke_alpha ≈ 2.5 the three cost drivers (travel, smoke
    # detour, priority delay) all sit in the same order of magnitude.
    # Crucially smoke_alpha of 2.5 means crossing a peak plume can
    # *triple* an edge's cost — that's strong enough to make routing
    # around the plume worthwhile, not just a soft tax.
    smoke_alpha:     float = 2.5
    priority_lambda: float = 5.0

    # Metadata (mostly for plotting + sanity)
    structures: Optional[np.ndarray]      = None     # (k, 2)
    firelines:  Optional[List[np.ndarray]] = None    # list of (m_l, 2) polylines
    name:       str                       = "wildfire_inst"
    extra:      Dict[str, Any]            = field(default_factory=dict)

    # Lazy caches (mirror LargeTSPInstance)
    _kdtree:    Any  = field(default=None, init=False, repr=False, compare=False)
    _knn_cache: Dict = field(default_factory=dict, init=False, repr=False, compare=False)

    # -------- core API mirroring LargeTSPInstance -------- #

    @property
    def n(self) -> int:
        return self.coords.shape[0]

    def dist(
        self,
        i: Union[int, np.ndarray],
        j: Union[int, np.ndarray],
    ) -> Union[float, np.ndarray]:
        """Raw Euclidean distance (km). Same broadcast semantics as
        ``LargeTSPInstance.dist`` so neighbour-list 2-opt et al just work.
        """
        a = self.coords[i]; b = self.coords[j]
        diff = a - b
        if diff.ndim == 1:
            return float(np.sqrt((diff ** 2).sum()))
        return np.sqrt((diff ** 2).sum(axis=-1))

    def knn(self, k: int) -> np.ndarray:
        """k spatially nearest neighbours per node (excludes self)."""
        if k in self._knn_cache:
            return self._knn_cache[k]
        if self._kdtree is None:
            from scipy.spatial import cKDTree
            self._kdtree = cKDTree(self.coords)
        _, idx = self._kdtree.query(self.coords, k=k + 1)
        out = idx[:, 1:]
        self._knn_cache[k] = out
        return out

    # -------- wildfire-specific cost functions -------- #

    def smoke_weighted_dist(
        self,
        i: Union[int, np.ndarray],
        j: Union[int, np.ndarray],
    ) -> Union[float, np.ndarray]:
        """Edge travel cost = Euclidean × (1 + α · ½(smoke[i] + smoke[j]))."""
        d = self.dist(i, j)
        s = 0.5 * (self.smoke[i] + self.smoke[j])
        return d * (1.0 + self.smoke_alpha * s)

    def tour_length(self, tour: np.ndarray) -> float:
        """Travel-only cost (smoke-weighted). Same signature as
        ``LargeTSPInstance.tour_length`` so existing baselines reading
        an instance through that interface still work — but note this
        does *not* include the priority-delay term. Use ``tour_cost``
        for the full wildfire objective.
        """
        tour = np.asarray(tour)
        nxt = np.roll(tour, -1)
        return float(self.smoke_weighted_dist(tour, nxt).sum())

    def tour_cost(
        self,
        tour: np.ndarray,
        breakdown: bool = False,
    ) -> Union[float, Dict[str, float]]:
        """Full wildfire cost = smoke-weighted travel + λ · priority-delay.

        The priority-delay term is computed for the *open* tour:
        ``Σᵢ priority[tour[i]] · cum_travel_to_reach_i``, with
        ``cum_travel_to_reach_i`` defined as the sum of edge
        (smoke-weighted) travel costs from ``tour[0]`` up to *just
        before* visiting ``tour[i]``. Position 0 has cost 0
        (already at the start). The return-edge ``tour[-1] → tour[0]``
        contributes to travel but not to priority-delay.

        Parameters
        ----------
        tour : np.ndarray
            A permutation of ``[0, n)``. Index 0 is the start.
        breakdown : bool
            If True, also return travel + priority-delay separately.
        """
        tour = np.asarray(tour, dtype=np.int64)
        nxt  = np.roll(tour, -1)
        edge_costs = self.smoke_weighted_dist(tour, nxt)            # (n,)

        travel = float(edge_costs.sum())

        # cum_time[i] = travel cost incurred *before* visiting tour[i]
        # tour[0] is visited at time 0; tour[i>0] at sum of edge_costs[0..i-1]
        cum_time = np.concatenate([[0.0], np.cumsum(edge_costs[:-1])])
        priority_delay = float((self.priority[tour] * cum_time).sum())

        # Normalize priority_lambda by n so the weight is scale-invariant.
        # See class docstring for the derivation: priority_delay grows as
        # O(n²) (n waypoints × O(n) cum_time per waypoint) while travel
        # grows as O(n) (for fixed-density instances), so without 1/n
        # normalisation priority would dominate at large n.
        lam_eff = self.priority_lambda / max(self.n, 1)
        weighted_priority = lam_eff * priority_delay

        total = travel + weighted_priority
        if breakdown:
            return {"travel": travel,
                    "priority_delay_raw": priority_delay,
                    "priority_delay_weighted": weighted_priority,
                    "total": total,
                    "priority_share": weighted_priority / total if total > 0 else 0.0}
        return total

    def summary(self) -> str:
        return (
            f"WildfireInstance(name={self.name!r}, n={self.n}, "
            f"smoke_alpha={self.smoke_alpha}, "
            f"priority_lambda={self.priority_lambda}, "
            f"mean_priority={self.priority.mean():.2f}, "
            f"mean_smoke={self.smoke.mean():.2f})"
        )


# --------------------------------------------------------------------------- #
# Helper — distance from N points to a line segment, vectorised
# --------------------------------------------------------------------------- #

def _points_to_segment_dist(
    pts: np.ndarray,   # (n, 2)
    a:   np.ndarray,   # (2,)
    b:   np.ndarray,   # (2,)
) -> np.ndarray:
    """Perpendicular distance from each point in ``pts`` to the line
    segment ab (not the infinite line; clamps to endpoints)."""
    ab    = b - a
    ab_sq = float((ab * ab).sum())
    if ab_sq < 1e-12:
        return np.sqrt(((pts - a) ** 2).sum(axis=-1))
    ap = pts - a                                       # (n, 2)
    t  = (ap @ ab) / ab_sq                             # (n,) projection param
    t  = np.clip(t, 0.0, 1.0)
    proj = a + t[:, None] * ab                         # (n, 2)
    return np.sqrt(((pts - proj) ** 2).sum(axis=-1))   # (n,)


def _points_to_polyline_dist(
    pts: np.ndarray,                  # (n, 2)
    polyline: np.ndarray,             # (m, 2) — m >= 2
) -> np.ndarray:
    """Minimum distance from each point to any segment in the polyline."""
    out = np.full(pts.shape[0], np.inf)
    for s in range(polyline.shape[0] - 1):
        d = _points_to_segment_dist(pts, polyline[s], polyline[s + 1])
        out = np.minimum(out, d)
    return out


# --------------------------------------------------------------------------- #
# Main generator
# --------------------------------------------------------------------------- #

def _make_fireline(rng: np.random.Generator,
                   region_size: float,
                   n_segments_range=(4, 8),
                   seg_len_range=(4.0, 12.0),
                   heading_jitter: float = 0.55) -> np.ndarray:
    """Sample one piecewise-linear fire-line as an (m, 2) polyline.

    Starts at a random interior point, walks with a random initial
    heading, then makes ``n_segments_range[0]..n_segments_range[1]``
    bends with bounded direction changes.
    """
    n_seg = int(rng.integers(n_segments_range[0], n_segments_range[1] + 1))
    x = float(rng.uniform(0.15 * region_size, 0.85 * region_size))
    y = float(rng.uniform(0.15 * region_size, 0.85 * region_size))
    heading = float(rng.uniform(0.0, 2.0 * np.pi))
    pts = [(x, y)]
    for _ in range(n_seg):
        length   = float(rng.uniform(*seg_len_range))
        heading += float(rng.uniform(-heading_jitter, heading_jitter))
        x += length * np.cos(heading); x = float(np.clip(x, 0.0, region_size))
        y += length * np.sin(heading); y = float(np.clip(y, 0.0, region_size))
        pts.append((x, y))
    return np.asarray(pts, dtype=np.float64)


def generate_wildfire_complex(
    n: int,
    seed: int = 0,
    # geographic backdrop
    region_size:        float = 50.0,        # km × km square
    n_firelines:        int   = 3,
    n_structures:       int   = 5,
    wind_angle_rad:     float = 0.6,         # 0 = +x; default WSW-ish
    # waypoint distribution — most observation cells are along fire-lines
    # (low base priority), a smaller fraction near structures (high priority),
    # a few scattered spot-fires (mid priority).
    fireline_fraction:  float = 0.55,
    structure_fraction: float = 0.30,
    fireline_jitter:    float = 0.9,         # std (km) of waypoint scatter around fire-line
    structure_jitter:   float = 1.4,         # std (km) of waypoint scatter around structures
    # priority field — DELIBERATELY decorrelated from spatial neighbour
    # distance. The fireline contribution is small (background "interesting
    # but not urgent"); the structure contribution is a sharp peak (urgent
    # because homes are at risk). That puts high-priority waypoints in a
    # handful of *spatially scattered* clusters which the optimum tour
    # must chase out of spatial order.
    fireline_priority_decay:    float = 1.5,    # km — narrow band of fire-line priority
    fireline_priority_max:      float = 0.20,   # cap on fire-line contribution
    structure_priority_decay:   float = 1.8,    # km — sharp Gaussian peak around structures
    structure_priority_max:     float = 0.95,   # cap on structure contribution
    # smoke field — 2-3 sharp plumes, not coverage-everywhere
    n_plumes:                   int   = 3,
    plume_sigma_down:           float = 5.0,    # km — plume length downwind
    plume_sigma_cross:          float = 1.6,    # km — plume width
    plume_intensity:            float = 0.95,   # peak smoke value at plume source
    # noise + cost coefficients
    priority_noise:     float = 0.03,
    smoke_alpha:        float = 2.5,
    priority_lambda:    float = 5.0,
    name:               Optional[str] = None,
) -> WildfireInstance:
    """Generate a single synthetic Cal-Fire-style wildfire complex.

    The defaults are tuned so that:

      * mean priority ≈ 0.3, with a heavy upper tail near fire-lines + structures
      * mean smoke ≈ 0.2, with plumes covering ~30% of the region
      * priority-delay contribution and travel-cost contribution sit
        within an order of magnitude of each other at n = 1000-5000
        (so neither dominates and the problem is genuinely multi-objective)

    Returns
    -------
    WildfireInstance
        With ``extra`` carrying generation knobs and the wind vector
        for downstream visualisation / reproducibility.
    """
    rng = np.random.default_rng(seed)

    # ---- 1. Fire-lines + structures ---- #
    firelines  = [_make_fireline(rng, region_size) for _ in range(n_firelines)]
    structures = rng.uniform(0.05 * region_size, 0.95 * region_size,
                             size=(n_structures, 2))

    # ---- 2. Waypoint placement ---- #
    n_fl = int(round(fireline_fraction  * n))
    n_st = int(round(structure_fraction * n))
    n_sp = n - n_fl - n_st                                # spot-fire remainder

    coords = np.empty((n, 2), dtype=np.float64)

    # 2a. Along fire-lines — pick a fireline, then a segment within it, then a t.
    fl_choice  = rng.integers(0, n_firelines, size=n_fl)
    fl_jit     = rng.normal(scale=fireline_jitter, size=(n_fl, 2))
    for i in range(n_fl):
        fl = firelines[fl_choice[i]]
        seg = int(rng.integers(0, fl.shape[0] - 1))
        t   = float(rng.random())
        coords[i] = fl[seg] + t * (fl[seg + 1] - fl[seg]) + fl_jit[i]

    # 2b. Near structures.
    st_choice = rng.integers(0, n_structures, size=n_st)
    st_jit    = rng.normal(scale=structure_jitter, size=(n_st, 2))
    coords[n_fl:n_fl + n_st] = structures[st_choice] + st_jit

    # 2c. Spot fires — uniform across the region.
    coords[n_fl + n_st:] = rng.uniform(0.0, region_size, size=(n_sp, 2))

    # Clip everything into the burn region; shuffle so spot-fires aren't all at the end.
    coords = np.clip(coords, 0.0, region_size)
    perm = rng.permutation(n)
    coords = coords[perm]

    # ---- 3. Priority field ---- #
    # Two contributions, both capped (NOT max-ed) so structures dominate
    # by design. The fireline term is a thin band of "background interest";
    # the structure term is a sharp Gaussian peak.
    priority = np.zeros(n)

    # 3a. Fire-line contribution — narrow band, low max.
    fireline_dist = np.full(n, np.inf)
    for fl in firelines:
        d = _points_to_polyline_dist(coords, fl)
        fireline_dist = np.minimum(fireline_dist, d)
    fireline_term = fireline_priority_max * np.exp(-fireline_dist / fireline_priority_decay)

    # 3b. Structure contribution — sharp Gaussian peak (using squared dist
    # in the exponent makes the falloff much steeper than the fire-line
    # exponential decay, so structures look like point peaks).
    struct_d = np.sqrt(((coords[:, None] - structures[None]) ** 2).sum(-1))  # (n, k)
    struct_min = struct_d.min(axis=1)
    structure_term = structure_priority_max * np.exp(
        -(struct_min ** 2) / (2.0 * structure_priority_decay ** 2)
    )

    # Combine (additive, then clip — both can fire if a structure happens to
    # sit on a fire-line, which is realistic).
    priority = fireline_term + structure_term
    priority = np.clip(priority + rng.uniform(0, priority_noise, size=n), 0.0, 1.0)

    # ---- 4. Smoke field ---- #
    # ``n_plumes`` distinct sharp plumes. Each plume sits at a randomly-picked
    # fire-line *segment midpoint* (not every vertex), giving a few
    # well-separated smoke columns rather than a uniform haze. Wind sets
    # plume orientation; cross-wind width is much narrower than down-wind
    # length so the plumes look like real-world fire-column shadows.
    wind = np.array([np.cos(wind_angle_rad), np.sin(wind_angle_rad)])
    perp = np.array([-wind[1], wind[0]])

    # Collect candidate plume source points from all fire-line segment midpoints.
    candidates = []
    for fl in firelines:
        for s in range(fl.shape[0] - 1):
            candidates.append(0.5 * (fl[s] + fl[s + 1]))
    candidates = np.asarray(candidates, dtype=np.float64)
    n_plumes_eff = min(n_plumes, candidates.shape[0])
    chosen_idx = rng.choice(candidates.shape[0], size=n_plumes_eff, replace=False)
    plume_centers = candidates[chosen_idx]

    smoke = np.zeros(n)
    for pc in plume_centers:
        rel       = coords - pc                       # (n, 2)
        down_wind = rel @ wind                        # (n,)
        cross     = rel @ perp                        # (n,)
        contrib = np.where(
            down_wind > 0.0,
            plume_intensity * np.exp(
                -(down_wind ** 2) / (2.0 * plume_sigma_down  ** 2)
                -(cross     ** 2) / (2.0 * plume_sigma_cross ** 2)
            ),
            0.0,
        )
        # Sum (not max) so overlapping plumes are extra-thick, then clip.
        smoke = smoke + contrib

    smoke = np.clip(smoke, 0.0, 1.0)

    inst = WildfireInstance(
        coords=coords,
        priority=priority,
        smoke=smoke,
        smoke_alpha=smoke_alpha,
        priority_lambda=priority_lambda,
        structures=structures,
        firelines=firelines,
        name=name or f"wildfire_n{n}_s{seed}",
        extra={
            "seed":              seed,
            "region_size":       region_size,
            "wind_angle_rad":    wind_angle_rad,
            "n_firelines":       n_firelines,
            "n_structures":      n_structures,
            "fireline_fraction": fireline_fraction,
            "plume_centers":     plume_centers,
        },
    )
    return inst


# --------------------------------------------------------------------------- #
# Quick self-test when run directly
# --------------------------------------------------------------------------- #

if __name__ == "__main__":
    for seed in range(3):
        inst = generate_wildfire_complex(n=500, seed=seed)
        cost = inst.tour_cost(np.arange(inst.n), breakdown=True)
        print(inst.summary())
        print(f"  random tour cost: travel={cost['travel']:.1f}  "
              f"priority_delay(raw)={cost['priority_delay_raw']:.1f}  "
              f"weighted={cost['priority_delay_weighted']:.1f}  "
              f"total={cost['total']:.1f}")
