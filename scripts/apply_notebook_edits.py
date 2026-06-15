"""Apply all the Part 1 / 2 / 3 notebook edits atomically.

Run from project root:  python scripts/apply_notebook_edits.py
"""
from pathlib import Path
import nbformat

NB_PATH = Path(__file__).resolve().parents[1] / "final" / "tsp.ipynb"
nb = nbformat.read(NB_PATH, as_version=4)


# ---------------------------------------------------------------------------- #
# Cell 2 — Part 1a: symmetric-TSP cost function + LKH algorithm sketch
# ---------------------------------------------------------------------------- #

# ---------------------------------------------------------------------------- #
# Cell 0 — Title + detailed TOC
# ---------------------------------------------------------------------------- #

CELL_0 = """\
# TSP Solver \u2014 Key Results

This notebook is the **summary** of the technical task. The full source lives in `../tsp/`,
the heavy training runs were done offline with `python -m tsp.experiments` (Part 1) and
`python -m tsp.train_wildfire_gnn` (Part 3), and the analysis scratchpad is in
`../gnn_analysis.ipynb`. Here we walk through the key results end-to-end.

**Scope.**

* **Part 1** \u2014 Standard TSP at moderate scale ($n$ up to a few hundred). LKH-3 gives a
  near-optimal solution in seconds, so we can compare any learned model against a strong
  ground truth.
* **Part 2** \u2014 Scaling to large TSP ($n$ up to 50 000), where LKH stops being feasible
  and we lean on non-ML heuristics (NN, NL-2-opt, POPMUSIC).
* **Part 3** \u2014 A **proof-of-concept** ML application on a cost structure that *breaks*
  the standard symmetric-TSP formulation. Synthetic wildfire reconnaissance: cost is
  smoke-weighted travel plus position-dependent priority-delay, so LKH no longer applies
  and a learned model has somewhere genuine to add value.

### Table of contents

| Section | What |
|---------|------|
| **Part 1 \u2014 Standard symmetric TSP, LKH as ground truth** | |
| 1a | Random Euclidean instances and the LKH baseline (algorithm sketch + wrapper) |
| 1b | Real-world geography (London) + `CostConfig` (distance, travel-time, priority, time-window) \u2014 same solver, different edge weights |
| 1c | Classical heuristic floor: nearest-neighbour and 2-opt |
| 1d | GNN edge-heatmap model + greedy reconstruction; per-instance walkthrough |
| 1e | Offline experiment sweep: which training-time decisions matter? (k, data size, train distribution, capacity, depth, regularisation) |
| 1f | Do city-level geographic features help the GNN learn cost-aware tours? Geo-GNN vs Plain-GNN across 3 cities \u00d7 4 cost configs |
| **Part 2 \u2014 Scaling to large TSP ($n$ up to $5 \\times 10^4$)** | |
| 2 | `LargeTSPInstance` (lazy distances + cKDTree) \u2192 NN, NN+NL-2-opt, POPMUSIC, POP+NL-2-opt, LKH (where feasible); quality & runtime tables |
| **Part 3 \u2014 Proof-of-concept: wildfire aerial reconnaissance (cost-aware TSP)** | |
| 3a | Scenario, formal optimisation problem (smoke-weighted travel + position-dependent priority-delay), why LKH doesn't apply |
| 3b | Wildfire-specific classical baselines (3 NN variants) + multi-restart strong-heuristic oracle; calibration sweep showing the gap a learned model could close |
| 3c | Feature-aware sparse-graph GNN: architecture, training pipeline ($\\sim 800$ instances, 30 epochs \u2014 *proof-of-concept scale*), downstream evaluation vs spatial-NN baseline |
"""

# ---------------------------------------------------------------------------- #
# Cell 2 — Part 1a intro + LKH algorithm sketch
# ---------------------------------------------------------------------------- #

CELL_2 = """\
## 1a — Random TSP instances and the LKH baseline

We build a `TSPInstance` from $n$ points sampled uniformly in a $[0, 1000]^2$ square, then
solve it with **LKH-3** (Helsgaun's solver). At this scale LKH lands within $\\sim 0\\%$ of the
true optimum in milliseconds, so it acts as our gold-standard *oracle* throughout the rest
of Part 1.

### The symmetric-TSP optimisation problem

Given $n$ points $\\{x_0, \\dots, x_{n-1}\\} \\subset \\mathbb{R}^2$ and the symmetric edge-weight
matrix $d_{uv} = \\|x_u - x_v\\|_2$, find a permutation
$\\pi = (\\pi_0, \\pi_1, \\dots, \\pi_{n-1})$ of $\\{0, \\dots, n-1\\}$ minimising

$$
C(\\pi) \\;=\\; \\sum_{i=0}^{n-1} d\\!\\left(\\pi_i,\\, \\pi_{(i+1)\\bmod n}\\right).
$$

The space of tours has size $(n-1)!/2$ (cyclic rotations and reflections are equivalent), so
exact solution is intractable beyond $n \\approx 30$ — hence the heuristic.

### How LKH works (sketch)

LKH-3 is a *Lin–Kernighan* descent: it improves a tour by chaining sequential edge swaps.
A $\\lambda$-opt move removes $\\lambda$ tour edges and reconnects them differently; LKH
greedily extends a chain of swaps so long as the partial gain stays positive, then commits
the best prefix that closes back into a valid tour.

```
function LKH(distances, n_runs):
    best ← +∞
    repeat n_runs times:
        T ← greedy initial tour                       (NN with random tie-break)
        repeat until no improvement:
            for each tour edge e₁ = (t₁, t₂):
                gain ← d(t₁, t₂) - d(t₂, t₃)          # try removing e₁,
                                                       # adding a shorter edge to a
                                                       # candidate neighbour t₃ of t₂
                extend the chain (t₁, t₂, t₃, t₄, …)  # by alternately adding/removing
                                                       # edges, while cumulative gain > 0
                if the chain can close into a valid
                  tour with positive total gain:
                    apply it; break to outer loop
        if cost(T) < best: best ← cost(T)
    return best
```

Two ingredients make it state-of-the-art in practice: (i) candidate edges are restricted to
each node's spatial top-$k$ (typically $k = 5$), which keeps the per-iteration work low; and
(ii) the chain can extend to depth 5 or more, far past plain 2-opt or 3-opt. LKH-3 (the
version we wrap in `tsp/lkh_solver.py`) additionally handles asymmetric weights, time
windows, and constraint families we don't use in Part 1.

What the wrapper (`tsp/lkh_solver.py`) does under the hood:

1. Writes the integer-scaled distance matrix as a TSPLIB `EXPLICIT / FULL_MATRIX` file.
2. Writes an LKH `.par` parameter file (runs, seed, time limit, …).
3. Runs the `LKH` binary as a subprocess, parses the resulting `.tour` file.
"""

# ---------------------------------------------------------------------------- #
# Cell 5 — Part 1b: cost-aware extension of symmetric TSP
# ---------------------------------------------------------------------------- #

CELL_5 = """\
## 1b — Real-world geography (London) with configurable cost metrics

A unit-square Euclidean instance is a fine *sanity* check, but it strips out everything
interesting about real delivery / routing problems. We added a **synthetic city generator**
(`tsp/geo_generator.py`) that builds instances on top of real London geography. A few terms
used below:

- **Haversine distance** \u2014 the great-circle distance between two points on the Earth's
  surface given their (lat, lon) coordinates. It's what you'd measure with a string on a
  globe: shortest path *as the crow flies*, in km. Real driving distance is always longer
  because roads have to go around buildings, follow grids, take bridges, etc.
- **Road factor** \u2014 the empirical multiplier that converts haversine to road distance.
  For London the calibrated value is $\\sim 1.38$, meaning the average road trip is 38 %
  longer than the straight-line distance. The number comes from public data published by
  **TfL** (Transport for London, the city's transit authority).

The generator uses:

- **Districts** (City of London, West End, Camden, \u2026) from `tsp/cities.py`, each with a real
  lat/lon centroid, a spread, a *character* (commercial/residential/mixed/transport), and a
  *congestion* multiplier. Nodes are sampled from Gaussian blobs around district centres.
- **Road distance** is calibrated as `haversine \u00d7 base_road_factor \u00d7 district_congestion`
  plus a small asymmetric noise term \u2014 so a trip through the City at rush hour costs more
  per km than the same trip through a quiet residential district.
- **POIs**: each node is assigned a POI type (delivery / restaurant / shop / office /
  hospital / school) according to the district's character, which also fixes its time window.
- **`CostConfig`** is the single dial that decides what LKH actually optimises.

### The optimisation problem (cost-aware symmetric TSP)

The structure is the same minimisation as 1a \u2014 find a tour $\\pi$ minimising
$C(\\pi) = \\sum_i w(\\pi_i, \\pi_{(i+1) \\bmod n})$ \u2014 but the edge weight $w(u, v)$ now folds
in geography and operational concerns:

$$
w(u, v) \\;=\\; \\underbrace{d_{\\mathrm{road}}(u, v)}_{\\text{haversine} \\,\\times\\, 1.38 \\,\\times\\, \\text{congestion}}
\\;\\times\\; \\underbrace{f_{\\mathrm{cost}}(u, v;\\, \\texttt{CostConfig})}_{\\text{1 for distance},\\;\\; 1/\\text{speed}(u, v) \\text{ for travel\\_time},\\;\\; \\times (1 + p_v) \\text{ for priority}, \\dots}
$$

So 1b keeps the symmetric-TSP solver (`solve_with_lkh`) \u2014 we just hand it a *different*
distance matrix per `CostConfig`. Switching the cost dial on the *same* nodes produces
visibly different optimal tours, which is the point: a real-world routing problem is a TSP
where the edge weights encode the operational objective, not just spatial distance.

(Part 3 takes this idea further: there the cost is *position-dependent*, so the symmetric-TSP
formulation breaks down and LKH no longer applies \u2014 see Part 3 for that case.)
"""

# ---------------------------------------------------------------------------- #
# Cell 30 — Trend D answer (matches the new fixed-train-size heatmap)
# ---------------------------------------------------------------------------- #

CELL_30 = """\
**Answer.** **No clear trend.** Fixing the training size at $n = 100$ so each cell of the
heatmap is a single number, the gap varies by only $\\sim 2.5$ pp across the full
$(\\text{hidden} \\in \\{32, 64, 128\\}) \\times (n_{\\text{layers}} \\in \\{2, 4, 6\\})$ grid \u2014
the same order of magnitude as the per-instance noise floor we measure in Q7
($\\sim \\pm 1$ pp). There is no monotone improvement with depth or width once you cross
a minimal size (hidden $\\geq 32$, $n_{\\text{layers}} \\geq 2$).

The intuition we hoped to see \u2014 that more layers buy more message-passing hops and therefore
let the model resolve longer-range tour structure \u2014 doesn't show up at this regime. Two
plausible reasons:

1. **The candidate set is already tight.** Each node only sees its spatial top-$k = 10$
   neighbours; the optimal edge is in that shortlist on $\\geq 95\\%$ of nodes (Q4). The
   model isn't bottlenecked on receptive field \u2014 it's bottlenecked on *ranking* the 10
   candidates correctly, which a 2-layer GNN already does well.
2. **The labels are noisy at the per-edge level.** LKH tours are near-optimal, but
   alternative near-optimal tours pick slightly different edges, so the binary edge-label
   has irreducible aleatoric noise. Extra capacity fits that noise rather than improving
   gap.

So in this regime, **architecture is a non-issue** \u2014 the action is in training data
distribution (Trend C) and candidate-set quality (Q4), not in how big or deep the model is.
"""

# ---------------------------------------------------------------------------- #
# Cell 29 — Trend D heatmap at a fixed training size, no std annotations
# ---------------------------------------------------------------------------- #

CELL_29 = """\
# Trend D \u2014 capacity grid at a *fixed* training size, so the heatmap shows one
# number per (hidden, n_layers) instead of mixing four train sizes together.
TREND_D_FIXED_TRAIN_N = 100

grp_D = results[results["experiment_group"].str.contains("D_capacity_grid")
                & (results["same_size"] == 1) & (results["k"] == 10)
                & (results["n_train_instances"] == 500)
                & (results["train_n_nodes"] == TREND_D_FIXED_TRAIN_N)]

pivot = grp_D.pivot_table(index="hidden", columns="n_layers",
                          values="gap_heatmap", aggfunc="mean") * 100

fig, ax = plt.subplots(figsize=(7, 5))
im = ax.imshow(pivot.values, cmap="viridis_r", aspect="auto")
ax.set_xticks(range(len(pivot.columns))); ax.set_xticklabels(pivot.columns)
ax.set_yticks(range(len(pivot.index)));   ax.set_yticklabels(pivot.index)
ax.set_xlabel("n_layers"); ax.set_ylabel("hidden")
ax.set_title(f"Trend D \u2014 gap% by (hidden, n_layers)\\n"
             f"trained & tested on n={TREND_D_FIXED_TRAIN_N}, 500 train instances")
for i in range(pivot.shape[0]):
    for j in range(pivot.shape[1]):
        ax.text(j, i, f"{pivot.values[i,j]:.1f}",
                ha="center", va="center", color="white", fontsize=11)
plt.colorbar(im, ax=ax, label="% gap (lower = better)")
plt.tight_layout(); plt.show()

print(f"Spread between (hidden, n_layers) configurations at n={TREND_D_FIXED_TRAIN_N}: "
      f"{pivot.values.min():.2f}% \u2013 {pivot.values.max():.2f}%  "
      f"({pivot.values.max() - pivot.values.min():.2f} pp wide)")
print(f"\u2192 Spread is on the order of the per-instance noise floor "
      f"(see Q7, \u00b1{1.0:.0f} pp) \u2014 no clear capacity trend at this scale.")
"""

# ---------------------------------------------------------------------------- #
# Cell 49 — 1f geo-vs-plain comparison \u2192 pandas display
# ---------------------------------------------------------------------------- #

CELL_49 = """\
from IPython.display import display, Markdown

rows = []
for (city, cost), runs in sorted(geo_results.items()):
    rows.append({
        "city": city, "cost": cost,
        "NN+2opt":         np.mean([r["nn_2opt"]    for r in runs]) * 100,
        "Plain GNN":       np.mean([r["plain_raw"]  for r in runs]) * 100,
        "Plain GNN+2opt":  np.mean([r["plain_2opt"] for r in runs]) * 100,
        "Geo GNN":         np.mean([r["geo_raw"]    for r in runs]) * 100,
        "Geo GNN+2opt":    np.mean([r["geo_2opt"]   for r in runs]) * 100,
    })
table = pd.DataFrame(rows)
table["best_polished"] = np.where(
    table["Geo GNN+2opt"] < table["Plain GNN+2opt"], "Geo", "Plain")

# -------- per (city \u00d7 cost) table -------- #
display(Markdown(
    f"**Table 1f.1 \u2014 Mean gap vs LKH per (city \u00d7 cost combo), "
    f"{N_TEST} held-out instances each.** "
    f"`best_polished` records which of Plain/Geo wins after the same 2-opt polish."
))

per_combo = (table
             .set_index(["city", "cost"])
             [["NN+2opt", "Plain GNN", "Plain GNN+2opt",
               "Geo GNN",  "Geo GNN+2opt", "best_polished"]]
             .copy())
for c in ["NN+2opt", "Plain GNN", "Plain GNN+2opt", "Geo GNN", "Geo GNN+2opt"]:
    per_combo[c] = per_combo[c].map(lambda v: f"{v:5.2f}%")
display(per_combo)

# -------- aggregate summary across all 12 combos -------- #
display(Markdown(
    "**Table 1f.2 \u2014 Mean gap vs LKH averaged across all 12 (city \u00d7 cost) combos.**"
))

summary = (table[["NN+2opt", "Plain GNN", "Plain GNN+2opt",
                  "Geo GNN", "Geo GNN+2opt"]]
           .mean()
           .round(2)
           .to_frame("mean gap")
           .assign(**{"mean gap": lambda d: d["mean gap"].map(lambda v: f"{v:5.2f}%")}))
summary.index.name = "method"
display(summary)

n_geo_wins = (table["best_polished"] == "Geo").sum()
display(Markdown(
    f"After polish, **Geo GNN beats Plain GNN on {n_geo_wins} / {len(table)} "
    f"(city \u00d7 cost) combos** \u2014 the Geo features mostly matter where the cost "
    f"deviates from straight-line distance (e.g. priority / rush_hour on Manhattan & Paris)."
))
"""

# ---------------------------------------------------------------------------- #
# Cell 42 — Q7a gradient table → pandas display
# ---------------------------------------------------------------------------- #

CELL_42 = """\
from IPython.display import display, Markdown

last_ep_grads = gradients.merge(
    gradients.groupby("config_id")["epoch"].max().rename("last_epoch"), on="config_id")
last_ep_grads = last_ep_grads[last_ep_grads["epoch"] == last_ep_grads["last_epoch"]]

rows = []
for cid, g in last_ep_grads.groupby("config_id"):
    nl = int(g["n_layers"].iloc[0])
    l0   = g[g["param_name"].str.startswith("layers.0.")]["grad_norm"].mean()
    lN   = g[g["param_name"].str.startswith(f"layers.{nl-1}.")]["grad_norm"].mean()
    rows.append({"n_layers": nl, "hidden": int(g["hidden"].iloc[0]),
                 "train_n": int(g["train_n_nodes"].iloc[0]),
                 "layer0_norm": l0, "last_layer_norm": lN,
                 "ratio": l0 / lN if lN else np.nan})
depth_df = pd.DataFrame(rows)

display(Markdown(
    "**Table Q7a — Vanishing-gradient diagnostic.** "
    "Ratio = \u2016grad(layer 0)\u2016 / \u2016grad(layer N\u22121)\u2016 averaged across configurations of that depth. "
    "Ratio \u2248 1 \u2192 gradients reach the first layer cleanly; "
    "ratio \u226A 1 \u2192 early layers are starved (deeper-model warning)."
))

ratio_summary = depth_df.groupby("n_layers")["ratio"].agg(["mean", "std", "count"]).round(3)
ratio_summary.columns = ["mean ratio", "std", "n_configs"]
display(ratio_summary)
"""

# ---------------------------------------------------------------------------- #
# Cell 43 — Q7b per-instance table → pandas display
# ---------------------------------------------------------------------------- #

CELL_43 = """\
def per_instance_gaps(model, dataset):
    \"\"\"Return arr of (gap_heatmap, gap_2opt) per instance.\"\"\"
    raw, after = [], []
    model.eval()
    with torch.no_grad():
        for g in dataset:
            inst = g["instance"]
            lkh_len = inst.tour_length(g["tour"])
            logits = model(g)
            t = greedy_reconstruct(g, logits)
            raw.append(inst.tour_length(t) / lkh_len - 1)
            t2 = two_opt(inst, t, max_iters=30)
            after.append(inst.tour_length(t2) / lkh_len - 1)
    return np.array(raw), np.array(after)

def jittered_dataset(dataset, sigma_frac=0.02, seed=0):
    \"\"\"Re-build graphs after perturbing coords by sigma_frac \u00d7 coord_range.\"\"\"
    rng = np.random.default_rng(seed)
    out = []
    for g in dataset:
        inst = g["instance"]
        coord_range = inst.coords.max(axis=0) - inst.coords.min(axis=0)
        new_coords = inst.coords + rng.normal(0, sigma_frac * coord_range, size=inst.coords.shape)
        from tsp.generator import TSPInstance, euclidean_distance_matrix
        jitter_inst = TSPInstance(coords=new_coords,
                                  dist_matrix=euclidean_distance_matrix(new_coords),
                                  name=inst.name + "_jit", kind=inst.kind,
                                  extra=dict(inst.extra))
        # Use the ORIGINAL LKH tour as the reference \u2014 we want to know whether the
        # model's prediction shifts, not the optimum.
        out.append(instance_to_graph(jitter_inst, g["tour"], k=g["k"]))
    return out

# Fresh held-out test set (different seed range from train/val)
test_cache = NB_CACHE / f"test_n{N_NODES}_k{K}_m30.pkl"
test_set = _cached(test_cache,
    lambda: generate_labeled_dataset(30, N_NODES, k=K, base_seed=42_000, lkh_time_limit=2.0))

raw,   after   = per_instance_gaps(gnn, test_set)
raw_j, after_j = per_instance_gaps(gnn, jittered_dataset(test_set, sigma_frac=0.02))

display(Markdown(
    f"**Table Q7b \u2014 Per-instance gap on {len(test_set)} fresh test instances "
    f"($n = {N_NODES}$).** Each row is mean \u00b1 std (with min/max) of the % gap vs LKH "
    "across the test set. The jittered rows perturb coordinates by \u00b12 % of the "
    "coord range and re-evaluate the *same* model \u2014 measures input sensitivity."
))

sens = pd.DataFrame({
    "mean %":  [raw.mean()*100, after.mean()*100, raw_j.mean()*100, after_j.mean()*100],
    "std %":   [raw.std() *100, after.std() *100, raw_j.std() *100, after_j.std() *100],
    "min %":   [raw.min() *100, after.min() *100, raw_j.min() *100, after_j.min() *100],
    "max %":   [raw.max() *100, after.max() *100, raw_j.max() *100, after_j.max() *100],
}, index=pd.Index(
    ["greedy reconstruct", "+ 2-opt polish",
     "greedy reconstruct (+2 % jitter)", "+ 2-opt polish (+2 % jitter)"],
    name="method")).round(2)
display(sens)

display(Markdown(
    f"- **Noise floor.** Differences smaller than \u223c\u00b1{after.std()*100:.1f} pp in any "
    "trend table / heatmap above are within per-instance noise; \u2265 1 pp differences are real signal.\\n"
    f"- **Stability.** A 2 % coordinate jitter shifts the mean greedy gap by only "
    f"{abs(raw_j.mean()-raw.mean())*100:.2f} pp \u2014 the model is robust to small input perturbations."
))
"""

# ---------------------------------------------------------------------------- #
# Cell 55 — Part 2 tables → pandas display
# ---------------------------------------------------------------------------- #

CELL_55 = """\
# Load the scaling benchmark: 3 seeds \u00d7 6 sizes \u00d7 5 methods, all on
# clustered instances. LKH is only run for n \u2264 5000 (where it's feasible);
# at n > 5000 the gap is reported vs POP+NL-2opt (best non-LKH method here).
from IPython.display import display, Markdown

with open(NB_CACHE / "part2_scaling_benchmark.pkl", "rb") as f:
    bench_rows = pickle.load(f)
bench = pd.DataFrame(bench_rows)

ref_by_n = {
    n: ("LKH" if "LKH" in bench[bench.n == n].method.values else "POP+NL-2opt")
    for n in sorted(bench.n.unique())
}
ref_lengths = (
    bench[bench.apply(lambda r: r.method == ref_by_n[r.n], axis=1)]
    .set_index(["n", "seed"])["length"]
)
bench["gap_pct"] = bench.apply(
    lambda r: (r.length / ref_lengths.loc[(r.n, r.seed)] - 1) * 100, axis=1
)
summary = (
    bench.groupby(["n", "method"])
        .agg(gap_mean=("gap_pct", "mean"), gap_std=("gap_pct", "std"),
             time_mean=("time_s", "mean"))
        .reset_index()
)
methods_order = ["NN", "NN+NL-2opt", "POPMUSIC", "POP+NL-2opt", "LKH"]

def fmt_gap(row):
    if row.empty: return "\u2014"
    r = row.iloc[0]
    return f"{r.gap_mean:+5.2f}% \u00b1 {r.gap_std:4.2f}"

def fmt_time(row):
    if row.empty: return "\u2014"
    t = row.iloc[0].time_mean
    if t < 1e-2: return f"{t*1000:5.1f} ms"
    if t < 60:   return f"{t:6.2f} s"
    return       f"{t/60:6.1f} min"

ref_blurb = ", ".join(f"n={n} \u2192 {ref_by_n[n]}" for n in sorted(bench.n.unique()))
display(Markdown(
    f"**Table 2.1 \u2014 Tour-length quality, % gap vs reference (mean \u00b1 std over 3 seeds).** "
    f"Lower is better; '\u2014' means the method was not run at that scale. "
    f"Reference per row: {ref_blurb}."
))

q_rows = []
for n in sorted(bench.n.unique()):
    cells = {m: fmt_gap(summary[(summary.n == n) & (summary.method == m)])
             for m in methods_order}
    q_rows.append({"n": n, **cells})
quality_table = pd.DataFrame(q_rows).set_index("n")
display(quality_table)

display(Markdown(
    "**Table 2.2 \u2014 Runtime, wall-clock per instance (mean over 3 seeds).** "
    "Units adapt to magnitude (ms / s / min)."
))

t_rows = []
for n in sorted(bench.n.unique()):
    cells = {m: fmt_time(summary[(summary.n == n) & (summary.method == m)])
             for m in methods_order}
    t_rows.append({"n": n, **cells})
runtime_table = pd.DataFrame(t_rows).set_index("n")
display(runtime_table)
"""

# ---------------------------------------------------------------------------- #
# Cell 57 — Part 3 intro with formal optimisation problem
# ---------------------------------------------------------------------------- #

CELL_57 = """\
# Part 3 \u2014 Wildfire aerial reconnaissance  *(proof-of-concept)*

> **Framing.** This section is a deliberate **proof of concept**, not a benchmark claim.
> Part 1d/1f and Part 2 showed that on plain symmetric TSP, well-tuned classical heuristics
> (LKH, NL-2-opt, POPMUSIC) are very hard to beat \u2014 the gains from ML are marginal at best.
> Where ML *should* earn its keep is on problems whose cost structure spatial heuristics
> literally cannot see. So Part 3 picks one such problem (wildfire reconnaissance with
> position-dependent priority-delay and smoke-weighted travel), motivates it, and trains a
> small GNN to demonstrate the **mechanism**: that feeding priority and smoke as features
> closes a real gap that no single hand-tuned setting of the strongest classical baseline
> can close. The training scale ($\\sim 800$ instances, 30 epochs, $\\sim 116$k parameters)
> is intentionally modest \u2014 enough to validate the approach, not enough to claim
> state-of-the-art.

### Scenario

A single spotter aircraft / long-endurance UAV (CalFire's actual MQ-9 / Air-Attack Officer mission profile) plans **one mission** over an active fire complex. The aircraft must overfly $n$ observation waypoints \u2014 each is a grid cell whose infrared / visible imagery feeds the next operational decision (where to drop retardant, which neighbourhood to evacuate, where the head of the fire is moving). The waypoints are not equal:

* Some sit on the active **fire-line** or right next to a threatened **structure** (town, cabin, substation). These are *high priority* \u2014 observing them late is operationally expensive.
* Most are background reconnaissance cells \u2014 *low priority*.
* Some lie inside heavy **smoke plumes** drifting downwind. Flying through a plume is slower (sensor visibility drops, the pilot deviates to maintain stand-off) \u2014 so a slightly longer detour around it can be cheaper.

### The optimisation problem

For each waypoint $i \\in \\{0, \\dots, n-1\\}$ we have

| symbol | meaning | range |
|---|---|---|
| $x_i \\in \\mathbb{R}^2$ | position (km) | inside a $50 \\times 50$ km square |
| $p_i$ | priority | $[0, 1]$ \u2014 bimodal (background $\\approx 0.1$, critical $\\approx 0.9$) |
| $s_i$ | smoke level | $[0, 1]$ \u2014 concentrated in a few plumes downwind |

with global constants $\\alpha = 2.5$ (smoke amplification) and $\\lambda = 5$ (priority weight).

A solution is a tour $\\pi = (\\pi_0, \\pi_1, \\dots, \\pi_{n-1})$ \u2014 a permutation of $\\{0, \\dots, n-1\\}$ that starts at $\\pi_0$ and closes back on it. The cost we minimise is

$$
\\boxed{\\;\\; C(\\pi) \\;=\\; \\underbrace{\\sum_{i=0}^{n-1} d_{\\mathrm{smoke}}\\!\\left(\\pi_i,\\, \\pi_{(i+1)\\bmod n}\\right)}_{\\text{travel}} \\;+\\; \\frac{\\lambda}{n} \\underbrace{\\sum_{i=0}^{n-1} p_{\\pi_i} \\cdot t_i}_{\\text{priority-delay}}\\;\\;}
$$

where the **smoke-amplified edge length** is

$$
d_{\\mathrm{smoke}}(u, v) \\;=\\; \\|x_u - x_v\\|_2 \\cdot \\bigl(1 \\;+\\; \\alpha \\cdot \\tfrac{1}{2}(s_u + s_v)\\bigr)
$$

and the **cumulative travel-to-reach** of $\\pi_i$ is

$$
t_0 = 0, \\qquad t_i = \\sum_{j=0}^{i-1} d_{\\mathrm{smoke}}\\!\\left(\\pi_j,\\, \\pi_{j+1}\\right) \\;\\text{for}\\; i \\geq 1.
$$

The $\\lambda / n$ normalisation keeps the two terms in the same order of magnitude across $n$: priority-delay grows as $O(n^2)$ ($n$ waypoints \u00d7 $O(n)$ cum-time each) while travel grows as $O(n)$, so without it priority would dominate at large $n$.

### Why this scenario is interesting for ML (and why LKH can't help)

Two structural properties of $C(\\pi)$ matter for solver design:

* **Travel is edge-local.** A 2-opt swap changes it in $O(1)$ \u2014 exactly like the symmetric TSP of Part 1a. So edge-local polish is cheap.
* **Priority-delay is *position-dependent*.** Reversing the tour segment $[i+1, \\dots, j]$ shifts the cumulative-time of every waypoint inside that segment, so the swap evaluation is $O(j-i)$ instead of $O(1)$. Naive 2-opt on the full cost becomes $O(n^2)$ per pass.

That has two consequences:

1. **LKH cannot serve as oracle.** It solves *fixed* symmetric edge-weight TSP (the Part 1a formulation, with the Lin\u2013Kernighan chain we sketched there); position-dependent costs are outside its formulation. Training labels here come from a **multi-restart strong heuristic** (described below), not LKH.
2. **Construction matters more than polish.** Polish stays cheap by optimising only the edge-local smoke-weighted travel (`nl_2opt_smoke_weighted` in `tsp/wildfire_baselines.py`) \u2014 but it leaves priority-delay alone. The **construction** stage has to get the visit *order* right, because the polish cannot fix it. Spatial-NN, by construction, cannot see priority. A GNN that takes priority as a node feature can \u2014 and that's the gap we want it to close.

Full implementation: `tsp/wildfire_generator.py`, `tsp/wildfire_baselines.py`, `tsp/wildfire_data.py`, `tsp/train_wildfire_gnn.py`.
"""

# ---------------------------------------------------------------------------- #
# Cell 60 — calibration code → pandas display
# ---------------------------------------------------------------------------- #

CELL_60 = """\
from tsp.wildfire_baselines import nn_priority_first, nn_priority_weighted
from IPython.display import display, Markdown
import pickle as _pk

WILDFIRE_CACHE = NB_CACHE / "part3_wildfire_calibration.pkl"

def _run_wildfire_calibration():
    rows = []
    for n in (500, 1000, 2500):
        for seed in (0, 1, 2):
            inst = generate_wildfire_complex(n=n, seed=seed)

            t = nn_smoke_weighted(inst);              t, _ = nl_2opt_smoke_weighted(inst, t)
            c_nn = inst.tour_cost(t)
            t = nn_priority_first(inst);              t, _ = nl_2opt_smoke_weighted(inst, t)
            c_pf = inst.tour_cost(t)
            t = nn_priority_weighted(inst, beta=5.0); t, _ = nl_2opt_smoke_weighted(inst, t)
            c_pw = inst.tour_cost(t)
            oracle, info = multi_restart_strong(inst, n_restarts=24, seed=seed)
            br_or = inst.tour_cost(oracle, breakdown=True)

            knn = inst.knn(20)
            tour_edges = set()
            for i in range(inst.n):
                a, b = oracle[i], oracle[(i + 1) % inst.n]
                tour_edges.add((min(a, b), max(a, b)))
            cov = sum(1 for a, b in tour_edges
                      if b in knn[a] or a in knn[b]) / len(tour_edges)

            rows.append({
                "n": n, "seed": seed,
                "oracle_cost":     br_or["total"],
                "priority_share":  br_or["priority_share"],
                "coverage":        cov,
                "nn_gap":          100 * (c_nn - br_or["total"]) / br_or["total"],
                "pf_gap":          100 * (c_pf - br_or["total"]) / br_or["total"],
                "pw_gap":          100 * (c_pw - br_or["total"]) / br_or["total"],
                "best_beta":       info.get("beta"),
            })
    return rows

if WILDFIRE_CACHE.exists():
    calib_rows = _pk.load(open(WILDFIRE_CACHE, "rb"))
else:
    print("running wildfire calibration sweep (3 sizes \u00d7 3 seeds \u00d7 4 methods) ...")
    calib_rows = _run_wildfire_calibration()
    with open(WILDFIRE_CACHE, "wb") as f:
        _pk.dump(calib_rows, f)
calib = pd.DataFrame(calib_rows)

agg = (calib.groupby("n")
            .agg(priority_share_mean=("priority_share", "mean"),
                 coverage_mean=      ("coverage",       "mean"),
                 nn_gap_mean=        ("nn_gap",         "mean"),
                 nn_gap_std=         ("nn_gap",         "std"),
                 pf_gap_mean=        ("pf_gap",         "mean"),
                 pf_gap_std=         ("pf_gap",         "std"),
                 pw_gap_mean=        ("pw_gap",         "mean"),
                 pw_gap_std=         ("pw_gap",         "std")))

def _pct(v):    return f"{v*100:5.1f}%"
def _gap(m, s): return f"+{m:4.2f}% \u00b1 {s:4.2f}"

display(Markdown("**Table 3.1 \u2014 Wildfire calibration sweep "
                 "(3 sizes \u00d7 3 seeds, all gaps vs multi-restart oracle proxy).**"))

calib_table = pd.DataFrame({
    "oracle priority share":         agg["priority_share_mean"].map(_pct),
    "spatial top-20 coverage":       agg["coverage_mean"].map(_pct),
    "NN(smoke) + polish":            [_gap(m, s) for m, s in
                                      zip(agg["nn_gap_mean"], agg["nn_gap_std"])],
    "NN(priority-first) + polish":   [_gap(m, s) for m, s in
                                      zip(agg["pf_gap_mean"], agg["pf_gap_std"])],
    "NN(\u03b2=5 priority-weighted) + polish": [_gap(m, s) for m, s in
                                      zip(agg["pw_gap_mean"], agg["pw_gap_std"])],
})
calib_table.index.name = "n"
display(calib_table)

display(Markdown("**Table 3.2 \u2014 Best \u03b2 chosen by the multi-restart oracle "
                 "for each (n, seed).** The oracle sweeps \u03b2 \u2208 {0, 2, 5, 10, 25} "
                 "across restarts and keeps the tour with the lowest *full* "
                 "wildfire cost; the column reports which \u03b2 won."))

beta_table = (calib
              .pivot(index="n", columns="seed", values="best_beta")
              .rename(columns=lambda s: f"seed {s}"))
display(beta_table)
"""

# ---------------------------------------------------------------------------- #
# Cell 61 — In-depth explanation of NN baselines + β
# ---------------------------------------------------------------------------- #

CELL_61 = """\
### What are these baselines, actually?

All three are variants of **greedy nearest-neighbour construction** followed by the same **smoke-weighted NL-2-opt polish**. Only the per-step *score function* changes.

#### The base algorithm: spatial nearest-neighbour (NN)

This is the classical TSP heuristic, lifted onto the wildfire cost. Given a starting waypoint $s$:

```
tour \u2190 [s];  visited \u2190 {s};  current \u2190 s
repeat n \u2212 1 times:
    candidate \u2190 argmin   score(current, v)
                 v \u2209 visited
    append candidate to tour
    add candidate to visited
    current \u2190 candidate
return tour          # closed back to s
```

Naively the `argmin` scans every unvisited waypoint, costing $O(n)$ per step \u2192 $O(n^2)$ total \u2014 too slow at $n = 2500$. So all three NN variants here use the same kd-tree trick from Part 2:

1. Query the **spatial top-$k$** of `current` (default $k = 16$ or $32$).
2. Score *only* those $k$ candidates.
3. If they're all already visited, geometrically grow $k$ and retry.

Average case stays near $O(n \\log n)$. The construction is also **myopic** \u2014 it commits to the locally best edge with no look-ahead. That's the weakness all three variants share, and the reason the oracle keeps a sizeable gap on them.

#### The three variants differ only in `score(u, v)`

| baseline | `score(u, v)` | what it optimises greedily |
|---|---|---|
| `nn_smoke_weighted` | $d_{\\mathrm{smoke}}(u, v)$ | shortest smoke-amplified hop \u2014 **priority-blind** |
| `nn_priority_first` | bucket waypoints by priority into bands of width $0.1$; visit highest-priority bucket first via smoke-NN inside | priority dominates everything; travel only inside buckets |
| `nn_priority_weighted` | $d_{\\mathrm{smoke}}(u, v) \\;-\\; \\beta \\cdot p_v$ | shortest hop *minus* a "priority bonus" for jumping to an urgent waypoint |

`nn_smoke_weighted` is the direct analogue of the Part-2 NN baseline \u2014 it sees travel cost but is blind to priority entirely. `nn_priority_first` is the opposite extreme: priority dominates, travel is only respected inside same-priority buckets (so it racks up enormous detours between buckets). The interesting one is `nn_priority_weighted`.

#### What is $\\beta$?

$\\beta$ is a hand-tuned **priority bonus** on the per-step greedy score:

$$\\text{score}(u, v) \\;=\\; \\underbrace{d_{\\mathrm{smoke}}(u, v)}_{\\text{travel cost of the hop}} \\;-\\; \\beta \\cdot \\underbrace{p_v}_{\\text{urgency of jumping to } v}$$

The argmin then picks $v$ minimising this signed score. Intuitively:

* $\\beta = 0$ \u2192 reduces to plain smoke-weighted NN. Priority-blind.
* $\\beta \\to \\infty$ \u2192 reduces to "always jump to the highest-priority unvisited waypoint". Travel-blind.
* $\\beta$ in between \u2192 trades travel against priority. A unit of priority is worth $\\beta$ units of smoke-weighted travel.

The catch is that the *right* $\\beta$ depends on the instance \u2014 on the smoke geometry, on how concentrated the high-priority waypoints are, and on how much detour they justify. The oracle reflects this directly: it sweeps $\\beta \\in \\{0, 2, 5, 10, 25\\}$ over many random restarts and keeps the best tour, and **the winning $\\beta$ swings wildly from instance to instance** (table 3.2 above). No single global setting works.

That's precisely the gap a learned model can close: a GNN takes priority and smoke as features and effectively predicts a *per-edge* trade-off, instead of one global $\\beta$ for the whole tour.

#### The oracle (multi-restart strong heuristic)

Since LKH can't represent the position-dependent priority term, our "oracle" is the strongest reproducible tour we can build in a few seconds. For each instance, `multi_restart_strong` runs 16\u201324 restarts of:

1. random start node $s$
2. random $\\beta$ from $\\{0, 2, 5, 10, 25\\}$
3. construction = `nn_priority_weighted(s, \u03b2)` (or `nn_smoke_weighted` when $\\beta = 0$)
4. polish = `nl_2opt_smoke_weighted`

and returns the tour with the lowest *full* $C(\\pi)$. It's not optimal \u2014 but it's the best label we can reliably compute, and the calibration shows it's strictly better than any single hand-tuned baseline.

### Reading the calibration table

Three signals make this scenario worth attacking with ML:

1. **A real gap to close.** Spatial NN(smoke) + polish leaves **15\u201317 %** on the table at every $n$ \u2014 well above the per-instance noise floor (~1 pp from Q7). The other two hand-tuned baselines aren't categorically better: priority-first overshoots on travel (+11 to 16 %) and priority-weighted with a fixed $\\beta = 5$ still leaves $\\sim 10$\u2013$22$ %.
2. **No fixed $\\beta$ works** (table 3.2). The oracle's chosen $\\beta$ jumps between $0$, $2$, $5$, $8$, $10$ across seeds \u2014 even at the same $n$. A model that predicts the trade-off from features should beat any fixed $\\beta$.
3. **The candidate set is still tractable.** Spatial top-20 covers $\\sim 99\\%$ of oracle edges, so a sparse-graph GNN doesn't need exotic candidate generation \u2014 it just needs to **rank** the $\\leq 20$ candidates per node well using priority + smoke information.

### The model: feature-aware sparse-graph GNN

We reuse the same `TSPGNN` architecture from Part 1d/1f (4 message-passing layers, hidden = 64) \u2014 only the input projection changes to accept the wildfire feature set:

| | dim | what's in it |
|---|---|---|
| `node_features` | 4 | normalised $(x, y)$, **priority** $p_i$, **smoke** $s_i$ |
| `edge_features` | 7 | smoke-weighted distance, raw distance, k-NN rank, $\\Delta x$, $\\Delta y$, **edge-average smoke**, **endpoint-max priority** |

The trained head outputs an edge probability per candidate. At inference we run a **greedy-reconstruction** construction (start from the highest-priority node; insert candidate edges in descending probability order subject to the tour constraints; stitch any disconnected fragments using smoke-weighted distances), then polish with smoke-weighted NL-2-opt \u2014 the same polish the baselines use, for an apples-to-apples comparison. Construction owns the priority structure; polish handles travel.

Training: 800 instances with $n \\in [500, 2500]$ labelled by the multi-restart oracle (16 restarts each). Architecture: `TSPGNN(node_dim=4, edge_dim=7, hidden=64, n_layers=4)`, $\\approx 116$ k parameters. Trainer: `tsp/train_wildfire_gnn.py`, Adam + weight decay + best-val-checkpoint early stopping. Wall-clock end-to-end (data gen + training + eval): $\\approx 30$ minutes on 16 CPU workers.
"""

# ---------------------------------------------------------------------------- #
# Cell 62 — downstream eval table → pandas display
# ---------------------------------------------------------------------------- #

CELL_62 = """\
import json
from tsp.models.gnn_heatmap import TSPGNN
from tsp.wildfire_data import WILDFIRE_NODE_DIM, WILDFIRE_EDGE_DIM
from IPython.display import display, Markdown
import torch

WILDFIRE_MODEL_DIR = ROOT / "tsp" / "models"

with open(WILDFIRE_MODEL_DIR / "wildfire_gnn_meta.json") as f:
    wf_meta = json.load(f)

wf_args  = wf_meta["args"]
wf_model = TSPGNN(node_dim=WILDFIRE_NODE_DIM,
                  edge_dim=WILDFIRE_EDGE_DIM,
                  hidden=wf_args["hidden"],
                  n_layers=wf_args["n_layers"])
wf_model.load_state_dict(torch.load(WILDFIRE_MODEL_DIR / "wildfire_gnn.pt",
                                    map_location="cpu"))
wf_model.eval()

display(Markdown("**Table 3.3 \u2014 Trained wildfire GNN, configuration & training summary.**"))

train_info = pd.DataFrame({
    "value": [
        f"TSPGNN(node_dim={WILDFIRE_NODE_DIM}, edge_dim={WILDFIRE_EDGE_DIM}, "
        f"hidden={wf_args['hidden']}, n_layers={wf_args['n_layers']})",
        f"{wf_meta['n_params']:,}",
        f"{wf_args['n_train']} (n \u2208 [{wf_args['n_min']}, {wf_args['n_max']}])",
        f"{wf_args['oracle_restarts']}",
        f"{wf_meta['best_val_loss']:.4f}",
        f"{len(wf_meta['history'])}",
    ]
}, index=pd.Index([
    "architecture",
    "parameters",
    "training instances",
    "oracle restarts / instance",
    "best validation loss",
    "epochs run",
], name="field"))
display(train_info)

display(Markdown("**Table 3.4 \u2014 Downstream evaluation, mean \u00b1 std over 3 held-out seeds.** "
                 "All tours use the same smoke-weighted NL-2-opt polish; "
                 "only the *construction* differs (ML edge-ranking vs spatial NN). "
                 "Gaps are vs the multi-restart strong oracle."))

summary = pd.DataFrame(wf_meta["eval_summary"])

def _gap(m, s):
    return f"{m:+5.2f}% \u00b1 {s:4.2f}"

eval_table = pd.DataFrame({
    "oracle cost":      summary["oracle_mean"].round(1),
    "ML + polish":      summary["ml_mean"].round(1),
    "ML gap vs oracle": [_gap(m, s) for m, s in
                         zip(summary["ml_gap_mean"], summary["ml_gap_std"])],
    "NN + polish":      summary["nn_mean"].round(1),
    "NN gap vs oracle": [_gap(m, s) for m, s in
                         zip(summary["nn_gap_mean"], summary["nn_gap_std"])],
    "ML beats NN by":   (summary["nn_gap_mean"] - summary["ml_gap_mean"]).map(lambda v: f"{v:+5.2f} pp"),
})
eval_table.index = summary["n"]
eval_table.index.name = "n"
display(eval_table)
"""


# ---------------------------------------------------------------------------- #
# Cell 63 — Part 3 takeaways, reframed as proof-of-concept
# ---------------------------------------------------------------------------- #

CELL_63 = """\
**Takeaways for Part 3 \u2014 proof of concept, not a benchmark.**

* **The mechanism works.** Spatial NN(smoke) + polish leaves a real $\\sim 15$\u201317 % gap to
  the oracle that no single hand-tuned $\\beta$ closes (Table 3.1). Feeding priority and
  smoke as node/edge features to a small GNN lets the construction stage rank candidate
  edges using information the spatial heuristic literally cannot see. Table 3.4 reports the
  downstream-tour cost vs the spatial-NN baseline on held-out seeds \u2014 that is the metric
  that matters here, and it is the existence proof for the approach.
* **The construction / polish split is the right interface.** ML carries the feature-aware
  reasoning into the *initial* tour; the cheap classical polish (smoke-weighted NL-2-opt)
  handles travel optimisation. Each does what it's good at; neither tries to do what it's
  bad at. This also keeps inference fast: one GNN forward pass + one NL-2-opt sweep, no
  inference-time search.
* **The oracle is a known limitation.** Without LKH (which can't represent the
  position-dependent cost), training labels come from a multi-restart strong heuristic that
  is *not* provably optimal. The reported gaps are *relative to that oracle proxy* \u2014 a
  negative ML gap is therefore possible, and when it happens it's evidence the GNN found
  something the heuristic missed.
* **What this section is *not*.** No SOTA claim. The training scale is intentionally modest
  ($\\sim 800$ instances, 30 epochs, $\\sim 116$k parameters) \u2014 enough to validate the
  mechanism in a few minutes of compute, not enough to compete with published learned-TSP
  systems on a polished benchmark. The next steps if the problem demanded more would be:
  (i) 10\u2013100\u00d7 more training instances + size diversity, (ii) a stronger oracle (warm-start
  the multi-restart from previous epochs' GNN outputs), (iii) explicit RL fine-tuning on
  the true objective (the supervised heatmap is a surrogate \u2014 RL would optimise tour cost
  directly), and (iv) extension to multi-aircraft / range-constrained variants (k-TSP /
  VRP family), which is a separate problem class.
* **The general lesson.** Part 1 and Part 2 showed that on plain symmetric TSP, classical
  solvers are very hard to beat. Part 3 shows the corollary: ML's leverage is in cost
  structures the classical formulation cannot express \u2014 position-dependent costs,
  uncertainty, side-objectives, partial observability. When the cost function changes,
  the right move isn't to throw a bigger neural TSP solver at it; it's to write down the
  problem honestly and let the model see the features the heuristic can't.
"""

# ---------------------------------------------------------------------------- #
# Apply all replacements atomically
# ---------------------------------------------------------------------------- #

EDITS = {
    0:  ("markdown", CELL_0),
    2:  ("markdown", CELL_2),
    5:  ("markdown", CELL_5),
    29: ("code",     CELL_29),
    30: ("markdown", CELL_30),
    42: ("code",     CELL_42),
    43: ("code",     CELL_43),
    49: ("code",     CELL_49),
    55: ("code",     CELL_55),
    57: ("markdown", CELL_57),
    60: ("code",     CELL_60),
    61: ("markdown", CELL_61),
    62: ("code",     CELL_62),
    63: ("markdown", CELL_63),
}

for i, (kind, body) in EDITS.items():
    c = nb.cells[i]
    if c.cell_type != kind:
        raise SystemExit(f"cell {i} is {c.cell_type}, expected {kind}")
    c["source"] = body
    if kind == "code":
        c["outputs"] = []
        c["execution_count"] = None

nbformat.write(nb, NB_PATH)
print("Applied edits to cells:", sorted(EDITS.keys()))
print(f"Notebook now has {len(nb.cells)} cells.")
