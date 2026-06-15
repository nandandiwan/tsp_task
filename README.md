# TSP Solver

The end-to-end results live in **[`final/tsp.ipynb`](final/tsp.ipynb)**.
Everything else in this repo is library code, training scripts, or data
artefacts the notebook reads.

## Quickstart — running `final/tsp.ipynb`

```bash
# 1. Python deps (any Python 3.10+; CPU-only torch is fine)
pip install -r requirements.txt

# 2. Build the LKH-3 binary (used as the symmetric-TSP oracle in Parts 1 & 2)
cd LKH-3 && make && cd ..

# 3. Launch Jupyter and open the notebook
jupyter notebook final/tsp.ipynb
```

The notebook executes top-to-bottom on a fresh clone — every
trained model, every CSV, and every small cache the notebook needs is committed
to the repo (`tsp/models/*.pt`, `experiment_*.csv`, `final/nb_cache/*.pkl`).

Expected total runtime on a modern laptop: **~5 minutes** (the heavy lifting
happens once during training, offline; the notebook only loads and plots
results).

## Layout

```
tsp/                  library code (instance generators, baselines, GNN, LKH wrapper, ...)
LKH-3/                Helsgaun's LKH-3 solver (C source — needs `make` once)
experiment_*.csv      offline experiment results, used by Part 1e analyses
final/tsp.ipynb       the production notebook (RUN THIS)
final/nb_cache/       small per-cell pickle caches (committed)
final/figures/        rendered figures (committed)
```

<!-- TODO(you): brief descriptions of each section (1a–3) here. -->
## Brief summary of notebook:
### Part 1: Introduction to TSP problem with ML
The first part is a basic implementation of the three tasks outlined by Ishaan. The first section introduces the LKH solver (the oracle) and how the TSP is built. We note the the TSP instances solved here are small (ranging from 20-200 nodes). Next we take a slight detour to consider realistic TSP instances (using London traffic as an example). We introduce a simple GNN model as our model of choice and conduct a thorough analysis. 
### Part 2: Large scale TSP problems
This section is more of an exploration into how large TSP problems (node counts where LKH becomes intractable) are solved. We compare our previous baseline solutions with a POPMUSIC framework. Any large gap from Part 1 and Part 2 may show the utility of a neural network in solving large scale TSP problems. 

### Part 3: Large scale non Euclidian TSP problem: Wildfire recon
The previous part concludes that nearest neighbor + 2-opt heuristics are the winners for large systems, our previous ML model really can't win against these. From prior analysis we find that ML may have an advantage in non Euclidian TSP and use a wildfire reconnaissance as an example. Note that LKH cannot be used in this case. We compare to the existing 2-opt + NN methods. 


## Re-running the offline training (optional)

The repo **does not** ship the multi-GB raw training pools (see
`.gitignore`). If you want to retrain from scratch:

```bash
# Part 1 — GNN sweep over (k, data, capacity, depth, ...)
python -m tsp.experiments

# Part 3 — wildfire GNN (~40 min on a 32-core box, including data gen)
python -m tsp.train_wildfire_gnn --cache-pool --num-threads 32
```

Both scripts write their results back into the places the notebook reads from
(`experiment_*.csv`, `tsp/models/`, `final/nb_cache/`), so re-running `Run All`
on the notebook afterwards picks them up automatically.
