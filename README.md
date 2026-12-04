# Wafer Map Yield & Defect Pattern Analysis

Yield analysis and automatic defect-pattern classification on **real industrial wafer bin maps** from the public **WM-811K** dataset, using Python.

**Tools:** Python · pandas · NumPy · SciPy · scikit-learn · Matplotlib (run on Kaggle Notebooks)

---

## Problem
After fabrication, every die on a wafer is electrically tested (wafer sort). Plotting pass/fail results on the wafer gives a **wafer map**. Failing dies often form spatial patterns (center, edge ring, scratch...) that point to a specific process problem. A yield engineer needs to know:
1. How much yield is being lost?
2. Which defect patterns cost the most yield?
3. Can the patterns be identified automatically?

## Dataset
- **WM-811K** (public): 811,457 wafer maps, of which 172,950 are labeled with one of 9 classes:
  `Center, Donut, Edge-Loc, Edge-Ring, Loc, Near-full, Random, Scratch, none`
- Each map is a 2D array: `0` = outside wafer, `1` = pass die, `2` = fail die
- The dataset (`LSWMD.pkl`, ~2 GB) is **not included** in this repo. Download it from Kaggle by searching "WM-811K wafer map".

## Part 1: Yield analysis
- Calculated die yield for every wafer: `yield = pass dies / (pass + fail dies)`
- Compared yield across defect patterns. Near-full wafers had the lowest yield (~12%). Scratch wafers (~90%) were almost the same as defect-free wafers, because a scratch kills only a thin line of dies.
- Built a **frequency-weighted Pareto** of yield loss (yield lost per wafer × how often the pattern occurs):

| Defect pattern | Share of total yield loss |
|---|---|
| Center | 25.1% |
| Edge-Ring | 21.2% |
| Edge-Loc | 19.2% |
| **Top 3 combined** | **~65%** |
| Top 4 (with Random) | ~80% |

**Finding:** Near-full wafers look the worst, but they are rare. **Center and edge patterns cause about 65% of total yield loss**, so radial/edge uniformity issues (deposition, etch, CMP, edge handling) would be the first priority for yield improvement.

![Yield by defect pattern](images/yield_by_pattern.png)
![Pareto of yield loss](images/pareto.png)

## Part 2: Automatic defect classification
Designed **7 physics-based spatial features** from each wafer map:

| Feature | What it measures |
|---|---|
| `fail_ratio` | Fraction of dies that failed |
| `lcc_size` | Size of the largest connected cluster of fail dies |
| `lcc_frac` | Share of all fails inside that cluster (low = scattered → Random) |
| `lcc_r` | Distance of the cluster from wafer center (0 = center, 1 = edge) |
| `coverage` | How many of 12 angular slices the cluster spans (high = ring) |
| `elong` | How long and thin the cluster is (high = Scratch) |
| `inner_frac` | Whether the cluster covers the exact center (empty center → Donut) |

Then classified the 9 patterns and evaluated on a held-out test set:

| Method | Test accuracy |
|---|---|
| Hand-written rules (v1) | 42.8% |
| Rules refined using the data (v2) | 64.3% |
| Decision Tree | 74.3% |
| **Random Forest** | **84.0%** (macro F1 = 0.85) |

Because every feature has a physical meaning, each prediction can be explained, unlike a black-box deep learning model.

![Confusion matrix](images/confusion_matrix.png)

## Repository structure
```
wafer_map_analysis.ipynb   # full notebook with code and outputs
images/                    # saved plots
README.md
```

## How to run
1. Create a free Kaggle account and open the WM-811K dataset.
2. Click **New Notebook** (the dataset is attached automatically).
3. Upload `wafer_map_analysis.ipynb` and run all cells.

## Possible next steps
- CNN-based classifier on the raw wafer map images
- Handling class imbalance (the `none` class dominates the dataset)
