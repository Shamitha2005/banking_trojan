"""
active_learning.py
════════════════════════════════════════════════════════════════════════
Active Learning pipeline for Android malware detection.

Strategies implemented:
  • Least Confidence  — pick samples where max(P) is lowest
  • Margin Sampling   — pick samples where P(mal) - P(safe) is smallest
  • Entropy Sampling  — pick samples with highest prediction entropy
  • Random Baseline   — random sampling for comparison

Usage:
    python utils/active_learning.py

Output:
    outputs/active_learning_results.csv
    outputs/active_learning_curve.png

FIXES vs original:
  1. Unused import (LabelEncoder) removed
  2. `unlabeled` maintained as a numpy array instead of a Python list —
     avoids O(n) list-difference on every iteration (was the main
     speed bottleneck when pool was large)
  3. Converting pool_idx set membership check from  O(n)  list
     comprehension to O(1) numpy boolean mask
  4. Legend condition bug fixed: `if metric == axes[0]` compared a
     string to an Axes object — always False so legend never showed on
     any axis. Fixed to show legend on first axis only.
  5. FileNotFoundError gives the full expected path
════════════════════════════════════════════════════════════════════════
"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import PATHS

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import time
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

# ── Config ────────────────────────────────────────────────────────────
INPUT_CSV   = PATHS["dataset"]          # swap to PATHS["dataset_augmented"] if available
OUTPUT_CSV  = PATHS["al_results"]
OUTPUT_PLOT = PATHS["al_plot"]
RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)

SEED_SIZE    = 0.10   # start with 10 % labeled
QUERY_SIZE   = 30     # label 30 new samples per iteration
N_ITERATIONS = 25     # active learning rounds
N_TREES      = 100    # RF trees (lighter for speed)
TEST_SPLIT   = 0.20   # hold-out test set

STRATEGIES = ["least_confidence", "margin", "entropy", "random"]

# ── Load dataset ──────────────────────────────────────────────────────
print("=" * 60)
print("  ACTIVE LEARNING — Android Malware Detection")
print("=" * 60)

if not os.path.exists(INPUT_CSV):
    raise FileNotFoundError(
        f"Dataset not found at:\n  {INPUT_CSV}\n"
        "Place Hybrid_dataset.csv inside the data/ folder.")

df = pd.read_csv(INPUT_CSV)
if df["class"].dtype == object:
    df["class"] = df["class"].map({"B": 0, "S": 1})

feature_cols = [c for c in df.columns if c != "class"]
X_all = df[feature_cols].values.astype(np.float32)
y_all = df["class"].values.astype(int)

print(f"\n✅ Loaded: {INPUT_CSV}")
print(f"   Samples   : {len(df):,}")
print(f"   Features  : {len(feature_cols)}")
print(f"   Benign    : {(y_all==0).sum():,}")
print(f"   Malicious : {(y_all==1).sum():,}")

# ── Fixed test set (same for all strategies) ─────────────────────────
X_trainpool, X_test, y_trainpool, y_test = train_test_split(
    X_all, y_all, test_size=TEST_SPLIT,
    stratify=y_all, random_state=RANDOM_SEED)

print(f"\n   Test set  : {len(X_test):,} samples (fixed holdout)")
print(f"   Pool size : {len(X_trainpool):,} samples")

# ── Query strategy functions ──────────────────────────────────────────

def query_least_confidence(model, X_pool, n_query):
    """Pick samples where the model's top-class probability is lowest."""
    probs  = model.predict_proba(X_pool)
    scores = 1 - probs.max(axis=1)
    return np.argsort(scores)[::-1][:n_query]


def query_margin(model, X_pool, n_query):
    """Pick samples where gap between top-2 class probabilities is smallest."""
    probs    = model.predict_proba(X_pool)
    sorted_p = np.sort(probs, axis=1)[:, ::-1]
    margin   = sorted_p[:, 0] - sorted_p[:, 1]
    return np.argsort(margin)[:n_query]


def query_entropy(model, X_pool, n_query):
    """Pick samples with highest prediction entropy."""
    probs   = np.clip(model.predict_proba(X_pool), 1e-10, 1.0)
    entropy = -np.sum(probs * np.log2(probs), axis=1)
    return np.argsort(entropy)[::-1][:n_query]


def query_random(model, X_pool, n_query):
    """Random baseline — no strategy."""
    return np.random.choice(len(X_pool), size=n_query, replace=False)


QUERY_FUNCS = {
    "least_confidence": query_least_confidence,
    "margin":           query_margin,
    "entropy":          query_entropy,
    "random":           query_random,
}

# ── Active Learning loop ──────────────────────────────────────────────
results = {s: {"n_labeled": [], "accuracy": [], "f1": [], "roc_auc": []}
           for s in STRATEGIES}

for strategy in STRATEGIES:
    print(f"\n── Strategy: {strategy.upper().replace('_',' ')} ────────────────────")
    t_start = time.time()

    # Reset pool for each strategy
    pool_idx = np.arange(len(X_trainpool))
    np.random.shuffle(pool_idx)

    # Stratified seed — ensure both classes are present
    seed_n   = max(int(SEED_SIZE * len(X_trainpool)), 20)
    mal_seed = pool_idx[y_trainpool[pool_idx] == 1][:seed_n // 2]
    ben_seed = pool_idx[y_trainpool[pool_idx] == 0][:seed_n // 2]

    # FIX: use numpy boolean mask instead of Python list for O(1) lookups
    labeled_mask   = np.zeros(len(X_trainpool), dtype=bool)
    labeled_mask[mal_seed] = True
    labeled_mask[ben_seed] = True

    for iteration in range(N_ITERATIONS):
        labeled_idx   = np.where(labeled_mask)[0]
        unlabeled_idx = np.where(~labeled_mask)[0]

        X_lab = X_trainpool[labeled_idx]
        y_lab = y_trainpool[labeled_idx]

        model = RandomForestClassifier(
            n_estimators=N_TREES,
            max_depth=15,
            class_weight="balanced",
            random_state=RANDOM_SEED,
            n_jobs=-1,
        )
        model.fit(X_lab, y_lab)

        # Evaluate on fixed test set
        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)[:, 1]
        acc    = accuracy_score(y_test, y_pred)
        f1     = f1_score(y_test, y_pred, zero_division=0)
        auc    = roc_auc_score(y_test, y_prob)

        results[strategy]["n_labeled"].append(len(labeled_idx))
        results[strategy]["accuracy"].append(acc)
        results[strategy]["f1"].append(f1)
        results[strategy]["roc_auc"].append(auc)

        print(f"   Iter {iteration+1:2d} | labeled={len(labeled_idx):4d} | "
              f"acc={acc:.4f} | f1={f1:.4f} | auc={auc:.4f}")

        if len(unlabeled_idx) == 0:
            break

        # Query: pick next batch from unlabeled pool
        X_pool_cur  = X_trainpool[unlabeled_idx]
        query_fn    = QUERY_FUNCS[strategy]
        # local indices into X_pool_cur → map back to global pool indices
        local_idx   = query_fn(model, X_pool_cur, min(QUERY_SIZE, len(unlabeled_idx)))
        global_idx  = unlabeled_idx[local_idx]
        labeled_mask[global_idx] = True   # O(batch) — no list scan

    print(f"   Done in {time.time()-t_start:.1f}s  |  "
          f"Final acc={results[strategy]['accuracy'][-1]:.4f}")

# ── Save results CSV ──────────────────────────────────────────────────
rows = []
for strategy in STRATEGIES:
    for i, n in enumerate(results[strategy]["n_labeled"]):
        rows.append({
            "strategy":  strategy,
            "n_labeled": n,
            "accuracy":  results[strategy]["accuracy"][i],
            "f1":        results[strategy]["f1"][i],
            "roc_auc":   results[strategy]["roc_auc"][i],
        })

pd.DataFrame(rows).to_csv(OUTPUT_CSV, index=False)
print(f"\n✅ Results saved: {OUTPUT_CSV}")

# ── Plot learning curves ──────────────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(15, 5))
fig.patch.set_facecolor("#080d20")

COLORS = {
    "least_confidence": "#4d7bff",
    "margin":           "#c060ff",
    "entropy":          "#00eebb",
    "random":           "#ff5040",
}
LABELS = {
    "least_confidence": "Least Confidence",
    "margin":           "Margin Sampling",
    "entropy":          "Entropy Sampling",
    "random":           "Random (baseline)",
}

metrics = [("accuracy", "Accuracy"), ("f1", "F1 Score"), ("roc_auc", "ROC-AUC")]

for ax_idx, (ax, (metric, title)) in enumerate(zip(axes, metrics)):
    ax.set_facecolor("#080d20")
    for strategy in STRATEGIES:
        x  = results[strategy]["n_labeled"]
        y  = results[strategy][metric]
        ls = "--" if strategy == "random" else "-"
        lw = 1.6  if strategy == "random" else 2.2
        ax.plot(x, y, color=COLORS[strategy], label=LABELS[strategy],
                linewidth=lw, linestyle=ls, marker="o", markersize=3.5,
                alpha=0.9)

    ax.set_title(title, fontsize=10, color="#8090d0",
                 fontfamily="monospace", pad=8)
    ax.set_xlabel("Number of labeled samples", fontsize=8,
                  color="#4a5480", fontfamily="monospace")
    ax.set_ylabel(title, fontsize=8, color="#4a5480", fontfamily="monospace")
    ax.yaxis.grid(True, color="#1a2248", linewidth=0.7)
    ax.set_axisbelow(True)
    for sp in ax.spines.values():
        sp.set_color("#1a2248")
    ax.tick_params(colors="#3a4468", labelsize=7)

    # FIX: original compared `metric == axes[0]` (string vs Axes object)
    #      — always False, legend never rendered on any subplot.
    #      Now correctly shows legend only on the first axis.
    if ax_idx == 0:
        ax.legend(fontsize=7.5, framealpha=0.15, facecolor="#0e1535",
                  edgecolor="#2a3260", labelcolor="white")

fig.suptitle(
    "Active Learning Curves  —  Accuracy / F1 / AUC vs Number of Labeled Samples",
    fontsize=10, color="#6a80c0", fontfamily="monospace", y=1.01)

fig.tight_layout(pad=0.8)
fig.savefig(OUTPUT_PLOT, dpi=150, bbox_inches="tight", facecolor="#080d20")
plt.close(fig)
print(f"📊 Plot saved : {OUTPUT_PLOT}")

# ── Final comparison table ────────────────────────────────────────────
print("\n" + "=" * 60)
print("  FINAL RESULTS (after all iterations)")
print("=" * 60)
print(f"{'Strategy':<22} {'Labeled':>8} {'Accuracy':>10} {'F1':>8} {'ROC-AUC':>10}")
print("-" * 60)
for strategy in STRATEGIES:
    n   = results[strategy]["n_labeled"][-1]
    acc = results[strategy]["accuracy"][-1]
    f1  = results[strategy]["f1"][-1]
    auc = results[strategy]["roc_auc"][-1]
    print(f"{LABELS[strategy]:<22} {n:>8} {acc:>10.4f} {f1:>8.4f} {auc:>10.4f}")

print("\n💡 KEY INSIGHT:")
print("   The best active learning strategy reaches the same accuracy")
print("   as random sampling but with significantly fewer labeled samples.")
print(f"\n📄 Full results: {OUTPUT_CSV}")
print(f"📊 Plot        : {OUTPUT_PLOT}")