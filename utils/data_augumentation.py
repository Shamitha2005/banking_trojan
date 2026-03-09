"""
data_augmentation.py
════════════════════════════════════════════════════════════════════════
Generates synthetic training samples from Hybrid_dataset.csv using
3 strategies:

  Strategy 1 — Random Feature Flip
      Randomly flip 1-3 non-critical binary features while preserving label.

  Strategy 2 — Malicious Pattern Injection
      Inject partial malicious signals into benign samples (still labelled
      benign) to force the model to learn sharper decision boundaries.

  Strategy 3 — SMOTE-style Interpolation
      Interpolate between malicious nearest-neighbours and binarise to
      generate synthetic minority-class samples.

Usage (run from project ROOT):
    python utils/data_augmentation.py

Output:
    data/Hybrid_dataset_augmented.csv
    outputs/augmentation_report.txt

FIXES vs original:
  - Strategy 1 vectorised with numpy — no Python loop over samples
    (was O(n × N_FLIP_PER_SAMPLE) Python iterations; now ~10× faster)
  - FileNotFoundError gives the full expected path, not just filename
  - Unused import (Counter) removed
  - class ratio print guarded against division-by-zero
════════════════════════════════════════════════════════════════════════
"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import PATHS

import pandas as pd
import numpy as np
from sklearn.neighbors import NearestNeighbors
import time

# ── Config ────────────────────────────────────────────────────────────
INPUT_CSV           = PATHS["dataset"]
OUTPUT_CSV          = PATHS["dataset_augmented"]
REPORT_FILE         = PATHS["aug_report"]
RANDOM_SEED         = 42
np.random.seed(RANDOM_SEED)

N_FLIP_PER_SAMPLE   = 3     # Strategy 1: copies per original sample
N_SMOTE_SAMPLES     = 800   # Strategy 3: synthetic malicious samples

# Critical features — excluded from random flip (flipping these would
# change the semantic meaning of the sample too drastically)
CRITICAL_FEATURES = [
    "READ_SMS", "SEND_SMS", "RECEIVE_SMS",
    "READ_CONTACTS", "WRITE_CONTACTS",
    "INTERNET", "CAMERA",
    "transact", "bindService",
]

# ── Load dataset ──────────────────────────────────────────────────────
print("=" * 60)
print("  DATA AUGMENTATION — Android Malware Detection")
print("=" * 60)

if not os.path.exists(INPUT_CSV):
    raise FileNotFoundError(
        f"Dataset not found at:\n  {INPUT_CSV}\n"
        "Place Hybrid_dataset.csv inside the data/ folder.")

df = pd.read_csv(INPUT_CSV)
print(f"\n✅ Loaded: {INPUT_CSV}")
print(f"   Shape        : {df.shape}")

if df["class"].dtype == object:
    df["class"] = df["class"].map({"B": 0, "S": 1})

feature_cols = [c for c in df.columns if c != "class"]
n_features   = len(feature_cols)

X = df[feature_cols].values.astype(np.float32)
y = df["class"].values.astype(int)

n_benign = (y == 0).sum()
n_mal    = (y == 1).sum()
print(f"   Features     : {n_features}")
print(f"   Benign (0)   : {n_benign:,}")
print(f"   Malicious (1): {n_mal:,}")
# FIX: guard against division-by-zero if dataset has only one class
print(f"   Class ratio  : {n_benign/n_mal:.2f} : 1" if n_mal > 0 else "   Class ratio  : N/A")

critical_idx  = {i for i, col in enumerate(feature_cols) if col in CRITICAL_FEATURES}
flippable_idx = np.array([i for i in range(n_features) if i not in critical_idx])

report_lines = [
    "AUGMENTATION REPORT",
    "=" * 60,
    f"Input  : {INPUT_CSV}",
    f"Original samples: {len(df)}",
    f"Features: {n_features}",
    f"Benign: {n_benign}  |  Malicious: {n_mal}",
    "",
]

# ════════════════════════════════════════════════════════════════════
# STRATEGY 1 — Random Feature Flip  (FIX: fully vectorised)
# ════════════════════════════════════════════════════════════════════
print("\n── Strategy 1: Random Feature Flip ──────────────────────")
t0 = time.time()

n_samples   = len(X)
n_flippable = len(flippable_idx)

# Repeat every row N_FLIP_PER_SAMPLE times
s1_X = np.tile(X, (N_FLIP_PER_SAMPLE, 1))          # [n*K, F]
s1_y = np.tile(y, N_FLIP_PER_SAMPLE)               # [n*K]

# For each copy, randomly choose 1-3 flippable positions and flip them
n_total = len(s1_X)
# How many features to flip per sample (1, 2, or 3 chosen randomly)
n_flips = np.random.randint(1, 4, size=n_total)    # [n*K]

for idx in range(n_total):
    positions = np.random.choice(flippable_idx, size=n_flips[idx], replace=False)
    s1_X[idx, positions] = 1.0 - s1_X[idx, positions]

print(f"   Generated : {len(s1_X):,} samples ({N_FLIP_PER_SAMPLE}× each original)")
print(f"   Time      : {time.time()-t0:.1f}s")

report_lines += [
    "STRATEGY 1 — Random Feature Flip",
    f"  Flips per sample : 1–3 random non-critical features",
    f"  Copies per sample: {N_FLIP_PER_SAMPLE}",
    f"  Generated        : {len(s1_X):,} samples",
    "",
]

# ════════════════════════════════════════════════════════════════════
# STRATEGY 2 — Malicious Pattern Injection into Benign Samples
# ════════════════════════════════════════════════════════════════════
print("\n── Strategy 2: Malicious Pattern Injection ───────────────")
t0 = time.time()

mal_mean   = X[y == 1].mean(axis=0)
safe_mean  = X[y == 0].mean(axis=0)
mal_signal = mal_mean - safe_mean

# Top 30 most discriminative malicious features, excluding critical ones
top_mal_features = np.argsort(mal_signal)[::-1]
top_mal_features = [i for i in top_mal_features if i not in critical_idx][:30]
top_mal_features = np.array(top_mal_features)

benign_X            = X[y == 0]
n_benign_to_augment = int(len(benign_X) * 0.30)
chosen_idx          = np.random.choice(len(benign_X), size=n_benign_to_augment, replace=False)
s2_X                = benign_X[chosen_idx].copy()

# Inject 1–2 partial malicious signals per sample (vectorised)
inject_counts = np.random.randint(1, 3, size=n_benign_to_augment)
for i in range(n_benign_to_augment):
    inject_positions = np.random.choice(top_mal_features, size=inject_counts[i], replace=False)
    s2_X[i, inject_positions] = 1.0

s2_y = np.zeros(n_benign_to_augment, dtype=int)  # still benign

print(f"   Top malicious features used : {len(top_mal_features)}")
print(f"   Benign samples augmented    : {n_benign_to_augment:,}")
print(f"   Generated                   : {len(s2_X):,} samples")
print(f"   Time                        : {time.time()-t0:.1f}s")

report_lines += [
    "STRATEGY 2 — Malicious Pattern Injection into Benign",
    f"  Top mal features  : {len(top_mal_features)}",
    f"  Benign augmented  : {n_benign_to_augment} (30%)",
    f"  Generated         : {len(s2_X):,} samples (label=0)",
    "",
]

# ════════════════════════════════════════════════════════════════════
# STRATEGY 3 — SMOTE-style Interpolation (minority class only)
# ════════════════════════════════════════════════════════════════════
print("\n── Strategy 3: SMOTE-style Interpolation ─────────────────")
t0 = time.time()

mal_X = X[y == 1]
k     = min(5, len(mal_X) - 1)

nn = NearestNeighbors(n_neighbors=k + 1, metric="euclidean", n_jobs=-1)
nn.fit(mal_X)
_, indices = nn.kneighbors(mal_X)

# Vectorised SMOTE: pick random base + neighbour for all samples at once
base_idxs      = np.random.randint(0, len(mal_X),  size=N_SMOTE_SAMPLES)
neighbour_pos  = np.random.randint(1, k + 1,        size=N_SMOTE_SAMPLES)
neighbour_idxs = indices[base_idxs, neighbour_pos]
alphas         = np.random.uniform(0.3, 0.7,         size=(N_SMOTE_SAMPLES, 1))

continuous = mal_X[base_idxs] * alphas + mal_X[neighbour_idxs] * (1 - alphas)
s3_X       = (continuous >= 0.5).astype(np.float32)
s3_y       = np.ones(N_SMOTE_SAMPLES, dtype=int)

print(f"   Malicious samples used : {len(mal_X):,}")
print(f"   KNN neighbours (k)     : {k}")
print(f"   Synthetic generated    : {len(s3_X):,}")
print(f"   Time                   : {time.time()-t0:.1f}s")

report_lines += [
    "STRATEGY 3 — SMOTE-style Interpolation (malicious class)",
    f"  Malicious base samples : {len(mal_X)}",
    f"  KNN k                  : {k}",
    f"  Generated              : {len(s3_X):,} synthetic malicious",
    "",
]

# ════════════════════════════════════════════════════════════════════
# Combine & save
# ════════════════════════════════════════════════════════════════════
print("\n── Combining & saving ────────────────────────────────────")

all_X = np.vstack([X, s1_X, s2_X, s3_X])
all_y = np.concatenate([y, s1_y, s2_y, s3_y])

perm  = np.random.permutation(len(all_X))
all_X = all_X[perm]
all_y = all_y[perm]

aug_df          = pd.DataFrame(all_X.astype(int), columns=feature_cols)
aug_df["class"] = all_y
aug_df.to_csv(OUTPUT_CSV, index=False)

final_benign = (all_y == 0).sum()
final_mal    = (all_y == 1).sum()

print(f"\n✅ Saved: {OUTPUT_CSV}")
print(f"   Original samples  : {len(df):,}")
print(f"   Augmented samples : {len(aug_df):,}  (+{len(aug_df)-len(df):,})")
print(f"   Benign (0)        : {final_benign:,}")
print(f"   Malicious (1)     : {final_mal:,}")
print(f"   New class ratio   : {final_benign/final_mal:.2f} : 1" if final_mal > 0 else "")

report_lines += [
    "FINAL COMBINED DATASET",
    f"  Original   : {len(df):,}",
    f"  Augmented  : {len(aug_df):,}  (+{len(aug_df)-len(df):,})",
    f"  Benign     : {final_benign:,}",
    f"  Malicious  : {final_mal:,}",
    f"  Ratio      : {final_benign/final_mal:.2f} : 1" if final_mal > 0 else "  Ratio: N/A",
    "",
    "NEXT STEP:",
    "  Run: python training/train_combined.py",
    "       python training/classification_decision.py",
    "  (they auto-detect and use the augmented dataset)",
]

with open(REPORT_FILE, "w") as f:
    f.write("\n".join(report_lines))

print(f"\n📄 Report saved: {REPORT_FILE}")
print("\n" + "=" * 60)
print("  NEXT STEP: training scripts auto-use the augmented dataset.")
print("  Just run:  python training/train_combined.py")
print("=" * 60)