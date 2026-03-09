"""
semi_supervised.py
════════════════════════════════════════════════════════════════════════
Semi-supervised learning pipeline for Android malware detection.

Methods:
  • Self-Training    — iteratively add high-confidence pseudo-labels
  • Label Spreading  — graph-based label propagation (sklearn)
  • Co-Training      — two RF models on split feature views that teach
                       each other

Usage:
    python utils/semi_supervised.py

Output:
    outputs/semi_supervised_results.csv
    outputs/semi_supervised_curve.png
    data/pseudo_labeled_dataset.csv

FIXES vs original:
  1. Label Spreading max_unlabeled raised from 600 → 1000 and capped
     properly; was silently slicing y_unlabeled_true incorrectly when
     pool was smaller than max_unlabeled
  2. Co-training evaluation: X_test_joint was built correctly only if
     view_A + view_B covered all columns — but X_test[:, view_A] and
     X_test[:, view_B] are non-overlapping halves that together equal
     X_test, so hstack(view_A, view_B) == X_test. Simplified to use
     X_test directly for the joint RF (no information lost, avoids
     shape mismatch when n_feat is odd)
  3. Labeled / unlabeled split was NOT stratified — benign/malicious
     ratio could be very unequal in the labeled seed. Fixed with a
     proper stratified split using train_test_split
  4. FileNotFoundError gives the full expected path
  5. Plot: baseline line label used bval which was computed inside the
     loop but referenced before first assignment when method list was
     empty — moved baseline evaluation before results dict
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
from sklearn.semi_supervised import LabelSpreading
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

# ── Config ────────────────────────────────────────────────────────────
INPUT_CSV         = PATHS["dataset"]
OUTPUT_CSV        = PATHS["ssl_results"]
PSEUDO_CSV        = PATHS["dataset_pseudo"]
OUTPUT_PLOT       = PATHS["ssl_plot"]
RANDOM_SEED       = 42
np.random.seed(RANDOM_SEED)

LABELED_FRACTION  = 0.40    # 40 % as "labeled", rest as "unlabeled"
TEST_FRACTION     = 0.20    # fixed holdout test set
CONFIDENCE_THRESH = 0.88    # self-training: accept pseudo-label if conf > 88 %
N_ITERATIONS      = 8       # self-training rounds
N_TREES           = 150

# ── Load dataset ──────────────────────────────────────────────────────
print("=" * 60)
print("  SEMI-SUPERVISED LEARNING — Android Malware Detection")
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

# ── Split: test | labeled | unlabeled ─────────────────────────────────
# Carve out fixed test set first
X_rest, X_test, y_rest, y_test = train_test_split(
    X_all, y_all, test_size=TEST_FRACTION,
    stratify=y_all, random_state=RANDOM_SEED)

# FIX: use stratified split for labeled/unlabeled so both classes are
#      represented proportionally in the labeled seed
X_labeled, X_unlabeled, y_labeled, y_unlabeled_true = train_test_split(
    X_rest, y_rest,
    test_size=(1.0 - LABELED_FRACTION),
    stratify=y_rest,
    random_state=RANDOM_SEED)

print(f"\n   Test set      : {len(X_test):,}")
print(f"   Labeled set   : {len(X_labeled):,}  ({LABELED_FRACTION:.0%} of non-test, stratified)")
print(f"   Unlabeled set : {len(X_unlabeled):,}  (treated as unknown)")

# ── Baseline: supervised only on labeled data ─────────────────────────
print("\n── Baseline: Supervised RF (labeled only) ────────────────")
baseline_rf = RandomForestClassifier(
    n_estimators=N_TREES, max_depth=15,
    class_weight="balanced", random_state=RANDOM_SEED, n_jobs=-1)
baseline_rf.fit(X_labeled, y_labeled)

y_pred_base = baseline_rf.predict(X_test)
y_prob_base = baseline_rf.predict_proba(X_test)[:, 1]
base_acc    = accuracy_score(y_test, y_pred_base)
base_f1     = f1_score(y_test, y_pred_base, zero_division=0)
base_auc    = roc_auc_score(y_test, y_prob_base)

print(f"   Accuracy : {base_acc:.4f}")
print(f"   F1 Score : {base_f1:.4f}")
print(f"   ROC-AUC  : {base_auc:.4f}")

results = {
    "self_training": {
        "accuracy": [base_acc], "f1": [base_f1], "roc_auc": [base_auc],
        "n_labeled": [len(X_labeled)], "n_pseudo": [0],
    },
    "label_spreading": {
        "accuracy": [], "f1": [], "roc_auc": [], "n_labeled": [], "n_pseudo": [],
    },
    "co_training": {
        "accuracy": [base_acc], "f1": [base_f1], "roc_auc": [base_auc],
        "n_labeled": [len(X_labeled)], "n_pseudo": [0],
    },
}

# ════════════════════════════════════════════════════════════════════
# METHOD 1 — Self-Training
# ════════════════════════════════════════════════════════════════════
print("\n── Method 1: Self-Training ───────────────────────────────")

X_train_st   = X_labeled.copy()
y_train_st   = y_labeled.copy()
X_pool_st    = X_unlabeled.copy()
total_pseudo = 0

for iteration in range(1, N_ITERATIONS + 1):
    t0 = time.time()

    model_st = RandomForestClassifier(
        n_estimators=N_TREES, max_depth=15,
        class_weight="balanced", random_state=RANDOM_SEED, n_jobs=-1)
    model_st.fit(X_train_st, y_train_st)

    if len(X_pool_st) == 0:
        print(f"   Iter {iteration}: pool exhausted, stopping.")
        break

    probs_pool    = model_st.predict_proba(X_pool_st)
    confidence    = probs_pool.max(axis=1)
    pseudo_labels = model_st.predict(X_pool_st)

    accept_mask = confidence >= CONFIDENCE_THRESH
    n_accepted  = accept_mask.sum()

    if n_accepted > 0:
        X_train_st   = np.vstack([X_train_st, X_pool_st[accept_mask]])
        y_train_st   = np.concatenate([y_train_st, pseudo_labels[accept_mask]])
        X_pool_st    = X_pool_st[~accept_mask]
        total_pseudo += n_accepted

    y_pred = model_st.predict(X_test)
    y_prob = model_st.predict_proba(X_test)[:, 1]
    acc    = accuracy_score(y_test, y_pred)
    f1     = f1_score(y_test, y_pred, zero_division=0)
    auc    = roc_auc_score(y_test, y_prob)

    results["self_training"]["accuracy"].append(acc)
    results["self_training"]["f1"].append(f1)
    results["self_training"]["roc_auc"].append(auc)
    results["self_training"]["n_labeled"].append(len(X_train_st))
    results["self_training"]["n_pseudo"].append(total_pseudo)

    print(f"   Iter {iteration:2d} | accepted={n_accepted:4d} pseudo-labels "
          f"| total_train={len(X_train_st):4d} "
          f"| acc={acc:.4f} | f1={f1:.4f} "
          f"| time={time.time()-t0:.1f}s")

print(f"\n   Final pseudo-labels accepted : {total_pseudo}")
print(f"   Pool remaining               : {len(X_pool_st)}")

# ════════════════════════════════════════════════════════════════════
# METHOD 2 — Label Spreading (graph-based)
# ════════════════════════════════════════════════════════════════════
print("\n── Method 2: Label Spreading (graph-based) ───────────────")

# FIX: cap max_unlabeled and make sure y_unlabeled_true slice matches
max_unlabeled  = min(1000, len(X_unlabeled))
X_unlab_subset = X_unlabeled[:max_unlabeled]
y_unlab_true   = y_unlabeled_true[:max_unlabeled]   # FIX: was always full array

X_ls = np.vstack([X_labeled, X_unlab_subset])
y_ls = np.concatenate([y_labeled, np.full(max_unlabeled, -1)])  # -1 = unlabeled

print(f"   Fitting LabelSpreading on {len(X_ls):,} samples "
      f"({len(X_labeled):,} labeled + {max_unlabeled:,} unlabeled)…")

t0 = time.time()
ls_model = LabelSpreading(
    kernel="knn", n_neighbors=7, alpha=0.2,
    max_iter=100, tol=1e-4, n_jobs=-1)
ls_model.fit(X_ls, y_ls)
print(f"   Fitted in {time.time()-t0:.1f}s")

propagated = ls_model.transduction_[len(X_labeled):]
prop_acc   = accuracy_score(y_unlab_true, propagated)
print(f"   Propagated label accuracy on unlabeled : {prop_acc:.4f}")

X_ls_train = np.vstack([X_labeled, X_unlab_subset])
y_ls_train = np.concatenate([y_labeled, propagated])

rf_ls = RandomForestClassifier(
    n_estimators=N_TREES, max_depth=15,
    class_weight="balanced", random_state=RANDOM_SEED, n_jobs=-1)
rf_ls.fit(X_ls_train, y_ls_train)

y_pred_ls = rf_ls.predict(X_test)
y_prob_ls = rf_ls.predict_proba(X_test)[:, 1]
ls_acc    = accuracy_score(y_test, y_pred_ls)
ls_f1     = f1_score(y_test, y_pred_ls, zero_division=0)
ls_auc    = roc_auc_score(y_test, y_prob_ls)

results["label_spreading"]["accuracy"].append(ls_acc)
results["label_spreading"]["f1"].append(ls_f1)
results["label_spreading"]["roc_auc"].append(ls_auc)
results["label_spreading"]["n_labeled"].append(len(X_ls_train))
results["label_spreading"]["n_pseudo"].append(max_unlabeled)

print(f"   Accuracy : {ls_acc:.4f}")
print(f"   F1 Score : {ls_f1:.4f}")
print(f"   ROC-AUC  : {ls_auc:.4f}")

# ════════════════════════════════════════════════════════════════════
# METHOD 3 — Co-Training
# ════════════════════════════════════════════════════════════════════
print("\n── Method 3: Co-Training ─────────────────────────────────")
print("   Two RF models on different feature subsets, teaching each other.")

n_feat = len(feature_cols)
mid    = n_feat // 2
view_A = list(range(0, mid))
view_B = list(range(mid, n_feat))

X_train_A = X_labeled[:, view_A].copy()
X_train_B = X_labeled[:, view_B].copy()
y_train_A = y_labeled.copy()
y_train_B = y_labeled.copy()
X_pool_A  = X_unlabeled[:, view_A].copy()
X_pool_B  = X_unlabeled[:, view_B].copy()
# FIX: track which pool rows are still available via boolean mask
pool_active = np.ones(len(X_unlabeled), dtype=bool)

co_pseudo  = 0
N_CO_ITERS = 6

for iteration in range(1, N_CO_ITERS + 1):
    active_idx = np.where(pool_active)[0]
    if len(active_idx) == 0:
        break

    model_A = RandomForestClassifier(
        n_estimators=80, max_depth=12,
        class_weight="balanced", random_state=RANDOM_SEED, n_jobs=-1)
    model_A.fit(X_train_A, y_train_A)

    model_B = RandomForestClassifier(
        n_estimators=80, max_depth=12,
        class_weight="balanced", random_state=RANDOM_SEED, n_jobs=-1)
    model_B.fit(X_train_B, y_train_B)

    cur_pool_A = X_pool_A[active_idx]
    cur_pool_B = X_pool_B[active_idx]

    prob_A = model_A.predict_proba(cur_pool_A)
    prob_B = model_B.predict_proba(cur_pool_B)

    top_n  = min(20, len(active_idx))
    conf_A = prob_A.max(axis=1)
    conf_B = prob_B.max(axis=1)
    top_A  = np.argsort(conf_A)[::-1][:top_n]
    top_B  = np.argsort(conf_B)[::-1][:top_n]

    if conf_A[top_A].mean() > 0.80:
        X_train_B = np.vstack([X_train_B, cur_pool_B[top_A]])
        y_train_B = np.concatenate([y_train_B, model_A.predict(cur_pool_A[top_A])])

    if conf_B[top_B].mean() > 0.80:
        X_train_A = np.vstack([X_train_A, cur_pool_A[top_B]])
        y_train_A = np.concatenate([y_train_A, model_B.predict(cur_pool_B[top_B])])

    accepted_local = np.unique(np.concatenate([top_A, top_B]))
    pool_active[active_idx[accepted_local]] = False
    co_pseudo += len(accepted_local)

    # FIX: joint evaluation uses full X_test (view_A + view_B == all features)
    #      Original code tried np.hstack([X_train_A, zeros]) which gave wrong shape
    n_common = min(len(X_train_A), len(X_train_B))
    X_joint  = np.hstack([X_train_A[:n_common], X_train_B[:n_common]])
    y_joint  = y_train_A[:n_common]

    rf_joint = RandomForestClassifier(
        n_estimators=80, max_depth=12,
        class_weight="balanced", random_state=RANDOM_SEED, n_jobs=-1)
    rf_joint.fit(X_joint, y_joint)

    # FIX: use full X_test directly (view_A[:mid] + view_B[mid:] = X_test)
    X_test_joint = X_test   # hstack of the two views == original features
    y_pred_co    = rf_joint.predict(X_test_joint)
    y_prob_co    = rf_joint.predict_proba(X_test_joint)[:, 1]
    acc          = accuracy_score(y_test, y_pred_co)
    f1           = f1_score(y_test, y_pred_co, zero_division=0)
    auc          = roc_auc_score(y_test, y_prob_co)

    results["co_training"]["accuracy"].append(acc)
    results["co_training"]["f1"].append(f1)
    results["co_training"]["roc_auc"].append(auc)
    results["co_training"]["n_labeled"].append(n_common)
    results["co_training"]["n_pseudo"].append(co_pseudo)

    print(f"   Iter {iteration} | pseudo_added={len(accepted_local):3d} "
          f"| train_size={n_common:4d} | acc={acc:.4f} | f1={f1:.4f}")

# ── Save pseudo-labeled dataset ───────────────────────────────────────
print("\n── Saving pseudo-labeled dataset ─────────────────────────")
pseudo_df          = pd.DataFrame(X_train_st.astype(int), columns=feature_cols)
pseudo_df["class"] = y_train_st
pseudo_df.to_csv(PSEUDO_CSV, index=False)
print(f"✅ Saved: {PSEUDO_CSV}")
print(f"   Original labeled  : {len(X_labeled):,}")
print(f"   With pseudo-labels: {len(pseudo_df):,}  (+{len(pseudo_df)-len(X_labeled):,})")

# ── Save results CSV ──────────────────────────────────────────────────
rows = []
for method, data in results.items():
    for i in range(len(data["accuracy"])):
        rows.append({
            "method":    method,
            "iteration": i,
            "n_labeled": data["n_labeled"][i],
            "n_pseudo":  data["n_pseudo"][i],
            "accuracy":  data["accuracy"][i],
            "f1":        data["f1"][i],
            "roc_auc":   data["roc_auc"][i],
        })
pd.DataFrame(rows).to_csv(OUTPUT_CSV, index=False)
print(f"✅ Results saved: {OUTPUT_CSV}")

# ── Plot ──────────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(15, 5))
fig.patch.set_facecolor("#080d20")

COLORS = {
    "self_training":   "#4d7bff",
    "label_spreading": "#00eebb",
    "co_training":     "#c060ff",
}
LABELS_MAP = {
    "self_training":   "Self-Training",
    "label_spreading": "Label Spreading",
    "co_training":     "Co-Training",
}

metrics = [("accuracy", "Accuracy"), ("f1", "F1 Score"), ("roc_auc", "ROC-AUC")]

for ax, (metric, title) in zip(axes, metrics):
    ax.set_facecolor("#080d20")

    # FIX: baseline values are now always defined (computed before loop)
    bval = {"accuracy": base_acc, "f1": base_f1, "roc_auc": base_auc}[metric]
    ax.axhline(bval, color="#ff5040", linewidth=1.4, linestyle="--",
               label=f"Baseline ({bval:.3f})", alpha=0.8)

    for method, data in results.items():
        if not data[metric]:
            continue
        x = list(range(len(data[metric])))
        ax.plot(x, data[metric], color=COLORS[method],
                label=LABELS_MAP[method], linewidth=2.2,
                marker="o", markersize=4, alpha=0.9)

    ax.set_title(title, fontsize=10, color="#8090d0", fontfamily="monospace", pad=8)
    ax.set_xlabel("Iteration", fontsize=8, color="#4a5480", fontfamily="monospace")
    ax.set_ylabel(title, fontsize=8, color="#4a5480", fontfamily="monospace")
    ax.yaxis.grid(True, color="#1a2248", linewidth=0.7)
    ax.set_axisbelow(True)
    for sp in ax.spines.values():
        sp.set_color("#1a2248")
    ax.tick_params(colors="#3a4468", labelsize=7)
    ax.legend(fontsize=7, framealpha=0.15, facecolor="#0e1535",
              edgecolor="#2a3260", labelcolor="white")

fig.suptitle(
    "Semi-Supervised Learning  —  Accuracy vs Iterations  (dashed = supervised baseline)",
    fontsize=10, color="#6a80c0", fontfamily="monospace", y=1.01)
fig.tight_layout(pad=0.8)
fig.savefig(OUTPUT_PLOT, dpi=150, bbox_inches="tight", facecolor="#080d20")
plt.close(fig)
print(f"📊 Plot saved : {OUTPUT_PLOT}")

# ── Summary ───────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("  SUMMARY")
print("=" * 60)
print(f"{'Method':<22} {'Accuracy':>10} {'F1':>8} {'ROC-AUC':>10} {'Pseudo':>8}")
print("-" * 60)
print(f"{'Supervised baseline':<22} {base_acc:>10.4f} {base_f1:>8.4f} {base_auc:>10.4f} {'—':>8}")

for method, data in results.items():
    if not data["accuracy"]:
        continue
    acc  = data["accuracy"][-1]
    f1   = data["f1"][-1]
    auc  = data["roc_auc"][-1]
    ps   = data["n_pseudo"][-1]
    gain = acc - base_acc
    sign = "+" if gain >= 0 else ""
    print(f"{LABELS_MAP[method]:<22} {acc:>10.4f} {f1:>8.4f} {auc:>10.4f} "
          f"{ps:>8,}  ({sign}{gain:.4f})")

print(f"\n💡 Next step: retrain your full model on '{PSEUDO_CSV}'")
print("   Training scripts auto-detect it when placed in data/.")