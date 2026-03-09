# -*- coding: utf-8 -*-
"""
setup_structure.py
════════════════════════════════════════════════════════════════════════
Run this ONCE from your current project folder (where app.py lives).
It will:
  1. Create all required folders
  2. Move every file to its correct location
  3. Generate requirements.txt
  4. Print a summary of what moved where

Usage:
    cd C:\\Users\\DELL\\Desktop\\bank
    python setup.py
════════════════════════════════════════════════════════════════════════
"""

import os
import shutil
import sys

# ── Detect project root (wherever this script is run from) ────────────
ROOT = os.path.abspath(os.path.dirname(__file__))
print("=" * 60)
print("  PROJECT STRUCTURE SETUP")
print("=" * 60)
print(f"\n📂 Project root: {ROOT}\n")

# ════════════════════════════════════════════════════════════════════
# 1. Create folder structure
# ════════════════════════════════════════════════════════════════════
FOLDERS = ["data", "models", "training", "utils", "outputs"]

print("── Creating folders ──────────────────────────────────────")
for folder in FOLDERS:
    path = os.path.join(ROOT, folder)
    # FIX: Check existence BEFORE makedirs so the status is accurate
    already_existed = os.path.exists(path)
    os.makedirs(path, exist_ok=True)
    status = "✅ ready (existed)" if already_existed else "✅ created"
    print(f"   {folder}/  {status}")

# ════════════════════════════════════════════════════════════════════
# 2. File move map  {filename: destination_subfolder}
# ════════════════════════════════════════════════════════════════════
FILE_MAP = {
    # ── Datasets ──────────────────────────────────────────────────
    "Hybrid_dataset.csv":               "data",
    "Hybrid_dataset_augmented.csv":     "data",
    "Hybrid_dataset_extended.csv":      "data",
    "pseudo_labeled_dataset.csv":       "data",
    "drebin_features.csv":              "data",

    # ── Model weights ─────────────────────────────────────────────
    "model_combined.pth":               "models",
    "model_random_forest.pkl":          "models",
    "model_gnn.pth":                    "models",
    "model_lstm.pth":                   "models",
    "edge_index.pt":                    "models",

    # ── Training scripts ──────────────────────────────────────────
    "train_combined.py":                "training",
    "train_gnn.py":                     "training",
    "train_lstm.py":                    "training",
    "classification_decision.py":       "training",

    # ── Utility scripts ───────────────────────────────────────────
    "data_augmentation.py":             "utils",
    "data_augumentation.py":            "utils",   # handles the typo variant too
    "active_learning.py":               "utils",
    "semi_supervised.py":               "utils",
    "predict_extracted.py":             "utils",
    "feature_extractor.py":             "utils",

    # ── Output files ──────────────────────────────────────────────
    "active_learning_curve.png":        "outputs",
    "active_learning_results.csv":      "outputs",
    "semi_supervised_curve.png":        "outputs",
    "semi_supervised_results.csv":      "outputs",
    "augmentation_report.txt":          "outputs",
}

print("\n── Moving files ──────────────────────────────────────────")
moved   = []
skipped = []
missing = []

for filename, dest_folder in FILE_MAP.items():
    src  = os.path.join(ROOT, filename)
    dest = os.path.join(ROOT, dest_folder, filename)

    if os.path.exists(src):
        if os.path.exists(dest):
            skipped.append(filename)
            print(f"   [SKIP]    {filename}  (already at {dest_folder}/)")
        else:
            shutil.move(src, dest)
            moved.append(filename)
            print(f"   [MOVED]   {filename}  ->  {dest_folder}/")
    else:
        missing.append(filename)

# ════════════════════════════════════════════════════════════════════
# 3. Generate requirements.txt
# ════════════════════════════════════════════════════════════════════
requirements = """streamlit>=1.32.0
torch>=2.0.0
torch-geometric>=2.4.0
pandas>=2.0.0
numpy>=1.24.0
scikit-learn>=1.3.0
joblib>=1.3.0
matplotlib>=3.7.0
networkx>=3.1
shap>=0.44.0
"""

req_path = os.path.join(ROOT, "requirements.txt")
if not os.path.exists(req_path):
    with open(req_path, "w") as f:
        f.write(requirements)
    print(f"\n✅ requirements.txt created")
else:
    print(f"\n   requirements.txt already exists — not overwritten")

# ════════════════════════════════════════════════════════════════════
# 4. Summary
# ════════════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("  SUMMARY")
print("=" * 60)
print(f"  Moved   : {len(moved)}")
print(f"  Skipped : {len(skipped)}  (already in place)")
print(f"  Missing : {len(missing)}  (not found in root — OK if not generated yet)")

if missing:
    print("\n  Files not found (will be created by training scripts):")
    for f in missing:
        print(f"    • {f}")

print("\n" + "=" * 60)
print("  NEXT STEPS")
print("=" * 60)
print("  1. Copy Hybrid_dataset.csv  ->  data/")
print("  2. python training/train_combined.py")
print("  3. python training/classification_decision.py")
print("  4. python training/train_lstm.py      (optional)")
print("  5. python training/train_gnn.py       (optional)")
print("  6. streamlit run app.py")
print("=" * 60)