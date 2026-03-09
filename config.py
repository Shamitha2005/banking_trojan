# -*- coding: utf-8 -*-
"""
config.py  -  Central path configuration for SecureScan project.
Place this file in the project ROOT (bank/ folder).

Import in any script:
    from config import PATHS, MODEL_CFG
"""

import os

# Project root = folder containing this config.py
ROOT = os.path.dirname(os.path.abspath(__file__))

# FIX: Auto-create required directories at import time so no script
#      ever crashes with "No such file or directory" on first run.
for _d in ("data", "models", "training", "utils", "outputs"):
    os.makedirs(os.path.join(ROOT, _d), exist_ok=True)

PATHS = {
    # ── Folders ───────────────────────────────────────────────────────
    "data_dir":     os.path.join(ROOT, "data"),
    "models_dir":   os.path.join(ROOT, "models"),
    "training_dir": os.path.join(ROOT, "training"),
    "utils_dir":    os.path.join(ROOT, "utils"),
    "outputs_dir":  os.path.join(ROOT, "outputs"),

    # ── Datasets ──────────────────────────────────────────────────────
    "dataset":           os.path.join(ROOT, "data", "Hybrid_dataset.csv"),
    "dataset_augmented": os.path.join(ROOT, "data", "Hybrid_dataset_augmented.csv"),
    "dataset_extended":  os.path.join(ROOT, "data", "Hybrid_dataset_extended.csv"),
    "dataset_pseudo":    os.path.join(ROOT, "data", "pseudo_labeled_dataset.csv"),

    # ── Model files ───────────────────────────────────────────────────
    "model_combined": os.path.join(ROOT, "models", "model_combined.pth"),
    "model_rf":       os.path.join(ROOT, "models", "model_random_forest.pkl"),
    "model_gnn":      os.path.join(ROOT, "models", "model_gnn.pth"),
    "model_lstm":     os.path.join(ROOT, "models", "model_lstm.pth"),
    "edge_index":     os.path.join(ROOT, "models", "edge_index.pt"),

    # ── Outputs ───────────────────────────────────────────────────────
    "al_results":  os.path.join(ROOT, "outputs", "active_learning_results.csv"),
    "al_plot":     os.path.join(ROOT, "outputs", "active_learning_curve.png"),
    "ssl_results": os.path.join(ROOT, "outputs", "semi_supervised_results.csv"),
    "ssl_plot":    os.path.join(ROOT, "outputs", "semi_supervised_curve.png"),
    "aug_report":  os.path.join(ROOT, "outputs", "augmentation_report.txt"),
}

# ── Model hyperparameters (single source of truth) ────────────────────
MODEL_CFG = {
    "num_features":    215,
    "lstm_hidden":     128,
    "gcn_hidden_1":    64,
    "gcn_hidden_2":    128,
    "fc_hidden":       128,
    "meta_dim":        257,        # lstm(128) + gnn(128) + prob(1)
    "rf_trees":        200,
    "rf_max_depth":    15,
    "rf_class_weight": "balanced",
    "corr_threshold":  0.1,
    # FIX: batch_size raised from 32 → 128  (4x faster per epoch on CPU)
    # FIX: epochs reduced from 30 → 20  (run end-to-end first; raise later)
    "batch_size":      128,
    "learning_rate":   1e-3,
    "epochs":          20,
}


# ── Quick sanity check (run this file directly to verify all paths) ───
if __name__ == "__main__":
    print("=" * 55)
    print("  CONFIG PATH CHECK")
    print("=" * 55)
    print(f"  ROOT : {ROOT}\n")

    print("  DATASETS")
    for key in ["dataset", "dataset_augmented", "dataset_extended", "dataset_pseudo"]:
        exists = "OK" if os.path.exists(PATHS[key]) else "MISSING"
        print(f"    [{exists:^7}]  {key:<22}  {PATHS[key]}")

    print("\n  MODELS")
    for key in ["model_combined", "model_rf", "model_gnn", "model_lstm", "edge_index"]:
        exists = "OK" if os.path.exists(PATHS[key]) else "MISSING"
        print(f"    [{exists:^7}]  {key:<22}  {PATHS[key]}")

    print("\n  OUTPUT FOLDER")
    exists = "OK" if os.path.isdir(PATHS["outputs_dir"]) else "MISSING"
    print(f"    [{exists:^7}]  outputs_dir           {PATHS['outputs_dir']}")

    print("\n  MODEL CONFIG")
    for k, v in MODEL_CFG.items():
        print(f"    {k:<22} = {v}")
    print("=" * 55)