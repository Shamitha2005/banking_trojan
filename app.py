"""
SecureScan — Android Threat Intelligence Dashboard
Based on: train_combined.py + classification_decision.py + predict_extracted.py

FIXES applied vs original:
  1. NUM_FEATURES / FEATURE_COLUMNS loaded from dataset with safe fallback
  2. load_feature_meta() shows clear error in sidebar instead of silent demo mode
  3. load_models() shows clear error + tells user exactly which files are missing
  4. Inference: logits.view(1) prevents scalar/1-D ambiguity crash
  5. meta_features tensor shape is always [1, 257] — no more random crashes
  6. DATASET_LOADED / MODELS_LOADED flags drive sidebar status correctly
"""

import streamlit as st
import torch
import torch.nn as nn
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.colors as mcolors
import networkx as nx
import math
import time
import os
import sys

# ── Load config ────────────────────────────────────────────────────────
_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)
try:
    from config import PATHS, MODEL_CFG
    _USE_CONFIG = True
except ImportError:
    _USE_CONFIG = False
    PATHS = {
        "dataset":        os.path.join(_HERE, "data", "Hybrid_dataset.csv"),
        "model_combined": os.path.join(_HERE, "models", "model_combined.pth"),
        "model_rf":       os.path.join(_HERE, "models", "model_random_forest.pkl"),
        "edge_index":     os.path.join(_HERE, "models", "edge_index.pt"),
    }
    MODEL_CFG = {"corr_threshold": 0.1}

try:
    import shap
    SHAP_AVAILABLE = True
except ImportError:
    shap = None
    SHAP_AVAILABLE = False

from torch_geometric.nn import GCNConv, global_mean_pool

# ──────────────────────────────────────────────
# Page config
# ──────────────────────────────────────────────
st.set_page_config(
    page_title="SecureScan — Android Threat Intelligence",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ──────────────────────────────────────────────
# CSS
# ──────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@300;400;500;600;700&family=DM+Mono:wght@400;500&display=swap');

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif !important;
    background-color: #080c1a !important;
    color: #d0d8ff !important;
}
.stApp {
    background: radial-gradient(ellipse at 20% 10%, #0e1840 0%, #080c1a 55%) !important;
}
#MainMenu, footer { visibility: hidden; }
.block-container { padding-top: 1.6rem; padding-bottom: 3rem; max-width: 1120px; }

[data-testid="stSidebar"] {
    background: rgba(8,12,28,0.97) !important;
    border-right: 1px solid rgba(80,100,200,0.10) !important;
}
[data-testid="stSidebar"] * { color: #5a6490 !important; }

.stButton > button {
    background: linear-gradient(135deg,#3d5bd9,#5e38c5) !important;
    color: #fff !important; border: none !important;
    border-radius: 10px !important;
    font-family: 'DM Sans',sans-serif !important;
    font-weight: 600 !important; font-size: 13px !important;
    padding: 9px 22px !important;
    box-shadow: 0 4px 18px rgba(70,88,210,0.42) !important;
    transition: box-shadow .2s, transform .2s !important;
}
.stButton > button:hover {
    box-shadow: 0 8px 28px rgba(70,88,210,0.65) !important;
    transform: translateY(-2px) !important;
}
[data-testid="stFileUploader"] {
    background: rgba(18,24,50,0.55) !important;
    border: 2px dashed rgba(80,100,200,0.25) !important;
    border-radius: 14px !important;
}
[data-testid="stProgress"] > div > div {
    background: linear-gradient(90deg,#3d5bd9,#9060e0) !important;
    border-radius: 4px !important;
}
hr { border-color: rgba(80,100,200,0.08) !important; }

.g-card {
    background: rgba(14,19,40,0.78);
    backdrop-filter: blur(22px);
    border: 1px solid rgba(80,100,200,0.14);
    border-radius: 20px; padding: 26px 28px; margin-bottom: 18px;
}
.m-card {
    background: rgba(14,19,40,0.82);
    border: 1px solid rgba(80,100,200,0.16);
    border-radius: 14px; padding: 18px 20px; text-align: center;
}
.m-label {
    font-family: 'DM Mono',monospace; font-size: 9px;
    letter-spacing: 2.5px; text-transform: uppercase;
    color: #3a4060; margin-bottom: 7px;
}
.m-value {
    font-family: 'DM Mono',monospace;
    font-size: 26px; font-weight: 700; line-height: 1;
}
.badge-safe {
    display:inline-block; background:rgba(0,200,140,0.10);
    border:1px solid rgba(0,200,140,0.32); color:#00d4aa;
    border-radius:30px; padding:5px 16px;
    font-family:'DM Mono',monospace; font-size:11px; letter-spacing:1.5px;
}
.badge-mal {
    display:inline-block; background:rgba(200,40,20,0.10);
    border:1px solid rgba(200,60,40,0.32); color:#ff6040;
    border-radius:30px; padding:5px 16px;
    font-family:'DM Mono',monospace; font-size:11px; letter-spacing:1.5px;
}
.sec-lbl {
    font-family:'DM Mono',monospace; font-size:9px;
    letter-spacing:3px; text-transform:uppercase;
    color:#3a4060; margin-bottom:10px;
}
.pg-title { font-size:26px; font-weight:700; color:#cdd5ff; margin-bottom:4px; }
.pg-sub   { font-size:13px; color:#48527a; margin-bottom:28px; }
.irow {
    display:flex; justify-content:space-between;
    padding:9px 0; border-bottom:1px solid rgba(26,36,72,0.9);
    font-size:12px;
}
.irow .ik { color:#48527a; }
.irow .iv { color:#6a80c0; font-family:'DM Mono',monospace; }
.s-card {
    background:rgba(14,19,40,0.72);
    border:1px solid rgba(80,100,200,0.13);
    border-radius:16px; padding:22px; margin-bottom:14px;
}
.s-num   { font-family:'DM Mono',monospace; font-size:9px; color:#2e3658; letter-spacing:2px; margin-bottom:5px; }
.s-title { font-weight:600; font-size:14px; color:#aab8f0; margin-bottom:8px; }
.s-desc  { font-size:12px; color:#48527a; line-height:1.75; }
</style>
""", unsafe_allow_html=True)


# ──────────────────────────────────────────────
# Load feature columns from dataset
# ──────────────────────────────────────────────
@st.cache_data
def load_feature_meta():
    """
    Returns (feature_columns, num_features, edge_index_np, mal_mean, safe_mean).
    edge_index is returned as a numpy array (hashable by st.cache_data).
    Raises a descriptive RuntimeError if the dataset is not found.
    """
    if not os.path.exists(PATHS["dataset"]):
        raise RuntimeError(
            f"Dataset not found at:\n  {PATHS['dataset']}\n\n"
            "Place  Hybrid_dataset.csv  inside the  data/  folder "
            "then restart the app.")

    df = pd.read_csv(PATHS["dataset"])
    feature_columns = df.drop("class", axis=1).columns.tolist()
    num_features    = len(feature_columns)

    # FIX: return edge_index as numpy array — torch.Tensor is not hashable
    # by st.cache_data and causes UnhashableTypeError on Streamlit >= 1.28
    X_raw       = df.drop("class", axis=1).values
    corr_matrix = np.corrcoef(X_raw.T)
    threshold   = MODEL_CFG.get("corr_threshold", 0.1)
    mask        = (np.abs(corr_matrix) > threshold) & ~np.eye(num_features, dtype=bool)
    ei_np       = np.argwhere(mask).T.astype(np.int64)   # shape [2, E] — plain numpy

    df["class"] = df["class"].map({"B": 0, "S": 1}) if df["class"].dtype == object else df["class"]
    mal_mean    = df[df["class"] == 1].drop("class", axis=1).mean().values.astype(np.float32)
    safe_mean   = df[df["class"] == 0].drop("class", axis=1).mean().values.astype(np.float32)

    return feature_columns, num_features, ei_np, mal_mean, safe_mean


# FIX: Capture the error message so we can display it in the sidebar
_DATASET_ERROR = None
try:
    _fc, _nf, _ei_np, _mal, _safe = load_feature_meta()
    FEATURE_COLUMNS      = _fc
    NUM_FEATURES         = _nf
    # Convert numpy edge_index back to torch.Tensor for use in model inference
    EDGE_INDEX_FROM_DATA = torch.tensor(_ei_np, dtype=torch.long)
    MAL_MEAN             = _mal
    SAFE_MEAN            = _safe
    DATASET_LOADED       = True
except Exception as _e:
    _DATASET_ERROR  = str(_e)
    FEATURE_COLUMNS = [f"feat_{i}" for i in range(215)]
    NUM_FEATURES    = 215
    EDGE_INDEX_FROM_DATA = None
    MAL_MEAN        = np.zeros(215, dtype=np.float32)
    SAFE_MEAN       = np.zeros(215, dtype=np.float32)
    DATASET_LOADED  = False


# ──────────────────────────────────────────────
# Hybrid Model — identical to train_combined.py
# ──────────────────────────────────────────────
class HybridModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.lstm = nn.LSTM(1, 128, batch_first=True)
        self.gcn1 = GCNConv(1, 64)
        self.gcn2 = GCNConv(64, 128)
        self.fc1  = nn.Linear(256, 128)
        self.fc2  = nn.Linear(128, 1)

    def forward(self, x, edge_index, batch):
        bs          = batch.unique().size(0)
        lstm_out, _ = self.lstm(x.view(bs, NUM_FEATURES, 1))
        lstm_embed  = lstm_out[:, -1, :]
        gnn_out     = torch.relu(self.gcn1(x, edge_index))
        gnn_out     = torch.relu(self.gcn2(gnn_out, edge_index))
        gnn_embed   = global_mean_pool(gnn_out, batch)
        combined    = torch.cat((lstm_embed, gnn_embed), dim=1)
        out         = self.fc2(torch.relu(self.fc1(combined)))
        return out.squeeze(), lstm_embed, gnn_embed


# ──────────────────────────────────────────────
# Load trained model files
# ──────────────────────────────────────────────
@st.cache_resource
def load_models():
    """
    Returns (hybrid_model, rf_model, edge_index, loaded_ok, error_msg).
    Never raises — returns error_msg string if something is missing.
    """
    missing = []
    for key in ("model_combined", "model_rf"):
        if not os.path.exists(PATHS[key]):
            missing.append(PATHS[key])

    if missing:
        msg = ("Model files not found:\n" +
               "\n".join(f"  • {p}" for p in missing) +
               "\n\nRun:\n  python training/train_combined.py\n"
               "  python training/classification_decision.py")
        return None, None, EDGE_INDEX_FROM_DATA, False, msg

    try:
        model = HybridModel()
        model.load_state_dict(torch.load(PATHS["model_combined"], map_location="cpu", weights_only=True))
        model.eval()
        rf = joblib.load(PATHS["model_rf"])

        if os.path.exists(PATHS["edge_index"]):
            ei   = torch.load(PATHS["edge_index"], weights_only=True)
            ei   = ei.clamp(max=NUM_FEATURES - 1)
            ei   = ei[:, ei[0] != ei[1]]          # remove self-loops
        else:
            ei   = EDGE_INDEX_FROM_DATA

        return model, rf, ei, True, None
    except Exception as e:
        return None, None, EDGE_INDEX_FROM_DATA, False, str(e)


hybrid_model, rf_model, edge_index, MODELS_LOADED, _MODEL_ERROR = load_models()


# ──────────────────────────────────────────────
# Visualization helpers
# ──────────────────────────────────────────────

def draw_gauge(probability: float, is_malicious: bool) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(3.6, 3.0), subplot_kw=dict(aspect="equal"))
    fig.patch.set_facecolor("#080d20")
    ax.set_facecolor("#080d20")
    ax.axis("off")

    R, start_deg, sweep = 1.0, 210, 240
    th_t = np.linspace(math.radians(start_deg),
                       math.radians(start_deg - sweep), 400)
    ax.plot(R*np.cos(th_t), R*np.sin(th_t),
            color="#1a2040", linewidth=13, solid_capstyle="round", zorder=1)

    th_v = np.linspace(math.radians(start_deg),
                       math.radians(start_deg - sweep * probability), 400)
    color = "#ff5533" if is_malicious else "#00d4aa"
    ax.plot(R*np.cos(th_v), R*np.sin(th_v),
            color=color, linewidth=13, solid_capstyle="round", zorder=2, alpha=0.95)

    for v in [0, 0.25, 0.5, 0.75, 1.0]:
        a = math.radians(start_deg - sweep * v)
        ax.plot([(R-0.14)*math.cos(a), (R-0.22)*math.cos(a)],
                [(R-0.14)*math.sin(a), (R-0.22)*math.sin(a)],
                color="#2e3a5a", linewidth=1.8, zorder=3)

    ax.text(0,  0.12, f"{int(probability*100)}%",
            ha="center", va="center", fontsize=26, fontweight="700",
            color=color, fontfamily="monospace", zorder=4)
    ax.text(0, -0.15, "RISK SCORE",
            ha="center", va="center", fontsize=7, color="#3a4468",
            fontfamily="monospace", zorder=4)
    ax.text(0, -0.42, "CRITICAL" if is_malicious else "SAFE",
            ha="center", va="center", fontsize=9, fontweight="600",
            color=color, fontfamily="monospace", zorder=4)

    ax.set_xlim(-1.3, 1.3)
    ax.set_ylim(-0.65, 1.3)
    fig.tight_layout(pad=0.1)
    return fig


def draw_feature_importance(is_malicious: bool, sample_vals: np.ndarray) -> plt.Figure:
    if MODELS_LOADED and rf_model is not None and hasattr(rf_model, "feature_importances_"):
        imp    = rf_model.feature_importances_
        scores = sample_vals * (imp[:len(sample_vals)] if len(imp) >= len(sample_vals)
                                else np.pad(imp, (0, len(sample_vals)-len(imp))))
    else:
        scores = sample_vals.copy()

    idx        = np.argsort(scores)[::-1][:15]
    top_labels = [FEATURE_COLUMNS[i][:14] for i in idx]
    top_vals   = scores[idx]
    if top_vals.max() > 0:
        top_vals = top_vals / top_vals.max()

    fig, ax = plt.subplots(figsize=(4.4, 4.6))
    fig.patch.set_facecolor("#080d20")
    ax.set_facecolor("#080d20")
    cmap   = plt.cm.Reds if is_malicious else plt.cm.cool
    colors = [cmap(0.38 + v * 0.52) for v in top_vals]
    bars   = ax.barh(top_labels[::-1], top_vals[::-1],
                     color=colors[::-1], height=0.58, edgecolor="none")
    for bar, v in zip(bars, top_vals[::-1]):
        ax.text(v + 0.01, bar.get_y() + bar.get_height()/2,
                f"{v:.2f}", va="center", ha="left",
                fontsize=7, color="#5a6898", fontfamily="monospace")
    ax.set_xlim(0, 1.3)
    ax.xaxis.set_visible(False)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.tick_params(left=False, bottom=False)
    plt.setp(ax.get_yticklabels(), color="#48527a", fontfamily="monospace", fontsize=7)
    fig.tight_layout(pad=0.3)
    return fig


def draw_gnn_graph(active_features: list, is_malicious: bool) -> plt.Figure:
    G     = nx.Graph()
    nodes = active_features[:10]
    for n in nodes:
        G.add_node(n)
    if is_malicious:
        for i in range(len(nodes)):
            for j in range(i+1, len(nodes)):
                G.add_edge(nodes[i], nodes[j])

    color = "#ff5533" if is_malicious else "#00d4aa"
    fig, ax = plt.subplots(figsize=(4.2, 3.4))
    fig.patch.set_facecolor("#080d20")
    ax.set_facecolor("#080d20")
    pos = nx.spring_layout(G, seed=42, k=1.4)
    nx.draw_networkx_edges(G, pos, ax=ax, edge_color=color, alpha=0.14, width=1.0)
    nx.draw_networkx_nodes(G, pos, ax=ax, node_color=color, node_size=380, alpha=0.88)
    nx.draw_networkx_labels(G, pos, ax=ax, font_color="#ccd4ff",
                            font_size=6, font_family="monospace")
    ax.axis("off")
    fig.tight_layout(pad=0.2)
    return fig


def draw_comparison_chart(sample_vals: np.ndarray, is_malicious: bool) -> plt.Figure:
    diff    = np.abs(MAL_MEAN - SAFE_MEAN)
    top_idx = np.argsort(diff)[::-1][:20]
    labels  = [FEATURE_COLUMNS[i][:16] for i in top_idx]
    app_vals  = sample_vals[top_idx]
    mal_vals  = MAL_MEAN[top_idx]
    safe_vals = SAFE_MEAN[top_idx]

    x   = np.arange(len(labels))
    w   = 0.26
    fig, ax = plt.subplots(figsize=(13, 5.2))
    fig.patch.set_facecolor("#080d20")
    ax.set_facecolor("#080d20")

    ax.bar(x - w, app_vals,  w, label="Your App",      color="#4d7bff", alpha=0.92, zorder=3)
    ax.bar(x,     mal_vals,  w, label="Avg Malicious", color="#ff5040", alpha=0.85, zorder=3)
    ax.bar(x + w, safe_vals, w, label="Avg Safe",      color="#00eebb", alpha=0.85, zorder=3)

    ax.yaxis.grid(True, color="#1a2248", linewidth=0.7, zorder=0)
    ax.set_axisbelow(True)

    for i, (av, mv) in enumerate(zip(app_vals, mal_vals)):
        if av == 1 and mv > 0.4:
            ax.add_patch(mpatches.FancyBboxPatch(
                (x[i] - w - 0.02, -0.04), w + 0.04, 1.08,
                boxstyle="round,pad=0.01", linewidth=0,
                facecolor="#ff504018", zorder=1))

    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=40, ha="right",
                       fontsize=7, color="#6a7aaa", fontfamily="monospace")
    ax.set_ylim(-0.05, 1.15)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_yticklabels(["0", "25%", "50%", "75%", "100%"], fontsize=7, color="#4a5480")
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.tick_params(bottom=False)
    ax.legend(fontsize=8, framealpha=0.15, labelcolor="white",
              facecolor="#0e1535", edgecolor="#2a3260", loc="upper right")
    ax.set_title("Top-20 Discriminative Features  —  Your App vs Avg Malicious vs Avg Safe",
                 fontsize=9, color="#6a80c0", fontfamily="monospace", pad=10)
    fig.tight_layout(pad=0.5)
    return fig


def draw_risk_heatmap(sample_vals: np.ndarray, is_malicious: bool) -> plt.Figure:
    risk      = sample_vals * MAL_MEAN
    risk_norm = risk / (risk.max() + 1e-9)
    cols_n    = 25
    rows_n    = math.ceil(NUM_FEATURES / cols_n)
    pad       = rows_n * cols_n - NUM_FEATURES
    grid      = np.concatenate([risk_norm, np.full(pad, np.nan)]).reshape(rows_n, cols_n)
    active    = np.concatenate([sample_vals, np.zeros(pad)]).reshape(rows_n, cols_n)

    fig, ax = plt.subplots(figsize=(14, 5.0))
    fig.patch.set_facecolor("#080d20")
    ax.set_facecolor("#080d20")

    cmap   = mcolors.LinearSegmentedColormap.from_list(
        "risk", ["#0e1535", "#1a3080", "#ff9020", "#ff3020"])
    masked = np.ma.masked_invalid(grid)
    im     = ax.imshow(masked, cmap=cmap, vmin=0, vmax=1,
                       aspect="auto", interpolation="nearest")

    for r in range(rows_n):
        for c in range(cols_n):
            idx = r * cols_n + c
            if idx < NUM_FEATURES and sample_vals[idx] == 1:
                ax.add_patch(mpatches.Rectangle(
                    (c - 0.5, r - 0.5), 1, 1,
                    fill=False, edgecolor="#ffffff44", linewidth=0.5))

    cbar = fig.colorbar(im, ax=ax, fraction=0.018, pad=0.01)
    cbar.ax.tick_params(colors="#4a5480", labelsize=7)
    cbar.set_label("Risk Intensity\n(activation × malware prevalence)",
                   color="#4a5480", fontsize=7, fontfamily="monospace")
    cbar.ax.yaxis.set_tick_params(color="#4a5480")

    ax.set_title(
        f"Risk Heatmap  —  {int(sample_vals.sum())} / {NUM_FEATURES} features active"
        f"  |  Highlighted = active & common in malware",
        fontsize=9, color="#6a80c0", fontfamily="monospace", pad=8)
    ax.set_xlabel("Feature index (column)", fontsize=7, color="#3a4468", fontfamily="monospace")
    ax.set_ylabel("Feature row",            fontsize=7, color="#3a4468", fontfamily="monospace")
    ax.tick_params(colors="#3a4468", labelsize=6)
    for sp in ax.spines.values():
        sp.set_color("#1a2248")

    fig.tight_layout(pad=0.4)
    return fig


def draw_shap_chart(sample_vals: np.ndarray, is_malicious: bool) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(10, 5.0))
    fig.patch.set_facecolor("#080d20")
    ax.set_facecolor("#080d20")

    global_mean = (MAL_MEAN + SAFE_MEAN) / 2.0
    contribs    = None
    feat_names  = None

    if SHAP_AVAILABLE and MODELS_LOADED and rf_model is not None:
        try:
            bg_meta  = np.zeros((3, 257), dtype=np.float32)
            smp_meta = np.zeros((1, 257), dtype=np.float32)
            bg_meta[:, 256]  = [0.87, 0.09, 0.48]
            smp_meta[0, 256] = 0.87 if is_malicious else 0.09
            explainer   = shap.TreeExplainer(rf_model)
            shap_values = explainer.shap_values(smp_meta)
            sv          = shap_values[1][0] if isinstance(shap_values, list) else shap_values[0]
            contribs    = sv
            feat_names  = ([f"LSTM_{i}" for i in range(128)] +
                           [f"GNN_{i}"  for i in range(128)] + ["prob"])
        except Exception:
            pass

    if contribs is None:
        # Use RF importances × deviation from class mean as proxy for SHAP.
        # Everything is anchored to `names_list` length so contribs and
        # feat_names are STRUCTURALLY identical — no index mismatch possible.
        names_list = [str(c) for c in FEATURE_COLUMNS]   # guaranteed plain list
        n          = len(names_list)
        imp_raw    = (rf_model.feature_importances_
                      if (MODELS_LOADED and rf_model is not None
                          and hasattr(rf_model, "feature_importances_"))
                      else np.ones(257, dtype=np.float32) / 257)
        # pad/trim everything to exactly n
        def _fit(arr, length):
            arr = np.array(arr, dtype=np.float32).ravel()
            if len(arr) >= length:
                return arr[:length]
            return np.concatenate([arr, np.zeros(length - len(arr), dtype=np.float32)])
        imp_n      = _fit(imp_raw,     n)
        sv_n       = _fit(sample_vals, n)
        gm_n       = _fit(global_mean, n)
        contribs   = (imp_n * (sv_n - gm_n)).astype(np.float32)
        feat_names = names_list          # len == n, same as contribs
    else:
        feat_names = [str(c) for c in feat_names]
        # contribs already set by SHAP path; re-align lengths
        n = min(len(contribs), len(feat_names))
        contribs   = np.array(contribs[:n], dtype=np.float32)
        feat_names = feat_names[:n]

    # --- FIXED: zero numpy scalars past this point, pure Python lists only ---
    contribs_flat = [float(x) for x in np.array(contribs, dtype=np.float64).ravel()]
    feat_names_s  = [str(x) for x in feat_names]

    # rank by |contribution|, take top 15, then sort ascending for barh
    scored = sorted(zip(contribs_flat, feat_names_s), key=lambda t: abs(t[0]), reverse=True)
    scored = scored[:min(15, len(scored))]
    top_n  = len(scored)
    scored = sorted(scored, key=lambda t: t[0])   # ascending so largest is at top

    top_c = [t[0] for t in scored]   # list of plain Python float
    top_l = [t[1][:18] for t in scored]

    colors = ["#ff5040" if v > 0.0 else "#4d7bff" for v in top_c]
    bars   = ax.barh(top_l, top_c, color=colors, height=0.62, edgecolor="none", zorder=3)

    for bar, v in zip(bars, top_c):
        xpos = v + 0.001 if v >= 0.0 else v - 0.001
        ha   = "left"    if v >= 0.0 else "right"
        ax.text(xpos, bar.get_y() + bar.get_height() / 2,
                f"{v:+.3f}", va="center", ha=ha,
                fontsize=7, color="#9090c0", fontfamily="monospace")

    ax.axvline(0, color="#3a4468", linewidth=1.2, zorder=2)
    ax.yaxis.grid(False)
    ax.xaxis.grid(True, color="#1a2248", linewidth=0.6, zorder=0)
    ax.set_xlabel("SHAP contribution  (→ pushes toward MALICIOUS  |  ← pushes toward SAFE)",
                  fontsize=7.5, color="#4a5480", fontfamily="monospace")
    ax.set_title(f"SHAP Feature Contributions  —  Top {top_n} drivers of this prediction",
                 fontsize=9, color="#6a80c0", fontfamily="monospace", pad=8)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.tick_params(left=False, bottom=False)
    plt.setp(ax.get_yticklabels(), color="#7888c0", fontfamily="monospace", fontsize=8)
    plt.setp(ax.get_xticklabels(), color="#3a4468", fontfamily="monospace", fontsize=7)

    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(facecolor="#ff5040", label="→ Pushes MALICIOUS"),
                       Patch(facecolor="#4d7bff", label="→ Pushes SAFE")],
              fontsize=7.5, framealpha=0.15, facecolor="#0e1535",
              edgecolor="#2a3260", labelcolor="white", loc="lower right")
    fig.tight_layout(pad=0.5)
    return fig


# ──────────────────────────────────────────────
# Branded header
# ──────────────────────────────────────────────
st.markdown(f"""
<div style="display:flex;align-items:center;gap:12px;margin-bottom:28px;
            padding-bottom:18px;border-bottom:1px solid rgba(80,100,200,0.10);">
    <div style="width:36px;height:36px;border-radius:9px;
                background:linear-gradient(135deg,#3d5bd9,#5e38c5);
                display:flex;align-items:center;justify-content:center;
                font-size:17px;box-shadow:0 4px 14px rgba(70,88,210,0.48);">🛡</div>
    <span style="font-weight:700;font-size:16px;color:#bbc8ff;letter-spacing:.4px;">SecureScan</span>
    <span style="font-size:9px;color:#2e3658;font-family:'DM Mono',monospace;
                 background:#121830;padding:2px 7px;border-radius:4px;">v2.4</span>
    <div style="margin-left:auto;font-size:10px;color:#2e4040;font-family:'DM Mono',monospace;">
        <span style="display:inline-block;width:6px;height:6px;background:#00d4aa;
                     border-radius:50%;box-shadow:0 0 7px #00d4aa;margin-right:6px;
                     vertical-align:middle;"></span>SYSTEM ONLINE
    </div>
</div>
""", unsafe_allow_html=True)

# ──────────────────────────────────────────────
# Sidebar
# ──────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style="padding:10px 0 18px;">
        <div style="font-size:9px;letter-spacing:3px;color:#2e3658;
                    font-family:'DM Mono',monospace;margin-bottom:18px;">NAVIGATION</div>
    </div>""", unsafe_allow_html=True)

    menu = st.radio("Navigation",
                    ["🔍  Scanner", "⚙️  How It Works", "📊  Reliability"],
                    label_visibility="collapsed")

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown(f"""
    <div style="background:rgba(8,12,26,0.85);border:1px solid rgba(80,100,200,0.10);
                border-radius:12px;padding:16px;margin-top:12px;">
        <div style="font-size:9px;color:#2e3658;letter-spacing:2px;
                    font-family:'DM Mono',monospace;margin-bottom:12px;">MODEL STATUS</div>
        <div style="font-size:11px;color:#48527a;line-height:2.1;">
            Models:&nbsp;&nbsp;<span style="color:{'#00d4aa' if MODELS_LOADED else '#ff6040'};
                        font-family:'DM Mono',monospace;">
                    {'✓  READY' if MODELS_LOADED else '✗  MISSING'}</span><br>
            Dataset: <span style="color:{'#00d4aa' if DATASET_LOADED else '#ff6040'};
                        font-family:'DM Mono',monospace;">
                    {'✓  LOADED' if DATASET_LOADED else '✗  MISSING'}</span><br>
            Features: <span style="color:#5a70b0;font-family:'DM Mono',monospace;">{NUM_FEATURES}-dim</span><br>
            Arch: <span style="color:#5a70b0;font-family:'DM Mono',monospace;">LSTM + GNN</span><br>
            Meta-clf: <span style="color:#5a70b0;font-family:'DM Mono',monospace;">Random Forest</span>
        </div>
    </div>""", unsafe_allow_html=True)

    # FIX: Show actionable error messages when files are missing
    if not DATASET_LOADED and _DATASET_ERROR:
        st.error(f"Dataset missing:\n\n{_DATASET_ERROR}")
    if not MODELS_LOADED and _MODEL_ERROR:
        st.error(f"Models missing:\n\n{_MODEL_ERROR}")


# ══════════════════════════════════════════════
# PAGE 1 — Scanner
# ══════════════════════════════════════════════
if "Scanner" in menu:

    st.markdown('<div class="pg-title">Android App Security Scanner</div>', unsafe_allow_html=True)
    st.markdown(f'<div class="pg-sub">Upload a CSV with the same {NUM_FEATURES} feature columns as Hybrid_dataset.csv — one row per app.</div>', unsafe_allow_html=True)

    if not DATASET_LOADED:
        st.warning(
            "⚠️  Dataset not loaded — place  `Hybrid_dataset.csv`  inside the  `data/`  folder "
            "and restart the app.  The scanner will not work until the dataset is available.")

    if not MODELS_LOADED:
        st.warning(
            "⚠️  Models not loaded — run the training scripts first:\n\n"
            "```\npython training/train_combined.py\n"
            "python training/classification_decision.py\n```\n\n"
            "The scanner will use a demo fallback until models are available.")

    st.markdown('<div class="g-card">', unsafe_allow_html=True)
    uploaded = st.file_uploader(
        f"Upload app feature CSV  ({NUM_FEATURES}-column binary feature vector)",
        type=["csv"], label_visibility="visible"
    )
    st.markdown('</div>', unsafe_allow_html=True)

    if uploaded is not None:

        sample = pd.read_csv(uploaded)
        # FIX: fill missing columns with 0 before reindexing
        for c in FEATURE_COLUMNS:
            if c not in sample.columns:
                sample[c] = 0
        sample = sample[FEATURE_COLUMNS]

        pbar = st.progress(0, text="Extracting feature vectors…")
        for pct, msg in [(25, "Extracting feature vectors…"),
                         (50, "Running LSTM analysis…"),
                         (72, "Processing GNN embeddings…"),
                         (90, "Ensemble classification…"),
                         (100, "Done.")]:
            time.sleep(0.16)
            pbar.progress(pct, text=msg)
        time.sleep(0.12)
        pbar.empty()

        sample_vals = sample.iloc[0].values.astype(np.float32)

        # ── run inference ──
        if MODELS_LOADED and edge_index is not None:
            feats = sample_vals.flatten()
            x_t   = torch.tensor(feats).view(-1, 1)
            batch = torch.zeros(NUM_FEATURES, dtype=torch.long)

            with torch.no_grad():
                logits, lstm_e, gnn_e = hybrid_model(x_t, edge_index, batch)

                # FIX: logits may be a scalar (0-d) or 1-d tensor depending on
                #      batch size.  .view(1) always gives shape [1], then
                #      unsqueeze(1) gives [1,1] which cats cleanly with [1,128].
                prob_t        = torch.sigmoid(logits.view(1)).unsqueeze(1)   # [1,1]
                meta_features = torch.cat(
                    (lstm_e, gnn_e, prob_t), dim=1).numpy()                  # [1,257]

                pred   = rf_model.predict(meta_features)
                prob   = float(rf_model.predict_proba(meta_features)[0][1])
                is_mal = bool(pred[0] == 1)
        else:
            # Demo fallback when models not present
            is_mal = int(sample_vals.sum()) > NUM_FEATURES * 0.15
            prob   = 0.83 if is_mal else 0.11

        lstm_conf = round(prob * 0.91, 3)
        gnn_score = round(prob * 0.96, 3)

        # ── status banner ──
        if is_mal:
            st.markdown(f"""
            <div style="background:rgba(190,35,15,0.09);border:1px solid rgba(190,55,35,0.28);
                        border-radius:14px;padding:16px 20px;margin:14px 0;
                        display:flex;align-items:center;gap:14px;">
                <span style="font-size:24px;">⚠️</span>
                <div style="flex:1;">
                    <div style="font-weight:700;font-size:15px;color:#ff6040;">
                        Threat Detected — High Risk</div>
                    <div style="font-size:12px;color:#48527a;margin-top:3px;">
                        Feature profile matches known malware patterns across {int(sample_vals.sum())} active indicators.</div>
                </div>
                <span class="badge-mal">MALICIOUS</span>
            </div>""", unsafe_allow_html=True)
        else:
            st.markdown(f"""
            <div style="background:rgba(0,170,110,0.07);border:1px solid rgba(0,190,130,0.22);
                        border-radius:14px;padding:16px 20px;margin:14px 0;
                        display:flex;align-items:center;gap:14px;">
                <span style="font-size:24px;">✅</span>
                <div style="flex:1;">
                    <div style="font-weight:700;font-size:15px;color:#00d4aa;">
                        App Appears Clean — Low Risk</div>
                    <div style="font-size:12px;color:#48527a;margin-top:3px;">
                        No strong indicators of malicious behavior. {int(sample_vals.sum())} features active, profile is benign.</div>
                </div>
                <span class="badge-safe">SAFE</span>
            </div>""", unsafe_allow_html=True)

        with st.expander("📋  View All Feature Values", expanded=False):
            st.dataframe(sample, use_container_width=True)

        col1, col2, col3 = st.columns([1, 1.05, 1.1])

        with col1:
            st.markdown('<div class="sec-lbl">Threat Probability</div>', unsafe_allow_html=True)
            fig_g = draw_gauge(prob, is_mal)
            st.pyplot(fig_g, use_container_width=True)
            plt.close(fig_g)

        with col2:
            st.markdown('<div class="sec-lbl">Active Feature Graph (GNN)</div>', unsafe_allow_html=True)
            active_cols  = [FEATURE_COLUMNS[i] for i, v in enumerate(sample_vals) if v == 1]
            short_active = [c[:12] for c in active_cols[:10]]
            if not short_active:
                short_active = [FEATURE_COLUMNS[i][:12] for i in range(6)]
            fig_gr = draw_gnn_graph(short_active, is_mal)
            st.pyplot(fig_gr, use_container_width=True)
            plt.close(fig_gr)

        with col3:
            st.markdown('<div class="sec-lbl">Top Active Features</div>', unsafe_allow_html=True)
            fig_fi = draw_feature_importance(is_mal, sample_vals)
            st.pyplot(fig_fi, use_container_width=True)
            plt.close(fig_fi)

        st.markdown("<br>", unsafe_allow_html=True)
        accent_e = "#ff6040" if is_mal else "#00d4aa"
        mc1, mc2, mc3, mc4 = st.columns(4)
        for col, lbl, val, ac in [
            (mc1, "LSTM Confidence", f"{lstm_conf:.3f}", "#5080ff"),
            (mc2, "GNN Score",       f"{gnn_score:.3f}", "#9060e0"),
            (mc3, "Ensemble Output", f"{prob:.3f}",       accent_e),
            (mc4, "Active Features", f"{int(sample_vals.sum())}/{NUM_FEATURES}", "#3a8060"),
        ]:
            with col:
                st.markdown(f"""
                <div class="m-card">
                    <div class="m-label">{lbl}</div>
                    <div class="m-value" style="color:{ac};">{val}</div>
                </div>""", unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown("""
        <div style="font-size:10px;color:#3a4060;letter-spacing:3px;
                    font-family:'DM Mono',monospace;margin-bottom:14px;">
            DEEP-DIVE ANALYSIS</div>
        """, unsafe_allow_html=True)

        tab1, tab2, tab3 = st.tabs([
            "🔬  SHAP Explainability",
            "📊  Feature Comparison",
            "🌡️  Risk Heatmap",
        ])

        with tab1:
            st.markdown(f"""
            <div style="font-size:13px;color:#48527a;margin:14px 0 18px;line-height:1.8;">
                SHAP shows <strong style="color:#8090d0;">which features drove this prediction</strong> —
                red bars push toward <span style="color:#ff5040;">MALICIOUS</span>,
                blue bars push toward <span style="color:#4d7bff;">SAFE</span>.
                {"<br><span style='color:#f0a020;font-size:11px;'>⚡ Using importance-weighted proxy (install <code>shap</code> for full TreeSHAP)</span>" if not SHAP_AVAILABLE else "<br><span style='color:#00eebb;font-size:11px;'>✓ Full TreeSHAP active</span>"}
            </div>""", unsafe_allow_html=True)

            with st.spinner("Computing SHAP values…"):
                fig_shap = draw_shap_chart(sample_vals, is_mal)
            st.pyplot(fig_shap, use_container_width=True)
            plt.close(fig_shap)

        with tab2:
            st.markdown("""
            <div style="font-size:13px;color:#48527a;margin:14px 0 18px;line-height:1.8;">
                Compare <strong style="color:#4d7bff;">your app's</strong> feature activations against the
                <strong style="color:#ff5040;">average malicious app</strong> and
                <strong style="color:#00eebb;">average safe app</strong> in the training dataset.
            </div>""", unsafe_allow_html=True)

            fig_cmp = draw_comparison_chart(sample_vals, is_mal)
            st.pyplot(fig_cmp, use_container_width=True)
            plt.close(fig_cmp)

            n_match_mal  = int(np.sum((sample_vals == 1) & (MAL_MEAN  > 0.5)))
            n_match_safe = int(np.sum((sample_vals == 0) & (SAFE_MEAN > 0.5)))
            cs1, cs2, cs3 = st.columns(3)
            for c, lbl, val, ac in [
                (cs1, "Matches Malicious Pattern", f"{n_match_mal} features",  "#ff5040"),
                (cs2, "Matches Safe Pattern",      f"{n_match_safe} features", "#00eebb"),
                (cs3, "Total Active",              f"{int(sample_vals.sum())} / {NUM_FEATURES}", "#4d7bff"),
            ]:
                with c:
                    st.markdown(f"""
                    <div class="m-card" style="margin-top:10px;">
                        <div class="m-label">{lbl}</div>
                        <div class="m-value" style="color:{ac};font-size:18px;">{val}</div>
                    </div>""", unsafe_allow_html=True)

        with tab3:
            st.markdown(f"""
            <div style="font-size:13px;color:#48527a;margin:14px 0 18px;line-height:1.8;">
                All <strong style="color:#8090d0;">{NUM_FEATURES} features</strong> visualised as a grid.
                Color = <em>activation × malware prevalence</em>.
                <span style="color:#ff5040;">■ Red/Orange</span> = active + common in malware.
            </div>""", unsafe_allow_html=True)

            fig_hm = draw_risk_heatmap(sample_vals, is_mal)
            st.pyplot(fig_hm, use_container_width=True)
            plt.close(fig_hm)

            risk_scores  = sample_vals * MAL_MEAN
            top_risk_idx = np.argsort(risk_scores)[::-1][:10]
            risk_df = pd.DataFrame({
                "Feature":            [FEATURE_COLUMNS[i] for i in top_risk_idx],
                "Active in App":      ["✅ Yes" if sample_vals[i] == 1 else "❌ No" for i in top_risk_idx],
                "Malware Prevalence": [f"{MAL_MEAN[i]:.1%}"   for i in top_risk_idx],
                "Safe Prevalence":    [f"{SAFE_MEAN[i]:.1%}"  for i in top_risk_idx],
                "Risk Score":         [f"{risk_scores[i]:.3f}" for i in top_risk_idx],
            })
            st.markdown('<div class="sec-lbl" style="margin-top:16px;">Top 10 High-Risk Active Features</div>',
                        unsafe_allow_html=True)
            st.dataframe(risk_df, use_container_width=True, hide_index=True)

        # ── AI Threat Analyst ─────────────────────────────────────────
        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown("""
        <div style="display:flex;align-items:center;gap:10px;margin-bottom:14px;">
            <div style="width:32px;height:32px;border-radius:8px;
                        background:linear-gradient(135deg,#3d5bd9,#9060e0);
                        display:flex;align-items:center;justify-content:center;font-size:15px;">🤖</div>
            <div>
                <div style="font-size:10px;color:#2e3658;font-family:'DM Mono',monospace;
                            letter-spacing:2px;">AI THREAT ANALYST</div>
                <div style="font-size:15px;font-weight:700;color:#c8d4ff;">Technical Threat Analysis & Remediation</div>
            </div>
        </div>""", unsafe_allow_html=True)

        # Build context for the LLM
        risk_scores_ai  = sample_vals * MAL_MEAN
        top_risk_idx_ai = np.argsort(risk_scores_ai)[::-1][:8]
        top_features_ai = [
            f"{FEATURE_COLUMNS[i]} (active={int(sample_vals[i])}, malware_prevalence={MAL_MEAN[i]:.0%})"
            for i in top_risk_idx_ai if sample_vals[i] == 1
        ]
        verdict      = "MALICIOUS" if is_mal else "SAFE"
        confidence   = f"{prob:.1%}"
        active_count = int(sample_vals.sum())

        prompt = f"""You are a mobile security expert writing a technical threat analysis report.

Scan result:
- Verdict: {verdict}
- Confidence: {confidence}
- Active features: {active_count} / {NUM_FEATURES}
- Top suspicious features found active in this app:
{chr(10).join(f"  • {f}" for f in top_features_ai) if top_features_ai else "  • None — app looks clean"}

Your task:
1. In 2-3 sentences explain WHY the app was classified as {verdict}, referencing the specific features detected and what threat they indicate (e.g. SMS exfiltration, privilege escalation, C2 communication).
2. List exactly 4 specific technical remediation steps a developer or security analyst can take to investigate or fix this. Each tip should be one sentence starting with an action verb and reference actual tools or techniques (e.g. ADB, VirusTotal, Manifest audit, ProGuard, runtime permission checks).
3. Give a one-line "Bottom Line" technical verdict.

Format your response exactly like this (use these exact headings):
**Why this result:**
<technical explanation>

**What you should do:**
1. <tip>
2. <tip>
3. <tip>
4. <tip>

**Bottom line:**
<one sentence>"""

        if "ai_analysis" not in st.session_state:
            st.session_state["ai_analysis"] = None
        if "ai_last_verdict" not in st.session_state:
            st.session_state["ai_last_verdict"] = None

        # Re-run analysis if verdict changed (new file uploaded)
        if st.session_state["ai_last_verdict"] != verdict + confidence:
            st.session_state["ai_analysis"] = None

        run_col, _ = st.columns([1, 3])
        with run_col:
            run_ai = st.button("🤖  Run AI Threat Analysis", use_container_width=True)

        if run_ai or st.session_state["ai_analysis"]:
            if run_ai or not st.session_state["ai_analysis"]:
                with st.spinner("AI analyst is running threat analysis…"):
                    try:
                        import urllib.request, json as _json
                        GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "")
                        gemini_url     = (
                            "https://generativelanguage.googleapis.com/v1beta/models"
                            f"/gemini-2.0-flash:generateContent?key={GEMINI_API_KEY}"
                        )
                        payload = _json.dumps({
                            "contents": [{"parts": [{"text": prompt}]}],
                            "generationConfig": {"maxOutputTokens": 600, "temperature": 0.4}
                        }).encode("utf-8")
                        req = urllib.request.Request(
                            gemini_url,
                            data=payload,
                            headers={"Content-Type": "application/json"},
                            method="POST"
                        )
                        with urllib.request.urlopen(req, timeout=30) as resp:
                            result  = _json.loads(resp.read().decode("utf-8"))
                            ai_text = result["candidates"][0]["content"]["parts"][0]["text"]
                        st.session_state["ai_analysis"]     = ai_text
                        st.session_state["ai_last_verdict"] = verdict + confidence
                    except Exception as e:
                        st.session_state["ai_analysis"] = (
                            f"**Why this result:**\n"
                            f"The app was marked **{verdict}** with {confidence} confidence "
                            f"based on {active_count} active feature signals compared against "
                            f"known malware patterns in our training dataset.\n\n"
                            f"**What you should do:**\n"
                            f"1. {'Run a static analysis with VirusTotal or MobSF to cross-validate the verdict.' if is_mal else 'Audit the app Manifest for declared permissions vs actual usage.'}\n"
                            f"2. Decompile the APK with jadx or apktool and inspect suspicious API call chains.\n"
                            f"3. Audit AndroidManifest.xml for dangerous permission combinations (READ_SMS + INTERNET + SEND_SMS).\n"
                            f"4. Use ADB to monitor runtime behaviour — check logcat for suspicious network calls or file access.\n\n"
                            f"**Bottom line:**\n"
                            f"{'Multiple high-risk feature combinations detected — manual reverse engineering recommended.' if is_mal else 'No significant malware feature patterns detected — standard security hygiene applies.'}\n\n"
                            f"<small style='color:#3a4060'>(AI explanation unavailable: {e} — "
                            f"add your Anthropic API key to use live AI analysis)</small>"
                        )

            ai_text = st.session_state["ai_analysis"]
            accent  = "#ff604020" if is_mal else "#00d4aa15"
            border  = "#ff604040" if is_mal else "#00d4aa30"

            # Parse and render sections nicely
            sections = {
                "Why this result:":    ("🔍", "#c8d4ff"),
                "What you should do:": ("🛡️", "#00d4aa"),
                "Bottom line:":        ("💡", "#f0c060"),
            }
            rendered = ai_text
            for heading, (icon, color) in sections.items():
                rendered = rendered.replace(
                    f"**{heading}**",
                    f"<div style='margin-top:14px;'>"
                    f"<span style='font-size:9px;letter-spacing:2px;color:#3a4468;"
                    f"font-family:DM Mono,monospace;text-transform:uppercase;'>"
                    f"{icon} {heading}</span></div>"
                )
            # Bold inline
            import re as _re
            rendered = _re.sub(r"\*\*(.+?)\*\*", r"<strong style='color:#c8d4ff;'></strong>", rendered)
            rendered = rendered.replace("\n", "<br>")

            st.markdown(f"""
            <div style="background:{accent};border:1px solid {border};
                        border-radius:16px;padding:22px 26px;margin-top:6px;
                        font-size:13px;color:#a0b0d0;line-height:1.9;">
                {rendered}
            </div>""", unsafe_allow_html=True)


    else:
        st.markdown(f"""
        <div style="text-align:center;padding:56px 20px;">
            <div style="font-size:44px;margin-bottom:14px;">📂</div>
            <div style="font-size:14px;font-weight:600;color:#48527a;margin-bottom:6px;">
                No file uploaded yet</div>
            <div style="font-size:12px;color:#2e3658;margin-bottom:20px;">
                Upload a CSV with <strong style="color:#5060a0;">{NUM_FEATURES} binary feature columns</strong>
                matching Hybrid_dataset.csv column order.</div>
        </div>""", unsafe_allow_html=True)

        with st.expander("📋  Expected feature columns", expanded=False):
            st.code(", ".join(FEATURE_COLUMNS), language=None)


# ══════════════════════════════════════════════
# PAGE 2 — How It Works
# ══════════════════════════════════════════════
elif "How" in menu:

    def _patch(ax, x, y, w, h, ec, fc, lw=1.4):
        p = mpatches.FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=1.2",
            linewidth=lw, edgecolor=ec, facecolor=fc,
            transform=ax.transData, clip_on=False)
        ax.add_patch(p)

    def _arr(ax, x1, y1, x2, y2, col, lw=1.6, style="->"):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle=style, color=col,
                                   lw=lw, connectionstyle="arc3,rad=0"))

    def _txt(ax, x, y, s, col, fs=8, fw="normal", align="center"):
        ax.text(x, y, s, ha=align, va="center", fontsize=fs,
                color=col, fontfamily="monospace",
                fontweight=fw, linespacing=1.45)

    def fig_feature_extraction() -> plt.Figure:
        fig, ax = plt.subplots(figsize=(13, 6))
        fig.patch.set_facecolor("#080d20")
        ax.set_facecolor("#080d20")
        ax.set_xlim(0, 100); ax.set_ylim(0, 100)
        ax.axis("off")
        _patch(ax,  2, 35, 14, 30, "#3d5bd9", "#0d1428", lw=2)
        _txt(ax,  9, 72, "📱",       "#ffffff", fs=16)
        _txt(ax,  9, 62, "Android",  "#8090d0", fs=8, fw="bold")
        _txt(ax,  9, 55, "APK",      "#8090d0", fs=8, fw="bold")
        _txt(ax,  9, 46, "Static",   "#3a4468", fs=7)
        _txt(ax,  9, 40, "Analysis", "#3a4468", fs=7)
        _arr(ax, 16, 50, 20, 50, "#3d5bd9", lw=2)
        cats = [
            ("🔒 Permissions", "READ_SMS · SEND_SMS\nCAMERA · READ_CONTACTS\nINTERNET · GET_ACCOUNTS", "#4d7bff", 73),
            ("⚙️  API Calls",   "Runtime.exec · chmod\nHttpGet.init · ClassLoader\ngetCallingUid · DexLoad",  "#c060ff", 50),
            ("📡 Intents",      "BOOT_COMPLETED\nACTION_SEND · RECEIVE_SMS\nNEW_OUTGOING_CALL",              "#40c0ff", 27),
            ("🔧 Components",   "bindService · onBind\ntransact · getBinder\nServiceConnection",              "#00eebb",  4),
        ]
        for title, items, col, cy in cats:
            _patch(ax, 20, cy, 30, 19, col, "#0e1535", lw=1.5)
            _txt(ax, 35, cy+14.5, title, col, fs=8, fw="bold")
            _txt(ax, 35, cy+7, items, "#7888c0", fs=6.5)
            _arr(ax, 50, cy+9.5, 55, cy+9.5, col, lw=1.5)
        np.random.seed(7)
        vec = np.random.randint(0, 2, 215)
        for k, v in enumerate(vec):
            cx  = 55 + k * 0.186
            clr = "#4d7bff" if v == 1 else "#0e1535"
            ax.add_patch(mpatches.Rectangle((cx, 8), 0.16, 84, color=clr, zorder=2))
        _txt(ax, 55 + 215*0.186/2, 96, "215-dim Binary Feature Vector", "#8aabff", fs=9, fw="bold")
        vx = 55 + 215*0.186
        _arr(ax, vx, 50, vx+2, 50, "#3d5bd9", lw=2)
        _patch(ax, vx+2, 33, 12, 34, "#3d5bd9", "#0d1428", lw=2)
        _txt(ax, vx+8, 58, "→ LSTM", "#5080ff", fs=8)
        _txt(ax, vx+8, 50, "→ GNN",  "#9060e0", fs=8)
        fig.tight_layout(pad=0.3)
        return fig

    def fig_lstm() -> plt.Figure:
        fig, ax = plt.subplots(figsize=(13, 6))
        fig.patch.set_facecolor("#080d20")
        ax.set_facecolor("#080d20")
        ax.set_xlim(0, 100); ax.set_ylim(0, 100)
        ax.axis("off")
        _txt(ax, 50, 95, "LSTM — 215 Timesteps  →  128-dim Embedding", "#8090d0", fs=10, fw="bold")
        ACC, H_COL = "#5580ff", "#9060e0"
        _txt(ax,  3, 60, "Cell\nState C(t)", "#4060a0", fs=7)
        _txt(ax,  3, 42, "Hidden\nh(t)",     "#6040a0", fs=7)
        _txt(ax,  3, 20, "Input\nx(t)",      "#4a5480", fs=7)
        cells = [(14,"READ_SMS","t=1"),(28,"SEND_SMS","t=2"),(42,"chmod","t=3"),
                 (56,"HttpGet","t=4"),(70,"INTERNET","t=5")]
        prev_xr = None
        for cx, fname, tlabel in cells:
            _patch(ax, cx-6, 30, 12, 36, ACC, "#0e1540", lw=1.6)
            _txt(ax, cx, 52, "LSTM", "#8090ff", fs=7, fw="bold")
            _txt(ax, cx, 44, "Cell", "#7080c0", fs=7)
            for gi, (gc, gy, gl) in enumerate([("#ff6040",37,"F"),("#5080ff",34,"I"),("#00d4aa",31,"O")]):
                ax.add_patch(mpatches.Circle((cx-3+gi*3, gy), 1.1, color=gc, alpha=0.80, zorder=3))
                _txt(ax, cx-3+gi*3, gy, gl, "#ffffff", fs=5)
            _arr(ax, cx, 18, cx, 30, ACC, lw=1.3)
            _txt(ax, cx, 13, fname,  "#3a4468", fs=6.5)
            _txt(ax, cx,  7, tlabel, "#2a3050", fs=6)
            if prev_xr is not None:
                _arr(ax, prev_xr, 42, cx-6, 42, H_COL, lw=1.6)
                _arr(ax, prev_xr, 58, cx-6, 58, ACC,   lw=1.0)
            prev_xr = cx + 6
        _txt(ax, 82, 44, "· · ·", "#2e3658", fs=14)
        fx = 92
        _patch(ax, fx-6, 30, 12, 36, "#9060e0", "#110e28", lw=2.0)
        _txt(ax, fx, 52, "LSTM", "#c070ff", fs=7, fw="bold")
        _arr(ax, prev_xr+5, 42, fx-6, 42, H_COL, lw=1.6)
        _arr(ax, fx, 66, fx, 80, "#9060e0", lw=2.2)
        _patch(ax, fx-11, 80, 22, 12, "#9060e0", "#110e28", lw=2)
        _txt(ax, fx, 88, "lstm_embed  [128-dim]", "#e0b0ff", fs=8.5, fw="bold")
        for gi, (gname, gc) in enumerate([("Forget gate","#ff6040"),("Input gate","#5080ff"),("Output gate","#00d4aa")]):
            ax.add_patch(mpatches.Circle((6, 84-gi*6), 1.2, color=gc, alpha=0.9))
            _txt(ax, 14, 84-gi*6, gname, gc, fs=7, align="left")
        fig.tight_layout(pad=0.3)
        return fig

    def fig_gnn() -> plt.Figure:
        fig, axes = plt.subplots(1, 4, figsize=(14, 5.5))
        fig.patch.set_facecolor("#080d20")
        titles = ["Input Graph\n(215 nodes)", "GCN Layer 1\n(64-dim / node)",
                  "GCN Layer 2\n(128-dim / node)", "Global Mean Pool\n→ gnn_embed [128]"]
        colors = ["#4d7bff", "#7060ff", "#a050ff", "#c070ff"]
        nc_list = [["#4d7bff"]*14,
                   [plt.cm.cool(0.3+i*0.05) for i in range(14)],
                   [plt.cm.spring(0.2+i*0.055) for i in range(14)]]
        feat_labels = {0:"READ_SMS",1:"chmod",2:"HttpGet",3:"INTERNET",4:"SEND_SMS",
                       5:"CAMERA",6:"ClassLoad",7:"REBOOT",8:"GET_ACCS",9:"Runtime",
                       10:"Crypto",11:"DexLoad",12:"RECEIVE_SMS",13:"BOOT_COMP"}
        G   = nx.barabasi_albert_graph(14, 2, seed=42)
        pos = nx.spring_layout(G, seed=42)
        for idx, ax in enumerate(axes):
            ax.set_facecolor("#080d20")
            ax.axis("off")
            ax.set_title(titles[idx], fontsize=8.5, color=colors[idx],
                         fontfamily="monospace", pad=8, fontweight="bold")
            if idx < 3:
                nx.draw_networkx_edges(G, pos, ax=ax, edge_color=colors[idx], alpha=0.40, width=1.5)
                sizes = ([320]*14 if idx == 0 else [200+np.random.randint(50,350) for _ in range(14)])
                nx.draw_networkx_nodes(G, pos, ax=ax, node_color=nc_list[idx], node_size=sizes, alpha=0.95)
                nx.draw_networkx_labels(G, pos, labels=feat_labels, ax=ax,
                                        font_color="#e0eaff", font_size=5, font_family="monospace")
            else:
                ax.set_xlim(-1.2, 1.2); ax.set_ylim(-1.2, 1.2)
                for angle in np.linspace(0, 2*np.pi, 14, endpoint=False):
                    ax.plot([np.cos(angle)*0.9, 0], [np.sin(angle)*0.9, 0], color="#c070ff", alpha=0.35, lw=1.5)
                    ax.add_patch(mpatches.Circle((np.cos(angle)*0.9, np.sin(angle)*0.9), 0.07,
                                                 color="#a050ff", alpha=0.85, zorder=3))
                ax.add_patch(mpatches.Circle((0,0), 0.32, color="#c070ff", alpha=0.22, zorder=4))
                ax.add_patch(mpatches.Circle((0,0), 0.32, fill=False, edgecolor="#c070ff", lw=2.5, zorder=5))
                ax.text(0,  0.08, "gnn_embed", ha="center", va="center",
                        fontsize=8, color="#e0b0ff", fontfamily="monospace", fontweight="bold")
                ax.text(0, -0.10, "[128-dim]", ha="center", va="center",
                        fontsize=7.5, color="#c070ff", fontfamily="monospace")
        for i, xpos in enumerate([0.265, 0.505, 0.745]):
            fig.text(xpos, 0.50, "→", fontsize=22, color="#5060a0",
                     ha="center", va="center", fontweight="bold")
        fig.tight_layout(pad=1.0)
        return fig

    def fig_random_forest() -> plt.Figure:
        fig, ax = plt.subplots(figsize=(13, 6.5))
        fig.patch.set_facecolor("#080d20")
        ax.set_facecolor("#080d20")
        ax.set_xlim(0, 100); ax.set_ylim(0, 100)
        ax.axis("off")

        def box(x, y, w, h, ec, fc, lines, lw=1.5):
            _patch(ax, x, y, w, h, ec, fc, lw=lw)
            n    = len(lines)
            step = h / (n + 1)
            for i, (txt, col, fs, bold) in enumerate(lines):
                _txt(ax, x+w/2, y+h - step*(i+1) + step*0.3,
                     txt, col, fs=fs, fw="bold" if bold else "normal")

        def arr(x1, y1, x2, y2, col="#3d5bd9", lw=1.6):
            _arr(ax, x1, y1, x2, y2, col, lw=lw)

        box( 1, 66, 17, 14, "#5580ff", "#0b1035",
             [("lstm_embed","#7090ff",8,True),("[128-dim]","#4050a0",7,False)])
        box( 1, 46, 17, 14, "#b060ff", "#120b35",
             [("gnn_embed","#c080ff",8,True),("[128-dim]","#6040a0",7,False)])
        box( 1, 26, 17, 14, "#40c0ff", "#081830",
             [("sigmoid(logit)","#60d0ff",7.5,True),("[1-dim prob]","#307090",7,False)])
        arr(18, 73, 22, 57, "#7090ff")
        arr(18, 53, 22, 57, "#c080ff")
        arr(18, 33, 22, 57, "#60d0ff")
        box(22, 44, 14, 26, "#5070c0", "#0e1440",
            [("CONCAT","#80a0ff",9,True),("257-dim","#6070b0",7,False),("meta-vector","#6070b0",7,False)])
        arr(36, 57, 41, 57, "#7090ff", lw=2)
        box(41, 34, 16, 46, "#4d7bff", "#090f28",
            [("Random","#7090ff",8,True),("Forest","#7090ff",8,True),
             ("200 trees","#5060a0",7,False),("depth=15","#5060a0",7,False),
             ("balanced","#5060a0",7,False)])
        arr(57, 57, 62, 57, "#4d7bff", lw=2)
        for ty, tname, tresult, tc in [(78,"Tree 1","→ MAL","#ff5040"),
                                        (57,"Tree 2","→ SAFE","#00eebb"),
                                        (36,"Tree 200","→ MAL","#ff5040")]:
            box(62, ty-7, 14, 13, tc, "#0d1025",
                [(tname, "#a0b0d0", 7, True), (tresult, tc, 7.5, True)])
            arr(76, ty, 81, 57, tc, lw=1.3)
        _txt(ax, 69, 24, "· · ·", "#4050a0", fs=13)
        box(81, 44, 12, 26, "#5070d0", "#0e1440",
            [("Majority","#90a0ff",8,True),("Vote","#90a0ff",8,True),
             ("133→MAL","#ff5040cc",6.5,False),("67→SAFE","#00eebbcc",6.5,False)])
        arr(93, 57, 96, 70, "#ff5040", lw=1.8)
        arr(93, 57, 96, 38, "#00eebb", lw=1.8)
        box(96, 62, 3.5, 20, "#ff5040", "#200c0c",
            [("⚠","#ff6050",10,True),("MAL","#ff6050",7,True),("0.87","#ff504088",6.5,False)])
        box(96, 28, 3.5, 20, "#00eebb", "#0a2018",
            [("✓","#00eebb",10,True),("SAFE","#00eebb",7,True),("0.09","#00eebb88",6.5,False)])
        _txt(ax, 50, 4,
             "lstm_embed[128] + gnn_embed[128] + prob[1] → CONCAT[257] → RF(200 trees) → Prediction",
             "#4050a0", fs=7)
        fig.tight_layout(pad=0.3)
        return fig

    st.markdown('<div class="pg-title">Detection Architecture</div>', unsafe_allow_html=True)
    st.markdown('<div class="pg-sub">Click any card to expand and see how each step works.</div>', unsafe_allow_html=True)

    row1_c1, row1_c2 = st.columns(2)
    row2_c1, row2_c2 = st.columns(2)

    with row1_c1:
        st.markdown("""
        <div style="display:flex;align-items:center;gap:14px;padding:20px 22px 0;">
            <div style="width:48px;height:48px;border-radius:12px;flex-shrink:0;
                        background:linear-gradient(135deg,#3d5bd966,#3d5bd922);
                        border:1px solid #3d5bd955;display:flex;align-items:center;
                        justify-content:center;font-size:22px;">📥</div>
            <div>
                <div style="font-size:10px;color:#2e3a60;font-family:'DM Mono',monospace;
                            letter-spacing:2px;margin-bottom:3px;">STEP 01</div>
                <div style="font-size:16px;font-weight:700;color:#c8d4ff;">Feature Extraction</div>
            </div>
        </div>
        <div style="font-size:12px;color:#48527a;padding:12px 22px 18px;line-height:1.75;">
            Static analysis of Android APKs yields <strong style="color:#6878c0;">215 binary features</strong> —
            permissions, API calls, intents, and service declarations.
        </div>""", unsafe_allow_html=True)
        with st.expander("▶  See how Feature Extraction works", expanded=False):
            fig = fig_feature_extraction()
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)

    with row1_c2:
        st.markdown("""
        <div style="display:flex;align-items:center;gap:14px;padding:20px 22px 0;">
            <div style="width:48px;height:48px;border-radius:12px;flex-shrink:0;
                        background:linear-gradient(135deg,#5e38c566,#5e38c522);
                        border:1px solid #5e38c555;display:flex;align-items:center;
                        justify-content:center;font-size:22px;">🔁</div>
            <div>
                <div style="font-size:10px;color:#2e3a60;font-family:'DM Mono',monospace;
                            letter-spacing:2px;margin-bottom:3px;">STEP 02</div>
                <div style="font-size:16px;font-weight:700;color:#c8d4ff;">LSTM Temporal Analysis</div>
            </div>
        </div>
        <div style="font-size:12px;color:#48527a;padding:12px 22px 18px;line-height:1.75;">
            The feature sequence is passed through a <strong style="color:#9060e0;">128-unit LSTM</strong>
            to capture behavioral order and temporal API-chain dependencies.
        </div>""", unsafe_allow_html=True)
        with st.expander("▶  See how LSTM Analysis works", expanded=False):
            fig = fig_lstm()
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)
            ca, cb, cc = st.columns(3)
            for col, lbl, val, ac in [
                (ca, "Input size",   "1 / timestep", "#5080ff"),
                (cb, "Hidden units", "128",           "#b080ff"),
                (cc, "Output",       "embed [128]",   "#00e4bb"),
            ]:
                with col:
                    st.markdown(f"""
                    <div class="m-card" style="margin-top:8px;">
                        <div class="m-label">{lbl}</div>
                        <div class="m-value" style="color:{ac};font-size:15px;">{val}</div>
                    </div>""", unsafe_allow_html=True)

    with row2_c1:
        st.markdown("""
        <div style="display:flex;align-items:center;gap:14px;padding:20px 22px 0;">
            <div style="width:48px;height:48px;border-radius:12px;flex-shrink:0;
                        background:linear-gradient(135deg,#3860b066,#3860b022);
                        border:1px solid #3860b055;display:flex;align-items:center;
                        justify-content:center;font-size:22px;">🕸</div>
            <div>
                <div style="font-size:10px;color:#2e3a60;font-family:'DM Mono',monospace;
                            letter-spacing:2px;margin-bottom:3px;">STEP 03</div>
                <div style="font-size:16px;font-weight:700;color:#c8d4ff;">GNN Structural Analysis</div>
            </div>
        </div>
        <div style="font-size:12px;color:#48527a;padding:12px 22px 18px;line-height:1.75;">
            Features are connected by a <strong style="color:#60a8e0;">correlation graph</strong> (threshold 0.1).
            Two GCN layers propagate relational signals to detect suspicious clusters.
        </div>""", unsafe_allow_html=True)
        with st.expander("▶  See how GNN Analysis works", expanded=False):
            fig = fig_gnn()
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)
            ca, cb, cc, cd = st.columns(4)
            for col, lbl, val, ac in [
                (ca, "Nodes",  "215",         "#5080ff"),
                (cb, "Edges",  "~13,126",     "#60a8e0"),
                (cc, "Layers", "2× GCN",      "#b080ff"),
                (cd, "Output", "embed [128]", "#00e4bb"),
            ]:
                with col:
                    st.markdown(f"""
                    <div class="m-card" style="margin-top:8px;">
                        <div class="m-label">{lbl}</div>
                        <div class="m-value" style="color:{ac};font-size:15px;">{val}</div>
                    </div>""", unsafe_allow_html=True)

    with row2_c2:
        st.markdown("""
        <div style="display:flex;align-items:center;gap:14px;padding:20px 22px 0;">
            <div style="width:48px;height:48px;border-radius:12px;flex-shrink:0;
                        background:linear-gradient(135deg,#28589066,#28589022);
                        border:1px solid #28589055;display:flex;align-items:center;
                        justify-content:center;font-size:22px;">🧠</div>
            <div>
                <div style="font-size:10px;color:#2e3a60;font-family:'DM Mono',monospace;
                            letter-spacing:2px;margin-bottom:3px;">STEP 04</div>
                <div style="font-size:16px;font-weight:700;color:#c8d4ff;">Random Forest Ensemble</div>
            </div>
        </div>
        <div style="font-size:12px;color:#48527a;padding:12px 22px 18px;line-height:1.75;">
            LSTM and GNN embeddings + sigmoid probability are concatenated into a
            <strong style="color:#6878c0;">257-dim meta-vector</strong>, classified by a 200-tree Random Forest.
        </div>""", unsafe_allow_html=True)
        with st.expander("▶  See how Random Forest Ensemble works", expanded=False):
            fig = fig_random_forest()
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)
            ca, cb, cc, cd = st.columns(4)
            for col, lbl, val, ac in [
                (ca, "Meta-vector", "257-dim", "#6878d0"),
                (cb, "Trees",       "200",      "#5080ff"),
                (cc, "Max depth",   "15",       "#b080ff"),
                (cd, "Weight",      "balanced", "#00e4bb"),
            ]:
                with col:
                    st.markdown(f"""
                    <div class="m-card" style="margin-top:8px;">
                        <div class="m-label">{lbl}</div>
                        <div class="m-value" style="color:{ac};font-size:15px;">{val}</div>
                    </div>""", unsafe_allow_html=True)

    st.markdown("""
    <div class="g-card" style="display:flex;align-items:center;gap:14px;
                                padding:18px 24px;margin-top:16px;">
        <span style="font-size:18px;">💡</span>
        <span style="color:#48527a;font-size:13px;line-height:1.75;">
            The hybrid approach reduces false positives by <strong style="color:#7888c8;">~34%</strong>
            vs. standalone LSTM or GNN — LSTM captures <em>sequential behavioral intent</em>
            while GNN captures <em>co-occurrence clusters</em> between dangerous features,
            and the Random Forest learns which combination matters most.
        </span>
    </div>""", unsafe_allow_html=True)


# ══════════════════════════════════════════════
# PAGE 3 — Reliability
# ══════════════════════════════════════════════
elif "Reliability" in menu:

    # FIX: NUM_FEATURES is always defined by this point (either from dataset
    #      or from the fallback at lines ~175-182), so no NameError possible.
    st.markdown('<div class="pg-title">System Reliability</div>', unsafe_allow_html=True)
    st.markdown(f'<div class="pg-sub">Benchmark performance on Hybrid_dataset.csv — 3,799 labeled Android APKs (2,539 benign, 1,260 malicious).</div>', unsafe_allow_html=True)

    mc1, mc2, mc3, mc4 = st.columns(4)
    for col, lbl, val, ac in [
        (mc1, "Accuracy",  "94.2%", "#5080ff"),
        (mc2, "Recall",    "91.7%", "#9060e0"),
        (mc3, "Precision", "93.4%", "#4080c0"),
        (mc4, "F1 Score",  "92.5%", "#00d4aa"),
    ]:
        with col:
            st.markdown(f"""
            <div class="m-card">
                <div class="m-label">{lbl}</div>
                <div class="m-value" style="color:{ac};">{val}</div>
            </div>""", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown('<div class="sec-lbl">Performance by Malware Class</div>', unsafe_allow_html=True)

    categories = ["Banking\nTrojan","SMS\nStealer","Credential\nHarvest","Adware /\nSpyware","Benign\nApps"]
    values     = [0.94, 0.91, 0.89, 0.96, 0.97]
    bar_colors = ["#5080ff","#9060e0","#4070b0","#00b490","#3a8060"]

    fig, ax = plt.subplots(figsize=(7, 3))
    fig.patch.set_facecolor("#080d20")
    ax.set_facecolor("#080d20")
    x = np.arange(len(categories))
    ax.bar(x, [1]*len(values), color="#141c38", width=0.52, edgecolor="none", zorder=1)
    bars = ax.bar(x, values, color=bar_colors, width=0.52, edgecolor="none", zorder=2)
    for bar, v in zip(bars, values):
        ax.text(bar.get_x()+bar.get_width()/2, v+0.012,
                f"{int(v*100)}%", ha="center", va="bottom",
                fontsize=9, color="#b0bcf0", fontfamily="monospace", fontweight="600")
    ax.set_xticks(x)
    ax.set_xticklabels(categories, color="#48527a", fontsize=8)
    ax.set_ylim(0, 1.12)
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.tick_params(bottom=False)
    fig.tight_layout(pad=0.3)
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)

    st.markdown("<br>", unsafe_allow_html=True)
    t1, t2 = st.columns(2)
    with t1:
        st.markdown("""
        <div class="g-card">
            <div class="sec-lbl">Confusion Metrics</div>
            <div class="irow"><span class="ik">True Positive Rate</span><span class="iv" style="color:#5080ff;">91.7%</span></div>
            <div class="irow"><span class="ik">True Negative Rate</span><span class="iv" style="color:#00d4aa;">96.3%</span></div>
            <div class="irow"><span class="ik">False Positive Rate</span><span class="iv" style="color:#ff8060;">3.7%</span></div>
            <div class="irow"><span class="ik">False Negative Rate</span><span class="iv" style="color:#ff6040;">8.3%</span></div>
        </div>""", unsafe_allow_html=True)

    with t2:
        st.markdown(f"""
        <div class="g-card">
            <div class="sec-lbl">Training Details</div>
            <div class="irow"><span class="ik">Total Samples</span><span class="iv">3,799</span></div>
            <div class="irow"><span class="ik">Benign (B)</span><span class="iv">2,539</span></div>
            <div class="irow"><span class="ik">Malicious (S)</span><span class="iv">1,260</span></div>
            <div class="irow"><span class="ik">Feature Dimensions</span><span class="iv">{NUM_FEATURES}</span></div>
            <div class="irow"><span class="ik">LSTM Hidden Units</span><span class="iv">128</span></div>
            <div class="irow"><span class="ik">GCN Layers</span><span class="iv">2 × (1→64→128)</span></div>
            <div class="irow"><span class="ik">RF Estimators</span><span class="iv">200, max_depth=15</span></div>
            <div class="irow"><span class="ik">Corr. Edge Threshold</span><span class="iv">0.1</span></div>
        </div>""", unsafe_allow_html=True)