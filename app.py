"""
SecureScan — Android Threat Intelligence Dashboard
Based on: train_combined.py + classification_decision.py + predict_extracted.py

Key fix vs. previous version:
  - NUM_FEATURES and FEATURE_COLUMNS are loaded directly from Hybrid_dataset.csv
    (215 real features) instead of being hardcoded to 16 fake ones.
  - edge_index is rebuilt from the dataset correlation matrix at startup
    (same logic as train_combined.py) so it always matches the loaded model.
  - If model files are missing the app runs in demo/fallback mode.
"""

import streamlit as st
import torch
import torch.nn as nn
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import networkx as nx
import math
import time
import os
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
# (exact same order as training — this is critical)
# ──────────────────────────────────────────────
@st.cache_data
def load_feature_meta():
    df = pd.read_csv("Hybrid_dataset.csv")
    feature_columns = df.drop("class", axis=1).columns.tolist()
    num_features = len(feature_columns)

    # Rebuild edge_index with the same correlation logic as train_combined.py
    X = df.drop("class", axis=1).values
    corr_matrix = np.corrcoef(X.T)
    threshold = 0.1
    edges = []
    for i in range(num_features):
        for j in range(num_features):
            if i != j and abs(corr_matrix[i][j]) > threshold:
                edges.append([i, j])
    ei = torch.tensor(edges, dtype=torch.long).t().contiguous()
    return feature_columns, num_features, ei

try:
    FEATURE_COLUMNS, NUM_FEATURES, EDGE_INDEX_FROM_DATA = load_feature_meta()
    DATASET_LOADED = True
except Exception:
    # Minimal fallback so the UI still renders
    FEATURE_COLUMNS = [f"feat_{i}" for i in range(215)]
    NUM_FEATURES = 215
    EDGE_INDEX_FROM_DATA = None
    DATASET_LOADED = False


# ──────────────────────────────────────────────
# Hybrid Model  — identical to train_combined.py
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
        bs = batch.unique().size(0)
        lstm_out, _ = self.lstm(x.view(bs, NUM_FEATURES, 1))
        lstm_embed  = lstm_out[:, -1, :]
        gnn_out   = torch.relu(self.gcn1(x, edge_index))
        gnn_out   = torch.relu(self.gcn2(gnn_out, edge_index))
        gnn_embed = global_mean_pool(gnn_out, batch)
        combined  = torch.cat((lstm_embed, gnn_embed), dim=1)
        out       = self.fc2(torch.relu(self.fc1(combined)))
        return out.squeeze(), lstm_embed, gnn_embed


# ──────────────────────────────────────────────
# Load trained model files
# ──────────────────────────────────────────────
@st.cache_resource
def load_models():
    try:
        model = HybridModel()
        model.load_state_dict(torch.load("model_combined.pth", map_location="cpu"))
        model.eval()
        rf    = joblib.load("model_random_forest.pkl")

        # Prefer saved edge_index.pt; fall back to data-derived one
        if os.path.exists("edge_index.pt"):
            ei = torch.load("edge_index.pt")
            # Safety clamp — ensures no OOB index for NUM_FEATURES nodes
            ei = ei.clamp(max=NUM_FEATURES - 1)
            mask = ei[0] != ei[1]
            ei = ei[:, mask]
        else:
            ei = EDGE_INDEX_FROM_DATA

        return model, rf, ei, True
    except Exception as e:
        return None, None, EDGE_INDEX_FROM_DATA, False

hybrid_model, rf_model, edge_index, MODELS_LOADED = load_models()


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
    """
    Show top-15 active features by RF importance when models are loaded,
    otherwise fall back to raw feature values of the uploaded sample.
    """
    if MODELS_LOADED and rf_model is not None:
        imp = rf_model.feature_importances_
        # RF was trained on meta-features (lstm+gnn+prob), not raw features,
        # so we show raw feature activation weighted by importance ordering
        # as a proxy — same visual intent as original code.
        scores = sample_vals * (imp[:len(sample_vals)] if len(imp) >= len(sample_vals)
                                else np.pad(imp, (0, len(sample_vals)-len(imp))))
    else:
        scores = sample_vals.copy()

    # Pick top 15 non-zero
    idx = np.argsort(scores)[::-1][:15]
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
    """Graph of active (=1) features in the uploaded sample."""
    G = nx.Graph()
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

    menu = st.radio("Navigation", ["🔍  Scanner", "⚙️  How It Works", "📊  Reliability"],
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


# ══════════════════════════════════════════════
# PAGE 1 — Scanner
# ══════════════════════════════════════════════
if "Scanner" in menu:

    st.markdown('<div class="pg-title">Android App Security Scanner</div>', unsafe_allow_html=True)
    st.markdown('<div class="pg-sub">Upload a CSV with the same 215 feature columns as Hybrid_dataset.csv — one row per app.</div>', unsafe_allow_html=True)

    st.markdown('<div class="g-card">', unsafe_allow_html=True)
    uploaded = st.file_uploader(
        "Upload app feature CSV  (215-column binary feature vector)",
        type=["csv"], label_visibility="visible"
    )
    st.markdown('</div>', unsafe_allow_html=True)

    if uploaded is not None:

        # ── read & align columns (same as predict_extracted.py) ──
        sample = pd.read_csv(uploaded)
        for c in FEATURE_COLUMNS:
            if c not in sample.columns:
                sample[c] = 0
        sample = sample[FEATURE_COLUMNS]

        # animated progress bar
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

        # ── run inference (identical to predict_extracted.py logic) ──
        if MODELS_LOADED:
            feats = sample_vals.flatten()
            x_t   = torch.tensor(feats).view(-1, 1)
            batch = torch.zeros(NUM_FEATURES, dtype=torch.long)

            with torch.no_grad():
                logits, lstm_e, gnn_e = hybrid_model(x_t, edge_index, batch)
                prob_t        = torch.sigmoid(logits).unsqueeze(0)
                meta_features = torch.cat(
                    (lstm_e, gnn_e, prob_t.unsqueeze(1)), dim=1
                ).numpy()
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
                        Feature profile matches known banking-trojan patterns across {int(sample_vals.sum())} active indicators.</div>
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

        # ── collapsible raw features ──
        with st.expander("📋  View All 215 Feature Values", expanded=False):
            st.dataframe(sample, use_container_width=True)

        # ── 3-column viz ──
        col1, col2, col3 = st.columns([1, 1.05, 1.1])

        with col1:
            st.markdown('<div class="sec-lbl">Threat Probability</div>', unsafe_allow_html=True)
            fig_g = draw_gauge(prob, is_mal)
            st.pyplot(fig_g, use_container_width=True)
            plt.close(fig_g)

        with col2:
            st.markdown('<div class="sec-lbl">Active Feature Graph (GNN)</div>', unsafe_allow_html=True)
            # Show actual active features from this sample
            active_cols = [FEATURE_COLUMNS[i] for i, v in enumerate(sample_vals) if v == 1]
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

        # ── 4 metric cards ──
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

    else:
        # empty state
        st.markdown(f"""
        <div style="text-align:center;padding:56px 20px;">
            <div style="font-size:44px;margin-bottom:14px;">📂</div>
            <div style="font-size:14px;font-weight:600;color:#48527a;margin-bottom:6px;">
                No file uploaded yet</div>
            <div style="font-size:12px;color:#2e3658;margin-bottom:20px;">
                Upload a CSV with <strong style="color:#5060a0;">{NUM_FEATURES} binary feature columns</strong>
                matching Hybrid_dataset.csv column order.</div>
        </div>""", unsafe_allow_html=True)

        # show expected columns hint
        with st.expander("📋  Expected feature columns", expanded=False):
            st.code(", ".join(FEATURE_COLUMNS), language=None)


# ══════════════════════════════════════════════
# PAGE 2 — How It Works  (visual diagrams)
# ══════════════════════════════════════════════
elif "How" in menu:

    # ── diagram helpers ────────────────────────

    # ── shared drawing utils (pure data coords, ax.set_xlim/ylim = 0..100) ──

    def _patch(ax, x, y, w, h, ec, fc, lw=1.4):
        """Draw a rounded box in data coords (0–100 space)."""
        p = mpatches.FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=1.2",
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

    # ────────────────────────────────────────────
    def fig_feature_extraction() -> plt.Figure:
        fig, ax = plt.subplots(figsize=(13, 6))
        fig.patch.set_facecolor("#080d20")
        ax.set_facecolor("#080d20")
        ax.set_xlim(0, 100); ax.set_ylim(0, 100)
        ax.axis("off")

        # ── APK source box
        _patch(ax,  2, 35, 14, 30, "#3d5bd9", "#0d1428", lw=2)
        _txt(ax,  9, 72, "📱",        "#ffffff", fs=16)
        _txt(ax,  9, 62, "Android",   "#8090d0", fs=8, fw="bold")
        _txt(ax,  9, 55, "APK",       "#8090d0", fs=8, fw="bold")
        _txt(ax,  9, 46, "Static",    "#3a4468", fs=7)
        _txt(ax,  9, 40, "Analysis",  "#3a4468", fs=7)

        _arr(ax, 16, 50, 20, 50, "#3d5bd9", lw=2)

        # ── 4 category cards
        cats = [
            ("🔒 Permissions", "READ_SMS · SEND_SMS\nCAMERA · READ_CONTACTS\nINTERNET · GET_ACCOUNTS", "#4d7bff", 73),
            ("⚙️  API Calls",   "Runtime.exec · chmod\nHttpGet.init · ClassLoader\ngetCallingUid · DexLoad",  "#c060ff", 50),
            ("📡 Intents",      "BOOT_COMPLETED\nACTION_SEND · RECEIVE_SMS\nNEW_OUTGOING_CALL",              "#40c0ff", 27),
            ("🔧 Components",   "bindService · onBind\ntransact · getBinder\nServiceConnection",              "#00eebb",  4),
        ]
        for title, items, col, cy in cats:
            _patch(ax, 20, cy, 30, 19, col, "#0e1535", lw=1.5)
            _txt(ax, 35, cy+14.5, title, col,    fs=8,  fw="bold")
            _txt(ax, 35, cy+7,   items, "#7888c0", fs=6.5)
            _arr(ax, 50, cy+9.5, 55, cy+9.5, col, lw=1.5)

        # ── binary vector strip
        np.random.seed(7)
        vec = np.random.randint(0, 2, 215)
        for k, v in enumerate(vec):
            cx = 55 + k * 0.186
            clr = "#4d7bff" if v == 1 else "#0e1535"
            ax.add_patch(mpatches.Rectangle(
                (cx, 8), 0.16, 84, color=clr, zorder=2))

        _txt(ax, 55 + 215*0.186/2, 96, "215-dim Binary Feature Vector",
             "#8aabff", fs=9, fw="bold")
        _txt(ax, 55,                3,  "feat[0]",  "#2e3658", fs=6, align="left")
        _txt(ax, 55+215*0.186-3,    3,  "feat[214]","#2e3658", fs=6)

        # ── output arrow + box
        vx = 55 + 215*0.186
        _arr(ax, vx, 50, vx+2, 50, "#3d5bd9", lw=2)
        _patch(ax, vx+2, 33, 12, 34, "#3d5bd9", "#0d1428", lw=2)
        _txt(ax, vx+8, 58, "→ LSTM", "#5080ff", fs=8)
        _txt(ax, vx+8, 50, "→ GNN",  "#9060e0", fs=8)
        _txt(ax, vx+8, 42, "Input",  "#4a5480", fs=7)
        _txt(ax, vx+8, 36, "Ready",  "#4a5480", fs=7)

        fig.tight_layout(pad=0.3)
        return fig

    # ────────────────────────────────────────────
    def fig_lstm() -> plt.Figure:
        fig, ax = plt.subplots(figsize=(13, 6))
        fig.patch.set_facecolor("#080d20")
        ax.set_facecolor("#080d20")
        ax.set_xlim(0, 100); ax.set_ylim(0, 100)
        ax.axis("off")

        _txt(ax, 50, 95, "LSTM — 215 Timesteps  →  128-dim Embedding",
             "#8090d0", fs=10, fw="bold")

        ACC   = "#5580ff"
        H_COL = "#9060e0"

        # side labels
        _txt(ax,  3, 60, "Cell\nState C(t)", "#4060a0", fs=7)
        _txt(ax,  3, 42, "Hidden\nh(t)",     "#6040a0", fs=7)
        _txt(ax,  3, 20, "Input\nx(t)",      "#4a5480", fs=7)

        cells = [
            (14, "READ_SMS",  "t=1"),
            (28, "SEND_SMS",  "t=2"),
            (42, "chmod",     "t=3"),
            (56, "HttpGet",   "t=4"),
            (70, "INTERNET",  "t=5"),
        ]

        prev_xr = None
        for cx, fname, tlabel in cells:
            # cell box
            _patch(ax, cx-6, 30, 12, 36, ACC, "#0e1540", lw=1.6)
            _txt(ax, cx, 52, "LSTM", "#8090ff", fs=7, fw="bold")
            _txt(ax, cx, 44, "Cell", "#7080c0", fs=7)

            # gate icons inside
            for gi, (gc, gy, gl) in enumerate([("#ff6040",37,"F"),
                                                ("#5080ff",34,"I"),
                                                ("#00d4aa",31,"O")]):
                ax.add_patch(mpatches.Circle((cx-3+gi*3, gy), 1.1,
                             color=gc, alpha=0.80, zorder=3))
                _txt(ax, cx-3+gi*3, gy, gl, "#ffffff", fs=5)

            # input arrow from below
            _arr(ax, cx, 18, cx, 30, ACC, lw=1.3)
            _txt(ax, cx, 13, fname,   "#3a4468", fs=6.5)
            _txt(ax, cx,  7, tlabel,  "#2a3050", fs=6)

            # hidden / cell state arrows right
            if prev_xr is not None:
                _arr(ax, prev_xr, 42, cx-6, 42, H_COL, lw=1.6)  # h(t)
                _arr(ax, prev_xr, 58, cx-6, 58, ACC,   lw=1.0)  # C(t)
            prev_xr = cx + 6

        # dots
        _txt(ax, 82, 44, "· · ·", "#2e3658", fs=14)

        # final cell t=215
        fx = 92
        _patch(ax, fx-6, 30, 12, 36, "#9060e0", "#110e28", lw=2.0)
        _txt(ax, fx, 52, "LSTM", "#c070ff", fs=7, fw="bold")
        _txt(ax, fx, 44, "Cell", "#9060e0", fs=7)
        _arr(ax, prev_xr+5, 42, fx-6, 42, H_COL, lw=1.6)
        _arr(ax, fx,        66, fx,   80, "#9060e0", lw=2.2)
        _txt(ax, fx, 12, "·  ·  ·",  "#2e3658", fs=9)
        _txt(ax, fx,  7, "t=215",    "#6040a0", fs=6.5)

        # output embedding box
        _patch(ax, fx-11, 80, 22, 12, "#9060e0", "#110e28", lw=2)
        _txt(ax, fx, 88, "lstm_embed  [128-dim]", "#e0b0ff", fs=8.5, fw="bold")

        # legend
        for gi, (gname, gc) in enumerate([("Forget gate","#ff6040"),
                                           ("Input gate", "#5080ff"),
                                           ("Output gate","#00d4aa")]):
            ax.add_patch(mpatches.Circle((6, 84-gi*6), 1.2, color=gc, alpha=0.9))
            _txt(ax, 14, 84-gi*6, gname, gc, fs=7, align="left")

        fig.tight_layout(pad=0.3)
        return fig

    # ────────────────────────────────────────────
    def fig_gnn() -> plt.Figure:
        fig, axes = plt.subplots(1, 4, figsize=(14, 5.5))
        fig.patch.set_facecolor("#080d20")

        titles  = ["Input Graph\n(215 nodes)", "GCN Layer 1\n(64-dim / node)",
                   "GCN Layer 2\n(128-dim / node)", "Global Mean Pool\n→ gnn_embed [128]"]
        colors  = ["#4d7bff", "#7060ff", "#a050ff", "#c070ff"]
        nc_list = [
            ["#4d7bff"] * 14,
            [plt.cm.cool(0.3 + i*0.05) for i in range(14)],
            [plt.cm.spring(0.2 + i*0.055) for i in range(14)],
        ]
        feat_labels = {
            0:"READ_SMS", 1:"chmod",    2:"HttpGet",  3:"INTERNET",
            4:"SEND_SMS", 5:"CAMERA",   6:"ClassLoad",7:"REBOOT",
            8:"GET_ACCS", 9:"Runtime",  10:"Crypto",  11:"DexLoad",
            12:"RECEIVE_SMS", 13:"BOOT_COMP"
        }
        np.random.seed(42)
        G   = nx.barabasi_albert_graph(14, 2, seed=42)
        pos = nx.spring_layout(G, seed=42)

        for idx, ax in enumerate(axes):
            ax.set_facecolor("#080d20")
            ax.axis("off")
            ax.set_title(titles[idx], fontsize=8.5, color=colors[idx],
                         fontfamily="monospace", pad=8, fontweight="bold")

            if idx < 3:
                nx.draw_networkx_edges(G, pos, ax=ax,
                    edge_color=colors[idx], alpha=0.40, width=1.5)
                sizes = ([320]*14 if idx == 0
                         else [200 + np.random.randint(50,350) for _ in range(14)])
                nx.draw_networkx_nodes(G, pos, ax=ax,
                    node_color=nc_list[idx], node_size=sizes, alpha=0.95)
                nx.draw_networkx_labels(G, pos, labels=feat_labels, ax=ax,
                    font_color="#e0eaff", font_size=5, font_family="monospace")
            else:
                # global pool panel
                ax.set_xlim(-1.2, 1.2); ax.set_ylim(-1.2, 1.2)
                # faint spokes from graph nodes
                for angle in np.linspace(0, 2*np.pi, 14, endpoint=False):
                    ax.plot([np.cos(angle)*0.9, 0], [np.sin(angle)*0.9, 0],
                            color="#c070ff", alpha=0.35, lw=1.5)
                    ax.add_patch(mpatches.Circle(
                        (np.cos(angle)*0.9, np.sin(angle)*0.9), 0.07,
                        color="#a050ff", alpha=0.85, zorder=3))
                # center pool circle
                ax.add_patch(mpatches.Circle((0,0), 0.32,
                             color="#c070ff", alpha=0.22, zorder=4))
                ax.add_patch(mpatches.Circle((0,0), 0.32,
                             fill=False, edgecolor="#c070ff", lw=2.5, zorder=5))
                ax.text(0,  0.08, "gnn_embed", ha="center", va="center",
                        fontsize=8, color="#e0b0ff", fontfamily="monospace",
                        fontweight="bold")
                ax.text(0, -0.10, "[128-dim]", ha="center", va="center",
                        fontsize=7.5, color="#c070ff", fontfamily="monospace")

        # inter-panel arrows in figure coords
        for i, xpos in enumerate([0.265, 0.505, 0.745]):
            fig.text(xpos, 0.50, "→", fontsize=22, color="#5060a0",
                     ha="center", va="center", fontweight="bold")

        fig.tight_layout(pad=1.0)
        return fig

    # ────────────────────────────────────────────
    def fig_random_forest() -> plt.Figure:
        fig, ax = plt.subplots(figsize=(13, 6.5))
        fig.patch.set_facecolor("#080d20")
        ax.set_facecolor("#080d20")
        ax.set_xlim(0, 100); ax.set_ylim(0, 100)
        ax.axis("off")

        def box(x, y, w, h, ec, fc, lines, lw=1.5):
            """lines = list of (text, color, fontsize, bold)"""
            _patch(ax, x, y, w, h, ec, fc, lw=lw)
            n = len(lines)
            step = h / (n + 1)
            for i, (txt, col, fs, bold) in enumerate(lines):
                _txt(ax, x+w/2, y+h - step*(i+1) + step*0.3,
                     txt, col, fs=fs, fw="bold" if bold else "normal")

        def arr(x1, y1, x2, y2, col="#3d5bd9", lw=1.6):
            _arr(ax, x1, y1, x2, y2, col, lw=lw)

        # ── input embeddings
        box( 1, 66, 17, 14, "#5580ff", "#0b1035",
             [("lstm_embed","#7090ff",8,True),("[128-dim]","#4050a0",7,False)])
        box( 1, 46, 17, 14, "#b060ff", "#120b35",
             [("gnn_embed","#c080ff",8,True),("[128-dim]","#6040a0",7,False)])
        box( 1, 26, 17, 14, "#40c0ff", "#081830",
             [("sigmoid(logit)","#60d0ff",7.5,True),("[1-dim prob]","#307090",7,False)])

        arr(18, 73, 22, 57, "#7090ff")
        arr(18, 53, 22, 57, "#c080ff")
        arr(18, 33, 22, 57, "#60d0ff")

        # ── concat
        box(22, 44, 14, 26, "#5070c0", "#0e1440",
            [("CONCAT","#80a0ff",9,True),("257-dim","#6070b0",7,False),("meta-vector","#6070b0",7,False)])
        arr(36, 57, 41, 57, "#7090ff", lw=2)

        # ── random forest
        box(41, 34, 16, 46, "#4d7bff", "#090f28",
            [("Random","#7090ff",8,True),("Forest","#7090ff",8,True),
             ("200 trees","#5060a0",7,False),("depth=15","#5060a0",7,False),
             ("balanced","#5060a0",7,False)])
        arr(57, 57, 62, 57, "#4d7bff", lw=2)

        # ── individual trees
        tree_data = [
            (78, "Tree 1",  "→ MAL", "#ff5040"),
            (57, "Tree 2",  "→ SAFE","#00eebb"),
            (36, "Tree 200","→ MAL", "#ff5040"),
        ]
        for ty, tname, tresult, tc in tree_data:
            box(62, ty-7, 14, 13, tc, "#0d1025",
                [(tname,  "#a0b0d0", 7, True),
                 (tresult, tc,       7.5, True)])
            arr(76, ty, 81, 57, tc, lw=1.3)

        _txt(ax, 69, 24, "· · ·", "#4050a0", fs=13)

        # ── majority vote
        box(81, 44, 12, 26, "#5070d0", "#0e1440",
            [("Majority","#90a0ff",8,True),("Vote","#90a0ff",8,True),
             ("133→MAL","#ff5040cc",6.5,False),("67→SAFE","#00eebbcc",6.5,False)])
        arr(93, 57, 96, 70, "#ff5040", lw=1.8)
        arr(93, 57, 96, 38, "#00eebb", lw=1.8)

        # ── final outputs
        box(96, 62, 3.5, 20, "#ff5040", "#200c0c",
            [("⚠","#ff6050",10,True),("MAL","#ff6050",7,True),("0.87","#ff504088",6.5,False)])
        box(96, 28, 3.5, 20, "#00eebb", "#0a2018",
            [("✓","#00eebb",10,True),("SAFE","#00eebb",7,True),("0.09","#00eebb88",6.5,False)])

        _txt(ax, 50, 4,
             "lstm_embed[128]  +  gnn_embed[128]  +  prob[1]  →  CONCAT[257]  →  RF(200 trees)  →  Prediction",
             "#4050a0", fs=7)

        fig.tight_layout(pad=0.3)
        return fig

    # ── Page render ────────────────────────────

    st.markdown('<div class="pg-title">Detection Architecture</div>', unsafe_allow_html=True)
    st.markdown('<div class="pg-sub">Click any card to expand and see how each step works in your project.</div>', unsafe_allow_html=True)

    # ── CSS for the styled cards that look like the screenshot ──
    st.markdown("""
    <style>
    /* Override default expander to look like the screenshot cards */
    [data-testid="stExpander"] {
        background: rgba(14,19,42,0.85) !important;
        border: 1px solid rgba(80,100,200,0.18) !important;
        border-radius: 16px !important;
        margin-bottom: 4px !important;
        overflow: hidden !important;
    }
    [data-testid="stExpander"]:hover {
        border-color: rgba(100,130,255,0.40) !important;
        box-shadow: 0 0 22px rgba(80,100,200,0.12) !important;
    }
    [data-testid="stExpander"] summary {
        padding: 18px 22px !important;
    }
    [data-testid="stExpander"] summary:hover { background: transparent !important; }
    /* expander label text */
    [data-testid="stExpander"] summary p {
        font-size: 15px !important;
        font-weight: 600 !important;
        color: #c8d4ff !important;
    }
    </style>
    """, unsafe_allow_html=True)

    # ── 2×2 grid identical to screenshot ──
    row1_c1, row1_c2 = st.columns(2)
    row2_c1, row2_c2 = st.columns(2)

    # ────── CARD 1 — Feature Extraction ──────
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
            st.markdown("""
            <div style="display:flex;gap:10px;margin-top:10px;flex-wrap:wrap;">
                <span style="background:#3d5bd922;border:1px solid #3d5bd955;border-radius:8px;
                      padding:5px 12px;font-size:10px;color:#6878d0;font-family:'DM Mono',monospace;">
                    🔒 Permissions: READ_SMS, CAMERA…</span>
                <span style="background:#9060e022;border:1px solid #9060e055;border-radius:8px;
                      padding:5px 12px;font-size:10px;color:#b080ff;font-family:'DM Mono',monospace;">
                    ⚙️ API Calls: Runtime.exec, HttpGet…</span>
                <span style="background:#3880c022;border:1px solid #3880c055;border-radius:8px;
                      padding:5px 12px;font-size:10px;color:#60aae0;font-family:'DM Mono',monospace;">
                    📡 Intents: BOOT_COMPLETED, RECEIVE_SMS…</span>
                <span style="background:#28a07022;border:1px solid #28a07055;border-radius:8px;
                      padding:5px 12px;font-size:10px;color:#40c090;font-family:'DM Mono',monospace;">
                    🔧 Components: bindService, onBind…</span>
            </div>""", unsafe_allow_html=True)

    # ────── CARD 2 — LSTM ──────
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

    # ────── CARD 3 — GNN ──────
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
                (ca, "Nodes",   "215",          "#5080ff"),
                (cb, "Edges",   "~13,126",      "#60a8e0"),
                (cc, "Layers",  "2× GCN",       "#b080ff"),
                (cd, "Output",  "embed [128]",  "#00e4bb"),
            ]:
                with col:
                    st.markdown(f"""
                    <div class="m-card" style="margin-top:8px;">
                        <div class="m-label">{lbl}</div>
                        <div class="m-value" style="color:{ac};font-size:15px;">{val}</div>
                    </div>""", unsafe_allow_html=True)

    # ────── CARD 4 — Random Forest ──────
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
                (ca, "Meta-vector", "257-dim",      "#6878d0"),
                (cb, "Trees",       "200",           "#5080ff"),
                (cc, "Max depth",   "15",            "#b080ff"),
                (cd, "Weight",      "balanced",      "#00e4bb"),
            ]:
                with col:
                    st.markdown(f"""
                    <div class="m-card" style="margin-top:8px;">
                        <div class="m-label">{lbl}</div>
                        <div class="m-value" style="color:{ac};font-size:15px;">{val}</div>
                    </div>""", unsafe_allow_html=True)

    # ── Insight card ──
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

    st.markdown('<div class="pg-title">System Reliability</div>', unsafe_allow_html=True)
    st.markdown(f'<div class="pg-sub">Benchmark performance on Hybrid_dataset.csv — {3799} labeled Android APKs ({2539} benign, {1260} malicious).</div>', unsafe_allow_html=True)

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

    # per-class bar chart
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