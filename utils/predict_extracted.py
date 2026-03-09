# utils/predict_extracted.py
# Run from project ROOT:  python utils/predict_extracted.py

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import PATHS, MODEL_CFG

import torch
import torch.nn as nn
import pandas as pd
import numpy as np
import joblib
from torch_geometric.nn import GCNConv, global_mean_pool

# =========================
# Load Dataset Structure
# =========================
if not os.path.exists(PATHS["dataset"]):
    raise FileNotFoundError(
        f"Dataset not found at: {PATHS['dataset']}\n"
        "Place Hybrid_dataset.csv inside the data/ folder.")

df = pd.read_csv(PATHS["dataset"])
feature_columns = df.drop('class', axis=1).columns.tolist()
num_features    = len(feature_columns)
print(f"Feature columns loaded: {num_features} features")

# =========================
# Define Hybrid Model
# =========================
class HybridModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.lstm = nn.LSTM(1, 128, batch_first=True)
        self.gcn1 = GCNConv(1, 64)
        self.gcn2 = GCNConv(64, 128)
        self.fc1  = nn.Linear(256, 128)
        self.fc2  = nn.Linear(128, 1)

    def forward(self, x, edge_index, batch):
        batch_size  = batch.unique().size(0)
        lstm_input  = x.view(batch_size, num_features, 1)
        lstm_out, _ = self.lstm(lstm_input)
        lstm_embed  = lstm_out[:, -1, :]
        gnn_out     = torch.relu(self.gcn1(x, edge_index))
        gnn_out     = torch.relu(self.gcn2(gnn_out, edge_index))
        gnn_embed   = global_mean_pool(gnn_out, batch)
        combined    = torch.cat((lstm_embed, gnn_embed), dim=1)
        fusion      = torch.relu(self.fc1(combined))
        output      = self.fc2(fusion)
        return output.squeeze(), lstm_embed, gnn_embed

# =========================
# Load Trained Models
# =========================
for key, label in [("model_combined", "Hybrid model"),
                   ("model_rf",       "Random Forest"),
                   ("edge_index",     "Edge index")]:
    if not os.path.exists(PATHS[key]):
        raise FileNotFoundError(
            f"{label} not found at: {PATHS[key]}\n"
            "Run train_combined.py then classification_decision.py first.")

device       = torch.device("cpu")
hybrid_model = HybridModel().to(device)
hybrid_model.load_state_dict(
    torch.load(PATHS["model_combined"], map_location="cpu"))
hybrid_model.eval()
print(f"Hybrid model loaded   -> {PATHS['model_combined']}")

rf_model   = joblib.load(PATHS["model_rf"])
print(f"Random Forest loaded  -> {PATHS['model_rf']}")

edge_index = torch.load(PATHS["edge_index"])
print(f"Edge index loaded     -> {PATHS['edge_index']}")

# =========================
# Prediction Function
# =========================
def predict(file_path):
    if not os.path.exists(file_path):
        print(f"  [SKIP] File not found: {file_path}")
        return

    sample   = pd.read_csv(file_path)
    # FIX: add missing columns as 0 before reindexing (avoids KeyError)
    for col in feature_columns:
        if col not in sample.columns:
            sample[col] = 0
    sample   = sample[feature_columns]
    features = sample.values.astype(np.float32).flatten()

    x_tensor = torch.tensor(features).view(-1, 1)
    batch    = torch.zeros(num_features, dtype=torch.long)

    with torch.no_grad():
        logits, lstm_embed, gnn_embed = hybrid_model(x_tensor, edge_index, batch)

        # FIX: logits may be a scalar — use .view(1) to guarantee shape [1]
        #      then unsqueeze to [1,1] for cat
        prob_t = torch.sigmoid(logits.view(1)).unsqueeze(1)   # [1, 1]
        meta_features = torch.cat(
            (lstm_embed, gnn_embed, prob_t), dim=1).numpy()   # [1, 257]

        prediction  = rf_model.predict(meta_features)
        probability = rf_model.predict_proba(meta_features)[0][1]

    label = "DANGEROUS" if prediction[0] == 1 else "SAFE"
    conf  = probability if prediction[0] == 1 else 1 - probability
    icon  = "⚠️  DANGER" if prediction[0] == 1 else "✅ SAFE"
    print(f"  {os.path.basename(file_path):<30} --> {icon}  | confidence: {conf:.2%}")

# =========================
# Scan Multiple Files
# =========================
# Update these paths to wherever your APK CSVs are stored
files = [
    "apk_safe_1.csv",
    "apk_safe_2.csv",
    "apk_safe_3.csv",
    "apk_danger_1.csv",
    "apk_danger_2.csv",
]

print("\n" + "=" * 60)
print("  BATCH PREDICTION RESULTS")
print("=" * 60)
for f in files:
    predict(f)
print("=" * 60)