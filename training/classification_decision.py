# training/classification_decision.py
# Run from project ROOT:  python training/classification_decision.py
# NOTE: Run AFTER train_combined.py — this script loads the hybrid model it saved.

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import PATHS, MODEL_CFG

import torch
import torch.nn as nn
import pandas as pd
import numpy as np
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
from torch_geometric.nn import GCNConv, global_mean_pool
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader

# =========================
# 1. Load Dataset
# =========================
if os.path.exists(PATHS["dataset_augmented"]):
    csv_path = PATHS["dataset_augmented"]
    print("Using augmented dataset")
else:
    csv_path = PATHS["dataset"]
    print("Using original dataset")

if not os.path.exists(csv_path):
    raise FileNotFoundError(
        f"Dataset not found at: {csv_path}\n"
        "Place Hybrid_dataset.csv inside the data/ folder.")

df = pd.read_csv(csv_path)
df['class'] = df['class'].map({'B': 0, 'S': 1}) if df['class'].dtype == object else df['class']

X = df.drop('class', axis=1).values.astype(np.float32)
y = df['class'].values
num_features = X.shape[1]
print(f"Dataset     : {X.shape[0]:,} samples, {num_features} features")
print(f"Benign  (0) : {(y==0).sum():,}")
print(f"Malicious(1): {(y==1).sum():,}")

# =========================
# 2. Build Correlation Graph  (FIX: vectorised)
# =========================
print("\nBuilding correlation graph...")

# FIX: Load saved edge_index if it exists (produced by train_combined.py).
#      Rebuild only if missing — avoids computing it twice.
if os.path.exists(PATHS["edge_index"]):
    edge_index = torch.load(PATHS["edge_index"])
    print(f"Loaded edge_index from file  ({edge_index.shape[1]:,} edges)")
else:
    corr_matrix = np.corrcoef(X.T)
    threshold   = MODEL_CFG["corr_threshold"]
    mask        = (np.abs(corr_matrix) > threshold) & ~np.eye(num_features, dtype=bool)
    edge_index  = torch.tensor(np.argwhere(mask), dtype=torch.long).t().contiguous()
    print(f"Rebuilt edge_index  ({edge_index.shape[1]:,} edges)")

# =========================
# 3. Train-Test Split  (SAME seed as train_combined.py)
# =========================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

def create_graph_data(X_arr, y_arr):
    data_list = []
    for i in range(len(X_arr)):
        node_features = torch.tensor(X_arr[i], dtype=torch.float32).unsqueeze(1)
        label         = torch.tensor([y_arr[i]], dtype=torch.float32)
        data_list.append(Data(x=node_features, edge_index=edge_index, y=label))
    return data_list

print("Building graph data loaders...")
train_loader = DataLoader(
    create_graph_data(X_train, y_train),
    batch_size=MODEL_CFG["batch_size"], shuffle=False)
test_loader  = DataLoader(
    create_graph_data(X_test, y_test),
    batch_size=MODEL_CFG["batch_size"], shuffle=False)

# =========================
# 4. Load Hybrid Model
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
        lstm_input  = x.view(batch_size, MODEL_CFG["num_features"], 1)  # FIX: use MODEL_CFG constant
        lstm_out, _ = self.lstm(lstm_input)
        lstm_embed  = lstm_out[:, -1, :]
        gnn_out     = torch.relu(self.gcn1(x, edge_index))
        gnn_out     = torch.relu(self.gcn2(gnn_out, edge_index))
        gnn_embed   = global_mean_pool(gnn_out, batch)
        combined    = torch.cat((lstm_embed, gnn_embed), dim=1)
        fusion      = torch.relu(self.fc1(combined))
        return self.fc2(fusion).squeeze(), lstm_embed, gnn_embed

if not os.path.exists(PATHS["model_combined"]):
    raise FileNotFoundError(
        f"Hybrid model not found at: {PATHS['model_combined']}\n"
        "Run  python training/train_combined.py  first.")

device = torch.device("cpu")
model  = HybridModel().to(device)
model.load_state_dict(torch.load(PATHS["model_combined"], map_location="cpu"))
model.eval()
print(f"\nHybrid model loaded <- {PATHS['model_combined']}")

# =========================
# 5. Extract Meta-Features
# =========================
def extract_features(loader, desc=""):
    features_list, labels_list = [], []
    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            logits, lstm_embed, gnn_embed = model(
                batch.x, batch.edge_index, batch.batch)
            # FIX: logits can be scalar (single sample) or 1-D tensor;
            #      use .view(-1, 1) to safely make it always [B, 1]
            probs             = torch.sigmoid(logits).view(-1, 1)
            combined_features = torch.cat((lstm_embed, gnn_embed, probs), dim=1)
            features_list.append(combined_features.cpu())
            labels_list.append(batch.y.cpu())
    X_meta = torch.cat(features_list).numpy()
    y_meta = torch.cat(labels_list).numpy().ravel()
    print(f"  {desc}: {X_meta.shape[0]:,} samples, {X_meta.shape[1]} meta-features")
    return X_meta, y_meta

print("\nExtracting meta-features...")
X_train_meta, y_train_meta = extract_features(train_loader, "Train")
X_test_meta,  y_test_meta  = extract_features(test_loader,  "Test")

# =========================
# 6. Train Random Forest
# =========================
rf_model = RandomForestClassifier(
    n_estimators=MODEL_CFG["rf_trees"],
    max_depth=MODEL_CFG["rf_max_depth"],
    class_weight=MODEL_CFG["rf_class_weight"],
    random_state=42,
    n_jobs=-1
)
print(f"\nTraining Random Forest ({MODEL_CFG['rf_trees']} trees)...")
rf_model.fit(X_train_meta, y_train_meta)

# =========================
# 7. Evaluate
# =========================
y_pred = rf_model.predict(X_test_meta)
print("\nClassification Report (Hybrid + Random Forest):")
print(classification_report(y_test_meta, y_pred,
                             target_names=["Benign", "Malicious"],
                             zero_division=0))
cm = confusion_matrix(y_test_meta, y_pred)
print("Confusion Matrix:")
print(cm)
tn, fp, fn, tp = cm.ravel()
print(f"\n  True  Negatives : {tn}  (correct benign)")
print(f"  False Positives : {fp}  (benign flagged as malware)")
print(f"  False Negatives : {fn}  (missed malware!)")
print(f"  True  Positives : {tp}  (caught malware)")
print(f"  Detection Rate  : {tp/(tp+fn):.1%}" if (tp+fn) > 0 else "  Detection Rate : N/A")

# =========================
# 8. Save
# =========================
joblib.dump(rf_model, PATHS["model_rf"])
print(f"\nRandom Forest saved -> {PATHS['model_rf']}")