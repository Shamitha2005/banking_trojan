# training/train_combined.py
# Run from project ROOT:  python training/train_combined.py

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import PATHS, MODEL_CFG

import torch
import torch.nn as nn
import torch.optim as optim
import pandas as pd
import numpy as np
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
    print("Using original dataset (run utils/data_augmentation.py to improve)")

if not os.path.exists(csv_path):
    raise FileNotFoundError(
        f"Dataset not found at: {csv_path}\n"
        "Place Hybrid_dataset.csv inside the data/ folder.")

df = pd.read_csv(csv_path)
# FIX: Handle both string ('B'/'S') and already-integer class columns
df['class'] = df['class'].map({'B': 0, 'S': 1}) if df['class'].dtype == object else df['class']

X = df.drop('class', axis=1).values.astype(np.float32)
y = df['class'].values

num_features = X.shape[1]
print(f"Dataset     : {X.shape[0]:,} samples, {num_features} features")
print(f"Benign  (0) : {(y==0).sum():,}")
print(f"Malicious(1): {(y==1).sum():,}")

# =========================
# 2. Build Correlation Graph  (FIX: vectorised — no Python loop)
# =========================
print("\nBuilding correlation graph...")
corr_matrix = np.corrcoef(X.T)
threshold   = MODEL_CFG["corr_threshold"]

# FIX: use numpy masking instead of O(n²) nested Python for-loops
mask       = (np.abs(corr_matrix) > threshold) & ~np.eye(num_features, dtype=bool)
ei_np      = np.argwhere(mask)                          # shape [E, 2]
edge_index = torch.tensor(ei_np, dtype=torch.long).t().contiguous()

torch.save(edge_index, PATHS["edge_index"])
print(f"Edges: {edge_index.shape[1]:,}  |  saved -> {PATHS['edge_index']}")

# =========================
# 3. Train-Test Split
# =========================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

# =========================
# 4. Create Graph Data
# =========================
def create_graph_data(X_arr, y_arr):
    """Build a list of PyG Data objects — one per sample."""
    data_list = []
    for i in range(len(X_arr)):
        node_features = torch.tensor(X_arr[i], dtype=torch.float32).unsqueeze(1)
        label         = torch.tensor([y_arr[i]], dtype=torch.float32)
        data_list.append(Data(x=node_features, edge_index=edge_index, y=label))
    return data_list

print("Building graph data loaders...")
train_loader = DataLoader(
    create_graph_data(X_train, y_train),
    batch_size=MODEL_CFG["batch_size"], shuffle=True)
test_loader  = DataLoader(
    create_graph_data(X_test, y_test),
    batch_size=MODEL_CFG["batch_size"])

# =========================
# 5. Hybrid Model
# =========================
class HybridModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.lstm = nn.LSTM(input_size=1, hidden_size=128, batch_first=True)
        self.gcn1 = GCNConv(1, 64)
        self.gcn2 = GCNConv(64, 128)
        self.fc1  = nn.Linear(256, 128)
        self.fc2  = nn.Linear(128, 1)

    def forward(self, x, edge_index, batch):
        batch_size  = batch.unique().size(0)
        # FIX BUG-B: use MODEL_CFG constant — not closure var `num_features`
        #            so this is safe regardless of which dataset was loaded
        lstm_input  = x.view(batch_size, MODEL_CFG["num_features"], 1)
        lstm_out, _ = self.lstm(lstm_input)
        lstm_embed  = lstm_out[:, -1, :]                      # [B, 128]
        gnn_out     = torch.relu(self.gcn1(x, edge_index))
        gnn_out     = torch.relu(self.gcn2(gnn_out, edge_index))
        gnn_embed   = global_mean_pool(gnn_out, batch)        # [B, 128]
        combined    = torch.cat((lstm_embed, gnn_embed), dim=1)
        fusion      = torch.relu(self.fc1(combined))
        # FIX BUG-A: return (logits, lstm_embed, gnn_embed) — consistent with
        #            classification_decision.py and app.py (both unpack 3 values)
        return self.fc2(fusion).squeeze(), lstm_embed, gnn_embed

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"\nDevice: {device}")
model  = HybridModel().to(device)

# FIX: pos_weight to handle class imbalance
num_pos    = int((y_train == 1).sum())
num_neg    = int((y_train == 0).sum())
pos_weight = torch.tensor([num_neg / num_pos], dtype=torch.float32).to(device)
print(f"pos_weight : {pos_weight.item():.2f}  ({num_neg} benign / {num_pos} malicious)")

criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
optimizer = optim.Adam(model.parameters(), lr=MODEL_CFG["learning_rate"])
scheduler = optim.lr_scheduler.ReduceLROnPlateau(
    optimizer, mode='min', factor=0.5, patience=4, verbose=True)

# =========================
# 6. Training Loop
# =========================
print(f"\nTraining: {MODEL_CFG['epochs']} epochs  |  batch={MODEL_CFG['batch_size']}")
print("-" * 50)

best_loss  = float('inf')
best_state = None

for epoch in range(MODEL_CFG["epochs"]):
    model.train()
    total_loss = 0.0
    for batch in train_loader:
        batch = batch.to(device)
        optimizer.zero_grad()
        logits, _, _ = model(batch.x, batch.edge_index, batch.batch)   # FIX: unpack 3 values
        loss   = criterion(logits, batch.y.squeeze())
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        total_loss += loss.item()

    scheduler.step(total_loss)

    if total_loss < best_loss:
        best_loss  = total_loss
        best_state = {k: v.clone() for k, v in model.state_dict().items()}

    if (epoch + 1) % 5 == 0 or epoch == 0:
        print(f"Epoch {epoch+1:3d}/{MODEL_CFG['epochs']}  loss={total_loss:.4f}  best={best_loss:.4f}")

model.load_state_dict(best_state)
print(f"\nBest checkpoint restored (loss={best_loss:.4f})")

# =========================
# 7. Evaluation
# =========================
model.eval()
all_preds, all_labels = [], []

with torch.no_grad():
    for batch in test_loader:
        batch  = batch.to(device)
        logits, _, _ = model(batch.x, batch.edge_index, batch.batch)   # FIX: unpack 3 values
        preds  = (torch.sigmoid(logits) >= 0.5).float()
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(batch.y.cpu().numpy())

print("\nClassification Report:")
print(classification_report(all_labels, all_preds,
                             target_names=["Benign", "Malicious"],
                             zero_division=0))
cm = confusion_matrix(all_labels, all_preds)
print("Confusion Matrix:")
print(cm)

# =========================
# 8. Save Model
# =========================
torch.save(model.state_dict(), PATHS["model_combined"])
print(f"\nHybrid model saved -> {PATHS['model_combined']}")