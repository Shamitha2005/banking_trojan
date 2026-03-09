# training/train_lstm.py
# Run from project ROOT:  python training/train_lstm.py

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import PATHS, MODEL_CFG   # FIX: now uses MODEL_CFG instead of hardcoded constants

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix

# ── Config — pulled from MODEL_CFG so all scripts stay in sync ─────────
# FIX: was hardcoded (BATCH_SIZE=64, EPOCHS=40) independent of config.py
BATCH_SIZE = MODEL_CFG["batch_size"]      # 128 (was 64)
EPOCHS     = MODEL_CFG["epochs"]          # 20  (was 40)
LR         = MODEL_CFG["learning_rate"]   # 1e-3 (was 3e-4)
DROPOUT    = 0.3
THRESHOLD  = 0.45

# =========================
# Device
# =========================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}")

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
y = df['class'].values.astype(np.float32)

num_features = X.shape[1]
print(f"Dataset     : {X.shape[0]:,} samples, {num_features} features")
print(f"Benign  (0) : {(y==0).sum():,}")
print(f"Malicious(1): {(y==1).sum():,}")

# =========================
# 2. Train-Test Split
# =========================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

num_pos    = int((y_train == 1).sum())
num_neg    = int((y_train == 0).sum())
pos_weight = torch.tensor([num_neg / num_pos], dtype=torch.float32).to(device)
print(f"\npos_weight : {pos_weight.item():.2f}  ({num_neg} benign / {num_pos} malicious)")

# =========================
# 3. DataLoader
# =========================
train_ds = TensorDataset(
    torch.tensor(X_train, dtype=torch.float32),
    torch.tensor(y_train, dtype=torch.float32))
test_ds  = TensorDataset(
    torch.tensor(X_test,  dtype=torch.float32),
    torch.tensor(y_test,  dtype=torch.float32))

train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,
                          num_workers=0, pin_memory=False)
test_loader  = DataLoader(test_ds,  batch_size=BATCH_SIZE,
                          num_workers=0, pin_memory=False)

# =========================
# 4. LSTM Model
# =========================
class LSTMModel(nn.Module):
    def __init__(self, input_size=1, hidden_size=128, dropout=0.3):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=2,
            batch_first=True,
            dropout=dropout)
        self.dropout = nn.Dropout(dropout)
        self.bn      = nn.BatchNorm1d(hidden_size)
        self.fc      = nn.Linear(hidden_size, 1)

    def forward(self, x):
        x        = x.unsqueeze(-1)      # (batch, features, 1)
        out, _   = self.lstm(x)
        out      = out[:, -1, :]        # last timestep
        out      = self.bn(out)
        out      = self.dropout(out)
        return self.fc(out).squeeze(-1)

model = LSTMModel(dropout=DROPOUT).to(device)

# =========================
# 5. Loss / Optimizer
# =========================
criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
optimizer = optim.Adam(model.parameters(), lr=LR, weight_decay=1e-4)
scheduler = optim.lr_scheduler.ReduceLROnPlateau(
    optimizer, mode='min', factor=0.5, patience=4, verbose=True)

# =========================
# 6. Training
# =========================
print(f"\nTraining: {EPOCHS} epochs  |  batch={BATCH_SIZE}  |  lr={LR}")
print("-" * 50)

best_loss  = float("inf")
best_state = None

for epoch in range(EPOCHS):
    model.train()
    total_loss = 0.0
    n_batches  = 0

    for X_batch, y_batch in train_loader:
        X_batch = X_batch.to(device)
        y_batch = y_batch.to(device)
        optimizer.zero_grad()
        output = model(X_batch)
        loss   = criterion(output, y_batch)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        total_loss += loss.item()
        n_batches  += 1

    avg_loss = total_loss / n_batches
    scheduler.step(avg_loss)

    if avg_loss < best_loss:
        best_loss  = avg_loss
        best_state = {k: v.clone() for k, v in model.state_dict().items()}

    if (epoch + 1) % 5 == 0 or epoch == 0:
        print(f"Epoch {epoch+1:3d}/{EPOCHS}  loss={avg_loss:.4f}  best={best_loss:.4f}")

model.load_state_dict(best_state)
print(f"\nBest checkpoint restored (loss={best_loss:.4f})")

# =========================
# 7. Evaluation
# =========================
model.eval()
all_preds, all_labels = [], []

with torch.no_grad():
    for X_batch, y_batch in test_loader:
        X_batch = X_batch.to(device)
        probs   = torch.sigmoid(model(X_batch))
        preds   = (probs >= THRESHOLD).float()
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(y_batch.numpy())

print(f"\nClassification Report  (threshold={THRESHOLD})")
print(classification_report(all_labels, all_preds,
                             target_names=["Benign", "Malicious"],
                             zero_division=0))

cm = confusion_matrix(all_labels, all_preds)
print("Confusion Matrix:")
print(cm)

tn, fp, fn, tp = cm.ravel()
print(f"\nTrue Negatives : {tn}")
print(f"False Positives: {fp}")
print(f"False Negatives: {fn}")
print(f"True Positives : {tp}")
print(f"Detection Rate : {tp / (tp + fn):.2%}" if (tp + fn) > 0 else "Detection Rate : N/A")

# =========================
# 8. Save Model
# =========================
torch.save(model.state_dict(), PATHS["model_lstm"])
print(f"\nModel saved -> {PATHS['model_lstm']}")