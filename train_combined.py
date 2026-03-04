# train_combined.py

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
df = pd.read_csv("Hybrid_dataset.csv")
df['class'] = df['class'].map({'B': 0, 'S': 1})

X = df.drop('class', axis=1).values
y = df['class'].values

num_features = X.shape[1]

# =========================
# 2. Build Correlation Graph
# =========================
corr_matrix = np.corrcoef(X.T)
threshold = 0.1
edge_index = []

for i in range(num_features):
    for j in range(num_features):
        if i != j and abs(corr_matrix[i][j]) > threshold:
            edge_index.append([i, j])

edge_index = torch.tensor(edge_index, dtype=torch.long).t().contiguous()
torch.save(edge_index, "edge_index.pt")

# =========================
# 3. Train-Test Split
# =========================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

# =========================
# 4. Create Graph Data
# =========================
def create_graph_data(X, y):
    data_list = []
    for i in range(len(X)):
        node_features = torch.tensor(X[i], dtype=torch.float32).unsqueeze(1)
        label = torch.tensor([y[i]], dtype=torch.float32)
        data = Data(x=node_features, edge_index=edge_index, y=label)
        data_list.append(data)
    return data_list

train_loader = DataLoader(create_graph_data(X_train, y_train),
                          batch_size=32, shuffle=True)
test_loader = DataLoader(create_graph_data(X_test, y_test),
                         batch_size=32)

# =========================
# 5. Hybrid Model
# =========================
class HybridModel(nn.Module):
    def __init__(self):
        super(HybridModel, self).__init__()

        self.lstm = nn.LSTM(input_size=1, hidden_size=128, batch_first=True)

        self.gcn1 = GCNConv(1, 64)
        self.gcn2 = GCNConv(64, 128)

        self.fc1 = nn.Linear(256, 128)
        self.fc2 = nn.Linear(128, 1)

    def forward(self, x, edge_index, batch):

        batch_size = batch.unique().size(0)

        # LSTM branch
        lstm_input = x.view(batch_size, num_features, 1)
        lstm_out, _ = self.lstm(lstm_input)
        lstm_embed = lstm_out[:, -1, :]

        # GNN branch
        gnn_out = torch.relu(self.gcn1(x, edge_index))
        gnn_out = torch.relu(self.gcn2(gnn_out, edge_index))
        gnn_embed = global_mean_pool(gnn_out, batch)

        # Fusion
        combined = torch.cat((lstm_embed, gnn_embed), dim=1)
        fusion = torch.relu(self.fc1(combined))
        output = self.fc2(fusion)

        return output.squeeze()

device = torch.device("cpu")
model = HybridModel().to(device)

# Class imbalance handling
num_pos = (y_train == 1).sum()
num_neg = (y_train == 0).sum()
pos_weight = torch.tensor([num_neg / num_pos])

criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
optimizer = optim.Adam(model.parameters(), lr=0.001)

# =========================
# 6. Training Loop
# =========================
epochs = 30

for epoch in range(epochs):
    model.train()
    total_loss = 0

    for batch in train_loader:
        batch = batch.to(device)
        optimizer.zero_grad()

        logits = model(batch.x, batch.edge_index, batch.batch)
        loss = criterion(logits, batch.y.squeeze())

        loss.backward()
        optimizer.step()
        total_loss += loss.item()

    print(f"Epoch {epoch+1}/{epochs}, Loss: {total_loss:.4f}")

# =========================
# 7. Evaluation
# =========================
model.eval()
all_preds = []
all_labels = []

with torch.no_grad():
    for batch in test_loader:
        batch = batch.to(device)
        logits = model(batch.x, batch.edge_index, batch.batch)
        preds = torch.sigmoid(logits)
        preds = (preds >= 0.5).float()

        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(batch.y.cpu().numpy())

print("\nClassification Report:")
print(classification_report(all_labels, all_preds))

print("\nConfusion Matrix:")
print(confusion_matrix(all_labels, all_preds))

torch.save(model.state_dict(), "model_combined.pth")
print("\nHybrid model saved as model_combined.pth")