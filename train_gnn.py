# train_gnn.py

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

df = pd.read_csv("Hybrid_dataset.csv")
df['class'] = df['class'].map({'B': 0, 'S': 1})

X = df.drop('class', axis=1).values
y = df['class'].values
num_features = X.shape[1]

# Build correlation graph
corr = np.corrcoef(X.T)
threshold = 0.1
edges = []

for i in range(num_features):
    for j in range(num_features):
        if i != j and abs(corr[i][j]) > threshold:
            edges.append([i, j])

edge_index = torch.tensor(edges, dtype=torch.long).t().contiguous()

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

def create_graph_data(X, y):
    data_list = []
    for i in range(len(X)):
        node_features = torch.tensor(X[i], dtype=torch.float32).unsqueeze(1)
        label = torch.tensor([y[i]], dtype=torch.float32)
        data_list.append(Data(x=node_features, edge_index=edge_index, y=label))
    return data_list

train_loader = DataLoader(create_graph_data(X_train, y_train), batch_size=32, shuffle=True)
test_loader = DataLoader(create_graph_data(X_test, y_test), batch_size=32)

class GNNModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = GCNConv(1, 64)
        self.conv2 = GCNConv(64, 128)
        self.fc = nn.Linear(128, 1)

    def forward(self, x, edge_index, batch):
        x = torch.relu(self.conv1(x, edge_index))
        x = torch.relu(self.conv2(x, edge_index))
        x = global_mean_pool(x, batch)
        return self.fc(x).squeeze()

model = GNNModel()
criterion = nn.BCEWithLogitsLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

for epoch in range(30):
    total_loss = 0
    for batch in train_loader:
        optimizer.zero_grad()
        out = model(batch.x, batch.edge_index, batch.batch)
        loss = criterion(out, batch.y.squeeze())
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    print(f"Epoch {epoch+1}, Loss: {total_loss:.4f}")

torch.save(model.state_dict(), "model_gnn.pth")
print("GNN model saved.")