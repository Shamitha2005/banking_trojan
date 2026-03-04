# classification_random_forest.py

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

# =========================
# 3. Train-Test Split
# =========================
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

train_loader = DataLoader(create_graph_data(X_train, y_train),
                          batch_size=32, shuffle=False)
test_loader = DataLoader(create_graph_data(X_test, y_test),
                         batch_size=32, shuffle=False)

# =========================
# 4. Load Hybrid Model
# =========================
class HybridModel(nn.Module):
    def __init__(self):
        super(HybridModel, self).__init__()

        self.lstm = nn.LSTM(1, 128, batch_first=True)
        self.gcn1 = GCNConv(1, 64)
        self.gcn2 = GCNConv(64, 128)
        self.fc1 = nn.Linear(256, 128)
        self.fc2 = nn.Linear(128, 1)

    def forward(self, x, edge_index, batch):

        batch_size = batch.unique().size(0)

        lstm_input = x.view(batch_size, num_features, 1)
        lstm_out, _ = self.lstm(lstm_input)
        lstm_embed = lstm_out[:, -1, :]

        gnn_out = torch.relu(self.gcn1(x, edge_index))
        gnn_out = torch.relu(self.gcn2(gnn_out, edge_index))
        gnn_embed = global_mean_pool(gnn_out, batch)

        combined = torch.cat((lstm_embed, gnn_embed), dim=1)
        fusion = torch.relu(self.fc1(combined))
        output = self.fc2(fusion)

        return output.squeeze(), lstm_embed, gnn_embed

device = torch.device("cpu")
model = HybridModel().to(device)
model.load_state_dict(torch.load("model_combined.pth"))
model.eval()

# =========================
# 5. Extract Hybrid Features
# =========================
def extract_features(loader):
    features_list = []
    labels_list = []

    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)

            logits, lstm_embed, gnn_embed = model(
                batch.x, batch.edge_index, batch.batch
            )

            probs = torch.sigmoid(logits).unsqueeze(1)
            combined_features = torch.cat(
                (lstm_embed, gnn_embed, probs), dim=1
            )

            features_list.append(combined_features.cpu())
            labels_list.append(batch.y.cpu())

    X_meta = torch.cat(features_list).numpy()
    y_meta = torch.cat(labels_list).numpy()

    return X_meta, y_meta

X_train_meta, y_train_meta = extract_features(train_loader)
X_test_meta, y_test_meta = extract_features(test_loader)

# =========================
# 6. Train Random Forest
# =========================
rf_model = RandomForestClassifier(
    n_estimators=200,
    max_depth=15,
    class_weight='balanced',
    random_state=42,
    n_jobs=-1
)

rf_model.fit(X_train_meta, y_train_meta)

# =========================
# 7. Evaluate
# =========================
y_pred = rf_model.predict(X_test_meta)

print("\nClassification Report (Hybrid + Random Forest):")
print(classification_report(y_test_meta, y_pred))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test_meta, y_pred))

joblib.dump(rf_model, "model_random_forest.pkl")
print("\nRandom Forest model saved as model_random_forest.pkl")