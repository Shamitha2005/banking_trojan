import torch
import torch.nn as nn
import pandas as pd
import numpy as np
import joblib
from torch_geometric.nn import GCNConv, global_mean_pool

# ==================================
# Load Dataset Structure
# ==================================
df = pd.read_csv("Hybrid_dataset.csv")
feature_columns = df.drop('class', axis=1).columns.tolist()
num_features = len(feature_columns)

# ==================================
# Define Hybrid Model (Same as Training)
# ==================================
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

        return output.squeeze(), lstm_embed, gnn_embed


# ==================================
# Load Trained Models
# ==================================
device = torch.device("cpu")

hybrid_model = HybridModel()
hybrid_model.load_state_dict(torch.load("model_combined.pth"))
hybrid_model.eval()

rf_model = joblib.load("model_random_forest.pkl")

# Load SAME graph used during training
edge_index = torch.load("edge_index.pt")

# ==================================
# Prediction Function
# ==================================
def predict(file_path):

    sample = pd.read_csv(file_path)

    # Ensure correct column order
    sample = sample[feature_columns]

    features = sample.values.astype(np.float32).flatten()

    # Reshape for GNN (nodes x 1 feature)
    x_tensor = torch.tensor(features).view(-1, 1)

    # All nodes belong to single graph
    batch = torch.zeros(num_features, dtype=torch.long)

    with torch.no_grad():
        logits, lstm_embed, gnn_embed = hybrid_model(
            x_tensor, edge_index, batch
        )

        prob = torch.sigmoid(logits).unsqueeze(0)

        meta_features = torch.cat(
            (lstm_embed, gnn_embed, prob.unsqueeze(1)), dim=1
        ).numpy()

        prediction = rf_model.predict(meta_features)
        probability = rf_model.predict_proba(meta_features)[0][1]

    if prediction[0] == 1:
        print(f"{file_path} → ⚠ DANGEROUS  | Confidence: {probability:.2f}")
    else:
        print(f"{file_path} → ✅ SAFE  | Confidence: {1 - probability:.2f}")


# ==================================
# Test Multiple Files
# ==================================
files = [
    "apk_safe_1.csv",
    "apk_safe_2.csv",
    "apk_safe_3.csv",
    "apk_danger_1.csv",
    "apk_danger_2.csv"
]

for f in files:
    predict(f)