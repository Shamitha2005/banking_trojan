# train_lstm.py

import torch
import torch.nn as nn
import torch.optim as optim
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix

# =========================
# Load Dataset
# =========================
df = pd.read_csv("Hybrid_dataset.csv")
df['class'] = df['class'].map({'B': 0, 'S': 1})

X = df.drop('class', axis=1).values
y = df['class'].values

num_features = X.shape[1]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

X_train = torch.tensor(X_train, dtype=torch.float32)
X_test = torch.tensor(X_test, dtype=torch.float32)
y_train = torch.tensor(y_train, dtype=torch.float32)
y_test = torch.tensor(y_test, dtype=torch.float32)

# =========================
# LSTM Model
# =========================
class LSTMModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.lstm = nn.LSTM(input_size=1, hidden_size=128, batch_first=True)
        self.fc = nn.Linear(128, 1)

    def forward(self, x):
        x = x.unsqueeze(-1)
        out, _ = self.lstm(x)
        out = out[:, -1, :]
        return self.fc(out).squeeze()

model = LSTMModel()
criterion = nn.BCEWithLogitsLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

# =========================
# Train
# =========================
for epoch in range(30):
    optimizer.zero_grad()
    output = model(X_train)
    loss = criterion(output, y_train)
    loss.backward()
    optimizer.step()
    print(f"Epoch {epoch+1}, Loss: {loss.item():.4f}")

# =========================
# Evaluate
# =========================
with torch.no_grad():
    preds = torch.sigmoid(model(X_test))
    preds = (preds >= 0.5).float()

print(classification_report(y_test, preds))
print(confusion_matrix(y_test, preds))

torch.save(model.state_dict(), "model_lstm.pth")
print("LSTM model saved.")