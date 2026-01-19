from sklearn.ensemble import RandomForestClassifier
import pickle

# Dummy feature dataset (for demo / basic implementation)
# Each row = extracted feature vector
X = [
    [1, 0, 1, 0, 1],   # Banking Trojan
    [1, 1, 1, 0, 1],   # Banking Trojan
    [0, 1, 0, 1, 0],   # Benign
    [0, 0, 0, 1, 0]    # Benign
]

# Labels
# 1 = Banking Trojan
# 0 = Benign App
y = [1, 1, 0, 0]

# Train model
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X, y)

# Save trained model
with open("model.pkl", "wb") as file:
    pickle.dump(model, file)

print("model.pkl created successfully")
