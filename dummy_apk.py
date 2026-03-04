import pandas as pd

# Load dataset
df = pd.read_csv("Hybrid_dataset.csv")

# If class already mapped to 0/1:
# benign = df[df['class'] == 0]
# malware = df[df['class'] == 1]

# If still B/S:
benign = df[df['class'] == 'B']
malware = df[df['class'] == 'S']

# Remove class column
benign_features = benign.drop('class', axis=1)
malware_features = malware.drop('class', axis=1)

# Save 3 benign samples
benign_features.iloc[0].to_frame().T.to_csv("apk_safe_1.csv", index=False)
benign_features.iloc[1].to_frame().T.to_csv("apk_safe_2.csv", index=False)
benign_features.iloc[2].to_frame().T.to_csv("apk_safe_3.csv", index=False)

# Save 2 malware samples
malware_features.iloc[0].to_frame().T.to_csv("apk_danger_1.csv", index=False)
malware_features.iloc[1].to_frame().T.to_csv("apk_danger_2.csv", index=False)

print("New SAFE and DANGEROUS CSV files generated successfully.")