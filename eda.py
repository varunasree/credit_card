import pandas as pd

data = pd.read_csv("data/creditcard.csv")

print("Dataset shape:", data.shape)

print("\nFirst five transactions:")
print(data.head())

print("\nDataset information:")
print(data.info())

# Check missing values
print("\nMissing values:")
print(data.isnull().sum())

# Count legitimate and fraudulent transactions
print("\nTransaction distribution:")
print(data["Class"].value_counts())

# Calculate percentage distribution
print("\nPercentage distribution:")
print(data["Class"].value_counts(normalize=True) * 100)
import matplotlib.pyplot as plt
import seaborn as sns

plt.figure(figsize=(7, 5))

sns.countplot(x="Class", data=data)

plt.title("Legitimate vs Fraudulent Transactions")
plt.xlabel("Transaction Class")
plt.ylabel("Number of Transactions")

plt.xticks([0, 1], ["Legitimate", "Fraudulent"])

plt.show()