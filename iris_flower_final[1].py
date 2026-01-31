# Iris Flower Classification using Machine Learning

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, classification_report
from sklearn.neighbors import KNeighborsClassifier

# -----------------------------
# 1. Load Dataset
# -----------------------------
data = pd.read_csv("Iris.csv")

print("First 5 rows of dataset:")
print(data.head())

# -----------------------------
# 2. Dataset Information
# -----------------------------
print("\nDataset Info:")
print(data.info())

# -----------------------------
# 3. Encode Target Labels
# -----------------------------
le = LabelEncoder()
data['species'] = le.fit_transform(data['species'])

# -----------------------------
# 4. Split Features and Target
# -----------------------------
X = data.drop('species', axis=1)
y = data['species']

# -----------------------------
# 5. Train-Test Split
# -----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# -----------------------------
# 6. Train Model (KNN)
# -----------------------------
model = KNeighborsClassifier(n_neighbors=5)
model.fit(X_train, y_train)

# -----------------------------
# 7. Prediction
# -----------------------------
y_pred = model.predict(X_test)

# -----------------------------
# 8. Model Evaluation
# -----------------------------
accuracy = accuracy_score(y_test, y_pred)
print("\nModel Accuracy:", accuracy * 100, "%")

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# -----------------------------
# 9. Visualization
# -----------------------------
sns.pairplot(data, hue="species")
plt.show()
