# Iris Flower Classification using Machine Learning

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, classification_report
from sklearn.neighbors import KNeighborsClassifier


data = pd.read_csv("Iris.csv")

print("First 5 rows of dataset:")
print(data.head())


print("\nDataset Info:")
print(data.info())


le = LabelEncoder()
data['species'] = le.fit_transform(data['species'])


X = data.drop('species', axis=1)
y = data['species']


X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)


model = KNeighborsClassifier(n_neighbors=5)
model.fit(X_train, y_train)


y_pred = model.predict(X_test)


accuracy = accuracy_score(y_test, y_pred)
print("\nModel Accuracy:", accuracy * 100, "%")

print("\nClassification Report:")
print(classification_report(y_test, y_pred))


sns.pairplot(data, hue="species")
plt.show()

