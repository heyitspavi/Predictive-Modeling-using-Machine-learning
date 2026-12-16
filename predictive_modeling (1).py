# Predictive Modeling Using Machine Learning
# Classification of Iris flowers using Random Forest

import os
import joblib
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# 1. Load dataset
data = pd.read_csv("iris_dataset.csv")
print("Dataset loaded successfully!")
print(data.head())

# 2. Separate input features and target
X = data.drop("species", axis=1)
y = data["species"]

# 3. Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 4. Build and train the model
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# 5. Make predictions
y_pred = model.predict(X_test)

# 6. Evaluate the model
accuracy = accuracy_score(y_test, y_pred)
print("\\nModel Accuracy: {:.2f}%".format(accuracy * 100))
print("\\nClassification Report:")
print(classification_report(y_test, y_pred))

# 7. Visualize the confusion matrix
cm = confusion_matrix(y_test, y_pred, labels=model.classes_)
plt.figure(figsize=(7, 5))
sns.heatmap(
    cm, annot=True, fmt="d", cmap="Blues",
    xticklabels=model.classes_, yticklabels=model.classes_
)
plt.xlabel("Predicted Label")
plt.ylabel("Actual Label")
plt.title("Confusion Matrix - Iris Classification")
plt.tight_layout()
plt.savefig("confusion_matrix.png")
plt.show()

# 8. Save the trained model
joblib.dump(model, "iris_random_forest_model.pkl")
print("\\nModel saved as iris_random_forest_model.pkl")
print("Project completed successfully!")
