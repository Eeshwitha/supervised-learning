# Employee Salary Prediction using Adult Census Dataset
# Classification: Income >50K or <=50K

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# ---------------------------
# 1. Load Dataset
# ---------------------------
df = pd.read_csv("adult.csv")

print("Dataset Shape:", df.shape)
print("\nFirst 5 Rows:\n", df.head())

# ---------------------------
# 2. Data Cleaning
# ---------------------------
# Replace '?' with NaN
df.replace("?", np.nan, inplace=True)

# Check missing values
print("\nMissing Values:\n", df.isnull().sum())

# Drop rows with missing values
df.dropna(inplace=True)

# ---------------------------
# 3. Target Variable Encoding
# ---------------------------
# Convert income to binary
df['income'] = df['income'].apply(lambda x: 1 if x.strip() == '>50K' else 0)

# ---------------------------
# 4. Separate Features & Target
# ---------------------------
X = df.drop('income', axis=1)
y = df['income']

# ---------------------------
# 5. Encode Categorical Features
# ---------------------------
label_encoders = {}
for col in X.select_dtypes(include='object').columns:
    le = LabelEncoder()
    X[col] = le.fit_transform(X[col])
    label_encoders[col] = le

# ---------------------------
# 6. Feature Scaling
# ---------------------------
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# ---------------------------
# 7. Train-Test Split
# ---------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42, stratify=y
)

# ---------------------------
# 8. Model Training
# ---------------------------
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

# ---------------------------
# 9. Model Evaluation
# ---------------------------
y_pred = model.predict(X_test)

print("\nAccuracy:", accuracy_score(y_test, y_pred))
print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))

