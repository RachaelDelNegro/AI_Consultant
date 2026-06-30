import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

# Load datasets
train_df = pd.read_csv("data/train.csv", low_memory=False)
test_df = pd.read_csv("data/test.csv", low_memory=False)

# Clean column names
train_df.columns = train_df.columns.str.strip()
test_df.columns = test_df.columns.str.strip()

# Strip whitespace from all string cells
train_df = train_df.apply(lambda col: col.str.strip() if col.dtype == "object" else col)
test_df = test_df.apply(lambda col: col.str.strip() if col.dtype == "object" else col)

# Columns that should be numeric
numeric_cols = [
    "CustomerID",
    "Age",
    "Tenure",
    "Usage Frequency",
    "Support Calls",
    "Payment Delay",
    "Total Spend",
    "Last Interaction",
    "Churn"
]

# Convert numeric columns
for col in numeric_cols:
    train_df[col] = pd.to_numeric(train_df[col], errors="coerce")
    test_df[col] = pd.to_numeric(test_df[col], errors="coerce")

# Remove rows with missing values
train_df = train_df.dropna()
test_df = test_df.dropna()

# print("\nTraining Shape After Cleaning:", train_df.shape)
# print("Testing Shape After Cleaning:", test_df.shape)

# # Check for missing values created during conversion
# print("\nMissing Values:")
# print(train_df[numeric_cols].isnull().sum())

# # Dataset info
# print("\nTraining Data Info:")
# print(train_df.info())

# # Churn distribution
# print("\nChurn Distribution:")
# print(train_df["Churn"].value_counts())

# # Preview cleaned data
# print("\nFirst 5 Rows:")
# print(train_df.head())

# Features and target
X_train = train_df.drop(columns=["CustomerID", "Churn"])
y_train = train_df["Churn"]

X_test = test_df.drop(columns=["CustomerID", "Churn"])
y_test = test_df["Churn"]

# One-hot encode categorical variables
X_train = pd.get_dummies(X_train)
X_test = pd.get_dummies(X_test)

# Align columns between train and test
X_train, X_test = X_train.align(X_test, join="left", axis=1, fill_value=0)

# Train model
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

model.fit(X_train, y_train)

## Prediction probabilities
probabilities = model.predict_proba(X_test)[:, 1]

# Default threshold
predictions = (probabilities >= 0.5).astype(int)

print("\nProbability Summary:")
print(pd.Series(probabilities).describe())

# Evaluation
# print("\nAccuracy:")
# print(accuracy_score(y_test, predictions))

# print("\nConfusion Matrix:")
# print(confusion_matrix(y_test, predictions))

# print("\nClassification Report:")
# print(classification_report(y_test, predictions))

# print("\nPrediction Distribution:")
# print(pd.Series(predictions).value_counts())

# print("\nActual Test Distribution:")
# print(y_test.value_counts())

# Feature importance
# feature_importance = pd.DataFrame({
#     "Feature": X_train.columns,
#     "Importance": model.feature_importances_
# })

# feature_importance = feature_importance.sort_values(
#     by="Importance",
#     ascending=False
# )

# print("\nTop 10 Features:")
# print(feature_importance.head(10))

# print("\nUnique Churn Values:")
# print(train_df["Churn"].unique())