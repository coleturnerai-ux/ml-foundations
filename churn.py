import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.metrics import confusion_matrix

# 1: Load
df = pd.read_csv("churn_data.csv")

print("-- DATA OVERVIEW --")
df.info()

# 2: Fix TotalCharges
print("-- Toal Charges Inspection --")
print(df["TotalCharges"].head(10))
print(df["TotalCharges"].unique()[:10])
print("NaNs before:", df["TotalCharges"].isna().sum())

df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")

print("NaNs after to_numeric:", df["TotalCharges"].isna().sum())
# Fill NaNs (usually tenure == 0)
df.loc[df["TotalCharges"].isna(), "TotalCharges"] = 0
print("NaNs after fill:", df["TotalCharges"].isna().sum())
df[["TotalCharges"]].info()

# 3: Target check + convert target IN df (critical)
print("-- Check Churn Rates --")
print(df["Churn"].value_counts())
print(df["Churn"].value_counts(normalize=True))

df["Churn"] = df["Churn"].map({"Yes": 1, "No": 0})

# 4: Drop ID
df = df.drop("customerID", axis=1)

# 5: One-hot encode categoricals (Churn stays numeric now)
df = pd.get_dummies(df, drop_first=True)

# 6: Split
X = df.drop(columns=["Churn"])
y = df["Churn"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 7: Scale
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 8: Train + Evaluate
model = LogisticRegression(max_iter=1000, class_weight="balanced")
model.fit(X_train_scaled, y_train)

y_pred = model.predict(X_test_scaled)

print("Train Accuracy:", model.score(X_train_scaled, y_train))
print("Test Accuracy:", model.score(X_test_scaled, y_test))
print(classification_report(y_test, y_pred))
print(confusion_matrix(y_test, y_pred))
