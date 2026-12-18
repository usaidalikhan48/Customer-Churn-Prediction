import pandas as pd
from pathlib import Path
import warnings
warnings.filterwarnings("ignore")

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "dataset" / "Telco-Customer-Churn.csv"
df = pd.read_csv(DATA_PATH)
print(df.head())


print("Dataset Shape:", df.shape)
df.info()
print(df.describe())
print(df.isnull().sum())
print((df == " ").sum())
print(df[df["TotalCharges"] == " "][["customerID", "tenure", "MonthlyCharges", "TotalCharges"]])
import numpy as np
df["TotalCharges"] = df["TotalCharges"].replace(" ", np.nan)
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"])
df["TotalCharges"] = df["TotalCharges"].fillna(0)
print(df["TotalCharges"].isnull().sum())
print(df["TotalCharges"].dtype)
numerical_columns = df.select_dtypes(include="number").columns
categorical_columns = df.select_dtypes(include=["object", "category"]).columns
print(numerical_columns,categorical_columns)
print(df["Churn"].value_counts())
print(df["Churn"].value_counts(normalize=True)* 100)

# import matplotlib.pyplot as plt
# import seaborn as sns

# sns.countplot(data=df, x="Churn")
# plt.title("Customer Churn Distribution")
# plt.xlabel("Churn")
# plt.ylabel("Number of Customers")
# plt.show()

# sns.countplot(data=df, x="Contract", hue="Churn")
# plt.title("Customer Churn by Contract Type")
# plt.xlabel("Contract Type")
# plt.ylabel("Number of Customers")
# plt.show()

# fig, axes = plt.subplots(1, 3, figsize=(18, 5))

# sns.countplot(data=df, x="Contract", hue="Churn", ax=axes[0])
# axes[0].set_title("Contract vs Churn")

# sns.boxplot(data=df, x="Churn", y="tenure", ax=axes[1])
# axes[1].set_title("Tenure vs Churn")

# sns.boxplot(data=df, x="Churn", y="MonthlyCharges", ax=axes[2])
# axes[2].set_title("Monthly Charges vs Churn")

# plt.tight_layout()
# plt.show()

X = df.drop(columns=["customerID", "Churn"])
y = df["Churn"].map({"Yes": 1, "No": 0})

print("Features shape:", X.shape)
print("Target shape:", y.shape)
print(y.value_counts())


from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("Training data:", X_train.shape)
print("Testing data:", X_test.shape)

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

numerical_columns = X_train.select_dtypes(include="number").columns
categorical_columns = X_train.select_dtypes(include=["str", "object"]).columns

preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), numerical_columns),
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_columns)
    ]
)

X_train_processed = preprocessor.fit_transform(X_train)
X_test_processed = preprocessor.transform(X_test)

print("Training shape:", X_train_processed.shape)
print("Testing shape:", X_test_processed.shape)


from sklearn.linear_model import LogisticRegression
model = LogisticRegression(max_iter=1000)

model.fit(X_train_processed, y_train)
y_pred = model.predict(X_test_processed)

print(y_pred[:20])
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

print("Accuracy:", accuracy_score(y_test, y_pred))

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

model_balanced = LogisticRegression(
    max_iter=1000,
    class_weight="balanced"
)

model_balanced.fit(X_train_processed, y_train)

y_pred_balanced = model_balanced.predict(X_test_processed)

print("Accuracy:", accuracy_score(y_test, y_pred_balanced))
print(classification_report(y_test, y_pred_balanced))


from sklearn.tree import DecisionTreeClassifier

dt_model = DecisionTreeClassifier(
    random_state=42,
    class_weight="balanced"
)

dt_model.fit(X_train_processed, y_train)

dt_pred = dt_model.predict(X_test_processed)

print("Decision Tree Accuracy:", accuracy_score(y_test, dt_pred))
print(classification_report(y_test, dt_pred))

from sklearn.ensemble import RandomForestClassifier

rf_model = RandomForestClassifier(
    n_estimators=200,
    random_state=42,
    class_weight="balanced"
)

rf_model.fit(X_train_processed, y_train)

rf_pred = rf_model.predict(X_test_processed)

print("Random Forest Accuracy:", accuracy_score(y_test, rf_pred))
print(classification_report(y_test, rf_pred))

from sklearn.svm import SVC

svm_model = SVC(
    kernel="rbf",
    class_weight="balanced",
    random_state=42
)

svm_model.fit(X_train_processed, y_train)

svm_pred = svm_model.predict(X_test_processed)

print("SVM Accuracy:", accuracy_score(y_test, svm_pred))
print(classification_report(y_test, svm_pred))

import joblib

joblib.dump(model_balanced, BASE_DIR / "models" / "churn_model.pkl")
joblib.dump(preprocessor, BASE_DIR / "models" / "preprocessor.pkl")

print("Model and preprocessor saved successfully!")



from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

models = {
    "Logistic Regression": (y_pred, y_test),
    "Balanced Logistic Regression": (y_pred_balanced, y_test),
    "Decision Tree": (dt_pred, y_test),
    "Random Forest": (rf_pred, y_test),
    "SVM": (svm_pred, y_test)
}

for name, (predictions, actual) in models.items():
    print(f"\n{name}")
    print("Accuracy:", round(accuracy_score(actual, predictions), 4))
    print("Churn Precision:", round(precision_score(actual, predictions), 4))
    print("Churn Recall:", round(recall_score(actual, predictions), 4))
    print("Churn F1 Score:", round(f1_score(actual, predictions), 4))
