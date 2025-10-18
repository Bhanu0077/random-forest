import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# 1️⃣ Load Dataset
df = pd.read_csv("C:\\CODE_DEX\\AI\\random-forest\\dataset.csv")

print("✅ Data Loaded Successfully!")
print("📏 Dataset Shape:", df.shape)
print(df.head(), "\n")

# 2️⃣ Handle Missing Values
df = df.dropna()  # or df.fillna(df.mean()) if numeric

# 3️⃣ Encode Categorical Columns (if any)
for col in df.columns:
    if df[col].dtype == 'object':
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col])

# 4️⃣ Separate Features and Target
# Replace 'target_column_name' with your actual target (example: 'placed' or 'TenYearCHD')
target_col = 'TenYearCHD' if 'TenYearCHD' in df.columns else df.columns[-1]
X = df.drop(target_col, axis=1)
y = df[target_col]

# 5️⃣ Scale Features (optional but helps)
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# 6️⃣ Split Data
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42
)

# 7️⃣ Train Random Forest Model
rf_model = RandomForestClassifier(
    n_estimators=200,
    max_depth=None,
    random_state=42,
    n_jobs=-1
)
rf_model.fit(X_train, y_train)

# 8️⃣ Predictions
y_pred = rf_model.predict(X_test)

# 9️⃣ Evaluation
print("🎯 Accuracy:", accuracy_score(y_test, y_pred))
print("\n📊 Confusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("\n📈 Classification Report:\n", classification_report(y_test, y_pred))

# 🔍 Feature Importance
importances = rf_model.feature_importances_
feature_names = X.columns
feat_imp = pd.Series(importances, index=feature_names).sort_values(ascending=False)

plt.figure(figsize=(10, 6))
sns.barplot(x=feat_imp, y=feat_imp.index, palette="viridis")
plt.title("Feature Importance (Random Forest)")
plt.xlabel("Importance Score")
plt.ylabel("Feature")
plt.show()

# 🧪 Predict on New Example (optional)
sample = [X.iloc[0].values]  # using first row as test input
sample_pred = rf_model.predict(sample)
print("\n🔮 Predicted Output for Sample Row:", sample_pred[0])
