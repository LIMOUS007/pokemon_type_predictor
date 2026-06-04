import os
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.ensemble import GradientBoostingClassifier
from xgboost import XGBClassifier

df = pd.read_csv(os.path.join(os.path.dirname(os.path.abspath(__file__)), "pokedataset(1).csv"))
y = df["Type_1"]

drop_col = ["Type_2", "Egg_Group_2", "Past_Type", "id", "Name", "Type_1"]
dum_col = ["Is_Legendary", "Is_Mythical", "Egg_Group_1", "Generation"]

df["Has_Type_2"] = df["Type_2"].notna().astype(int)
df["BMI"] = df["Weight{kg}"] / (df["Height(m)"] ** 2 + 1e-5)
df["Offense"] = df["Attack"] + df["Sp.Atk"]
df["Defense_Index"] = df["Defense"] + df["Sp.Def"]
df["Offense_Defense_Ratio"] = df["Offense"] / (df["Defense_Index"] + 1)
df["Speed_Offense_Ratio"] = df["Speed"] / (df["Offense"] + 1)
df["Bulk"] = df["HP"] + df["Defense_Index"]
df["Special_Bias"] = df["Sp.Atk"] - df["Attack"]

df = pd.get_dummies(df, columns=dum_col)
df = df.drop(drop_col, axis=1)

le = LabelEncoder()
y_enc = le.fit_transform(y)

x = df
x_train, x_test, y_train, y_test = train_test_split(x, y_enc, random_state=42, test_size=0.2, stratify=y_enc)

log = Pipeline([
    ("scaler", StandardScaler()),
    ("clf", LogisticRegression(max_iter=5000, class_weight="balanced", C=0.5))
])
log.fit(x_train, y_train)
y_log = log.predict(x_test)

tree = DecisionTreeClassifier(max_depth=10, class_weight="balanced", random_state=42)
tree.fit(x_train, y_train)
y_tree = tree.predict(x_test)

ran = RandomForestClassifier(
    n_estimators=600,
    max_depth=20,
    min_samples_leaf=2,
    min_samples_split=5,
    class_weight="balanced",
    max_features="sqrt",
    random_state=42,
    n_jobs=-1)
ran.fit(x_train, y_train)
y_ran = ran.predict(x_test)

gb = GradientBoostingClassifier(
    n_estimators=400,
    learning_rate=0.05,
    max_depth=4,
    random_state=42
)
gb.fit(x_train, y_train)
y_gb = gb.predict(x_test)

xgb = XGBClassifier(
    n_estimators=500,
    max_depth=6,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    eval_metric="mlogloss",
    random_state=42,
    n_jobs=-1
)
xgb.fit(x_train, y_train)
y_xgb = xgb.predict(x_test)

def top2_acc(model, X, y_true):
    proba = model.predict_proba(X)
    top2 = np.argsort(proba, axis=1)[:, -2:]
    return np.mean([y_true[i] in top2[i] for i in range(len(y_true))])

print(y.value_counts())
print()
print("Accuracy log:   ", accuracy_score(y_test, y_log),  " | top-2:", top2_acc(log, x_test, y_test))
print("Accuracy tree:  ", accuracy_score(y_test, y_tree))
print("Accuracy ran:   ", accuracy_score(y_test, y_ran),  " | top-2:", top2_acc(ran, x_test, y_test))
print("Accuracy gb:    ", accuracy_score(y_test, y_gb),   " | top-2:", top2_acc(gb, x_test, y_test))
print("Accuracy xgb:   ", accuracy_score(y_test, y_xgb),  " | top-2:", top2_acc(xgb, x_test, y_test))
print()
print(classification_report(y_test, y_xgb, target_names=le.classes_))

# confusion matrix - Random Forest (best model)
cm = confusion_matrix(y_test, y_ran)
plt.figure(figsize=(14, 10))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=le.classes_, yticklabels=le.classes_)
plt.title("Confusion Matrix - Random Forest")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.xticks(rotation=45, ha="right")
plt.tight_layout()
plt.savefig(os.path.join(os.path.dirname(os.path.abspath(__file__)), "confusion_matrix.png"), dpi=150)
plt.show()

# feature importance
importances = pd.Series(ran.feature_importances_, index=x.columns)
importances.nlargest(15).sort_values().plot(kind="barh", figsize=(9, 6), color="#f28b30")
plt.title("Top 15 Feature Importances (Random Forest)")
plt.tight_layout()
plt.savefig(os.path.join(os.path.dirname(os.path.abspath(__file__)), "feature_importance.png"), dpi=150)
plt.show()
