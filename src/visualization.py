import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.ensemble import RandomForestClassifier


def plot_feature_importance(X_train, y_train, feature_names):
    model = RandomForestClassifier(random_state=42).fit(X_train, y_train)
    importance = pd.Series(model.feature_importances_, index=feature_names).sort_values()
    importance.plot(kind="barh", figsize=(10, 6), color="steelblue")
    plt.title("Feature Importance (Random Forest)")
    plt.xlabel("Importance")
    plt.tight_layout()
    plt.savefig("outputs/feature_importance.png", dpi=120)
    plt.close()
    print("\n--- Feature importance ---\n", importance.sort_values(ascending=False).round(3))


def plot_model_results(results: pd.DataFrame):
    results.set_index("Model")[["Accuracy", "Precision", "Recall", "F1"]].plot(kind="bar", figsize=(10, 5))
    plt.title("Model Comparison")
    plt.ylim(0, 1.05)
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    plt.savefig("outputs/model_comparison.png", dpi=120)
    plt.close()
