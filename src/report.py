import pandas as pd

def generate_final_report(results: pd.DataFrame, matrices: dict):
    print("\n--- MODEL COMPARISON TABLE ---")
    print(results.sort_values("F1", ascending=False).to_string(index=False))
    print("\n--- CONFUSION MATRICES [[TN FP] [FN TP]] ---")
    for name,cm in matrices.items():
        print(name, cm.tolist())
    best = results.sort_values("F1", ascending=False).iloc[0]
    top_recall = results.sort_values("Recall", ascending=False).iloc[0]
    print(f"\nBest model (by F1): {best['Model']} (F1={best['F1']}, Accuracy={best['Accuracy']})")
    print(f"Model that best identifies returning customers (Recall): {top_recall['Model']} ({top_recall['Recall']})")
    results.to_csv("outputs/model_results.csv", index=False)
