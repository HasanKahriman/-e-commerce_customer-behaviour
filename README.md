# E-Commerce Customer Behaviour

Analysis of 350 e-commerce customers and a model that predicts whether a customer will return (purchased within the last 30 days).

## Project structure

| Path | Content |
|---|---|
| `main.py` | Runs the whole pipeline |
| `src/` | Data cleaning, feature engineering, encoding, model training, charts, report |
| `analysis/` | Statistics and hypothesis test functions |
| `database/` | SQLite database and its manager class |
| `eda/data_analysis.ipynb` | Exploratory data analysis |
| `data/` | Raw, cleaned and feature-engineered data |
| `outputs/` | Model results and charts |

## How to run

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python main.py
```

On macOS or Linux, activate the environment with `source .venv/bin/activate`.

## Hypothesis test

H0: Customers with and without a discount spend the same amount on average.

| Group | Mean spend |
|---|---|
| With discount | 787.27 |
| Without discount | 903.49 |

p-value = 0.0026, so H0 is rejected.

## Model results

The data is split 80/20 with stratification. `days_since_last_purchase` defines the target, so it is not used as a feature.

| Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| KNN | 0.986 | 0.978 | 1.000 | 0.989 |
| Decision Tree | 0.986 | 0.978 | 1.000 | 0.989 |
| Random Forest | 0.986 | 0.978 | 1.000 | 0.989 |
| Logistic Regression | 0.971 | 0.957 | 1.000 | 0.978 |
| Naive Bayes | 0.971 | 0.957 | 1.000 | 0.978 |
| SVM | 0.971 | 0.957 | 1.000 | 0.978 |
| AdaBoost | 0.971 | 0.957 | 1.000 | 0.978 |

The test set has only 70 rows, so the differences between models are one prediction.

![Model comparison](outputs/model_comparison.png)

## Feature importance

According to the Random Forest model, the most important features are being unsatisfied, discount usage, total spend and average basket value.

![Feature importance](outputs/feature_importance.png)

## Limitations

Accuracy is very high (about 97%) because the classes in this dataset are almost perfectly separable. For example, no unsatisfied customer returned. The data also contains many near-identical customer profiles. Performance on real-world data would likely be lower.
