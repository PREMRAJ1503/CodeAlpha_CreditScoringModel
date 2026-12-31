# Credit Scoring Model – CodeAlpha ML Internship (Task 1)

Predicts whether a loan applicant is a **good** or **bad** credit risk from their financial history.
Built during the **CodeAlpha Machine Learning Internship** (1–30 December 2026).

## Dataset
German Credit data – 1,000 applicants, 20 attributes (checking account status, loan duration, credit history,
purpose, amount, savings, employment, age, housing, ...). Target `credit_risk`: 1 = good (700), 0 = bad (300).
File: `data/german_credit.csv`

## Approach
1. Exploratory analysis of the target, loan amount and duration
2. Feature engineering – `monthly_installment`, `amount_per_age`, `age_group`, `long_loan`
3. Preprocessing – scaling of numeric columns, one-hot encoding of categorical columns (scikit-learn `ColumnTransformer`)
4. Models – **Logistic Regression, Decision Tree, Random Forest** (class-balanced), 5-fold cross-validation
5. Tuning – `GridSearchCV` on the Random Forest
6. Evaluation – **Precision, Recall, F1-Score, ROC-AUC**, ROC curves, confusion matrix, feature importance

## Results (test set, 200 applicants)
| Model | CV ROC-AUC | Accuracy | Precision | Recall | F1-Score | Test ROC-AUC |
|---|---|---|---|---|---|---|
| Logistic Regression | 0.783 | 0.675 | 0.838 | 0.664 | 0.741 | 0.761 |
| Decision Tree | 0.713 | 0.625 | 0.835 | 0.579 | 0.684 | 0.675 |
| **Random Forest** | **0.797** | **0.740** | 0.824 | **0.800** | **0.812** | **0.790** |

Random Forest gave the best overall result. The tuned Random Forest (max_depth = 8, 200 trees) reached a test ROC-AUC of
0.787 and is saved as `models/credit_model.pkl`.

![ROC curves](images/roc_curves.png)
![Confusion matrix and feature importance](images/confusion_importance.png)

## Project structure
```
CodeAlpha_CreditScoringModel/
├── Credit_Scoring_Model.ipynb   # full code with outputs
├── data/german_credit.csv
├── images/                      # plots used in this README
├── models/credit_model.pkl      # trained model
├── requirements.txt
└── README.md
```

## How to run
```bash
pip install -r requirements.txt
jupyter notebook Credit_Scoring_Model.ipynb
```
Or open the notebook in Google Colab and upload the `data` folder.

## Tools
Python · Pandas · NumPy · Scikit-learn · Matplotlib · Seaborn · Joblib

**Author:** Prem Raj Selvam Kuppusamy · CodeAlpha ID: CA/DF1/444874
