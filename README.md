# Credit Card Fraud Detection

Detecting fraudulent credit card transactions on a highly imbalanced dataset
(0.17% fraud) using SMOTE, Logistic Regression and XGBoost, with a simulated
real-time detection stream.

## Dataset
[Credit Card Fraud Detection (Kaggle)](https://www.kaggle.com/mlg-ulb/creditcardfraud)
284,807 transactions, 492 frauds. Features: Time, Amount, and 28 anonymized
PCA components (V1-V28). Download `creditcard.csv` and place it in `data/`.

## Approach
1. EDA: class distribution, Amount and Time analysis
2. Scaled Amount and Time with RobustScaler
3. Stratified 80/20 train-test split
4. Applied SMOTE on the **training set only** (to avoid data leakage)
5. Trained Logistic Regression and XGBoost
6. Evaluated with ROC-AUC, PR-AUC, confusion matrix, precision and recall
7. Simulated real-time detection on a stream of 520 test transactions

## Results (test set, 98 fraud cases)
| Model | ROC-AUC | PR-AUC | Fraud Precision | Fraud Recall |
|---|---|---|---|---|
| Logistic Regression | 0.971 | 0.724 | 0.059 | 0.918 |
| XGBoost | 0.981 | 0.872 | 0.737 | 0.857 |

**Key insight:** Logistic Regression catches slightly more fraud but raises
~1,400 false alarms, making it impractical. XGBoost gives a far better
precision-recall balance (~30 false alarms). Accuracy and ROC-AUC alone are
misleading on imbalanced data, so PR-AUC was used as the main metric.

![ROC and PR curves](images/roc_pr_curves.png)

## Real-time Simulation
A stream of 520 transactions (500 legit + 20 fraud) was passed one by one
through the XGBoost model: 20/20 frauds flagged, 0 false alarms, average
latency 4.4 ms per transaction. This is a small demo sample; the test-set
metrics above reflect true performance.

## Tech Stack
Python, pandas, scikit-learn, imbalanced-learn, XGBoost, matplotlib, seaborn

## How to run
pip install -r requirements.txt
Open `fraud_detection.ipynb` and run all cells.