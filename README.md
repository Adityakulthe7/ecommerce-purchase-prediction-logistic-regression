# E-Commerce Customer Purchase Prediction Using Logistic Regression

**Student:** Aditya Kulthe | **Tool used:** Python (pandas, scikit-learn, matplotlib, seaborn) in a Jupyter notebook | **Algorithm:** Logistic Regression | **Company (case study):** ShopSmart

## 1. Project overview

ShopSmart, an online store, cannot tell in advance which website visitors will buy and which will leave without purchasing. This project builds a Logistic Regression classifier that predicts, from a customer's profile and browsing behaviour, whether a session ends in a purchase (1) or not (0). The results are meant for the management and marketing teams, who want to find likely buyers, understand what drives purchases and target campaigns better.

## 2. Dataset

* **File:** `data/ecommerce_purchase_prediction_10000.xls` (original, unedited). Despite the `.xls` extension it is a plain comma-separated text file, so it is loaded with `pd.read_csv`.
* **Size:** 10,000 customers x 19 columns, no duplicate rows or IDs.
* **Target:** `Purchase` (64.8% bought, 35.2% did not).
* **Features (17):** 12 numeric (`Age`, `Session_Duration_Min`, `Pages_Viewed`, `Products_Viewed`, `Cart_Items`, `Cart_Value_INR`, `Discount_Percent`, `Previous_Orders`, `Days_Since_Last_Visit`, `Email_Open_Rate`, `Customer_Rating`, `Returns_Last_Year`) and 5 categorical (`Gender`, `Device_Type`, `Traffic_Source`, `Membership_Type`, `Payment_Method`). `Customer_ID` is only an identifier and is not used for modelling.
* **How the brief was covered:** exploratory analysis, missing-value treatment, outlier handling, categorical encoding, feature scaling, model building, evaluation (Accuracy, Precision, Recall, F1, Confusion Matrix, ROC-AUC) and prediction for new customers are all in `notebook/ecommerce_purchase_prediction.ipynb`.

## 3. Data preparation

* **Checks done:**
  * Missing values: 2,514 empty cells across 11 columns (1.4% to 3.3% each), affecting 2,222 customers (22.2%).
  * Duplicates: none.
  * Data types and validity: 30 `Pages_Viewed` values were not whole numbers.
  * Outliers (IQR rule): for example a 227-minute session, a 148-page visit, a 99% discount, a 671-day gap since last visit and a cart worth ₹88,343.
  * Consistency: 2,105 customers have `Cart_Items = 0` but a positive `Cart_Value_INR`.
* **Treatment (and why):**

| Problem | Treatment | Reason |
|---|---|---|
| Missing numeric values | Median of the training set | Not distorted by the extreme values in these columns |
| Missing categorical values | Most frequent category (mode) | Keeps all rows; missing rows buy at the same rate as the rest |
| Non-integer page counts | Rounded | Page counts must be whole numbers |
| Outliers in 5 continuous columns | Capped at Q1 - 1.5 IQR and Q3 + 1.5 IQR | Limits their pull on the model without deleting customers |
| Categorical variables | One-hot encoding (first level dropped) | Categories have no natural order |
| Different feature scales | StandardScaler | Makes coefficients comparable and helps the optimiser |
| Empty cart with a cart value | Kept and flagged (`Empty_Cart_With_Value_Flag` in the cleaned file) | Cause unknown, so not altered |

* **Avoiding data leakage:** the data is split 80/20 (stratified) first. Medians, modes and outlier caps are learned from the training set only and then applied to the test set.
* **Cleaned dataset:** `data/cleaned_data.csv` (all 10,000 rows, no missing values, capped outliers). The original file in `data/` is untouched.

## 4. Metric definitions

* **Accuracy** = (TP + TN) / all customers: share of all predictions that are correct.
* **Precision** = TP / (TP + FP): of customers predicted to buy, the share who really buy.
* **Recall** = TP / (TP + FN): of customers who really buy, the share the model finds.
* **F1-score** = 2 x Precision x Recall / (Precision + Recall).
* **ROC-AUC:** probability that a randomly chosen buyer gets a higher predicted probability than a randomly chosen non-buyer (0.5 = guessing, 1.0 = perfect).
* **Odds ratio** = exp(coefficient): how many times the odds of purchase are multiplied for a one-standard-deviation rise in a feature (or for a category compared with the reference category).

## 5. Results preview

Test set (2,000 customers the model never saw), decision threshold 0.5:

| Accuracy | Precision | Recall | F1-score | ROC-AUC |
|---|---|---|---|---|
| 70.4% | 72.7% | 86.9% | 0.792 | 0.741 |

The model beats the 64.8% accuracy of always predicting "Purchase". Five-fold cross-validation gives an AUC of 0.728 (std 0.007), so the result is stable and not overfitted.

One-page results dashboard (full size: `screenshots/dashboard.png`, PDF version: `screenshots/dashboard.pdf`):

![Results dashboard](screenshots/dashboard.png)

Detailed charts from the notebook:

![Confusion matrix and ROC curve](screenshots/07_confusion_roc.png)
![Purchase rate by segment](screenshots/04_purchase_rate_by_category.png)
![Model coefficients](screenshots/08_coefficients.png)
![Lift by predicted-probability group](screenshots/10_lift_by_decile.png)

## 6. Key findings

1. **Cart size is the strongest driver of purchase.** The purchase rate rises from 50% with an empty cart to over 90% with five or more items, and each standard-deviation increase in `Cart_Items` multiplies the odds of purchase by 1.84.
2. **Loyal customers buy more.** Premium members buy 72.1% of the time, Regular members 66.1% and New members only 61.0%. After accounting for other factors, Premium customers have 1.72x and Regular customers 1.27x the odds of New customers.
3. **Engaged, recent visitors are more likely to buy.** Longer sessions, more pages and more products viewed each raise the odds by about 1.3x per standard deviation, while a longer gap since the last visit lowers them (odds ratio 0.81).
4. **Email brings the best-converting traffic.** Email visitors purchase 70.1% of the time, against 63.0% to 65.1% for paid ads, organic, social media and referral. Desktop and tablet users convert slightly better than mobile users (67% vs 64%). Gender, age and payment method have almost no effect.
5. **The model ranks customers well.** The 20% of customers with the highest predicted probability purchased at about 90%, against 65% on average, and the lowest 10% purchased at only 27.5%. The model is much better at spotting buyers (recall 87%) than non-buyers (recall 40%).

## 7. Recommendations

1. **Aim incentives at the middle of the ranking, not the top.** The top 20% by predicted probability already buy about 90% of the time, so discounts there mostly reduce margin. Customers in the middle bands (actual purchase rates of 56% to 73%) have room to be persuaded, so cart reminders and limited-time offers should target them first. Customers in the bottom 10% (27.5% purchase rate) should only get low-cost nurturing. The effect of this targeting should be confirmed with an A/B test.
2. **Help shoppers fill their carts.** Because cart size is the strongest signal and customers with 0 to 1 items buy only 50% to 60% of the time, product recommendations, bundles and free-shipping thresholds that encourage a second or third item are the most promising lever. Cart size shows association, not proof of cause, so this should also be tested before a full rollout.
3. **Invest in email and membership.** Email visitors convert best, and Premium and Regular members buy more than New customers. Growing the email list, running win-back emails for customers who have been away a long time, and offering New customers an incentive to join a membership tier all target the groups the model links with higher purchase probability.

## 8. How to use the dashboard

`screenshots/dashboard.png` (and the PDF copy) is a **static, one-page summary** of the results: KPI cards, purchase rate by cart size, membership and traffic source, confusion matrix, ROC curve, lift by customer group, the top drivers of purchase and the key insights. It has no slicers or filters. Every number on it is calculated by `dashboard/build_dashboard.py` from `data/cleaned_data.csv` and the saved model (nothing is typed in), and the KPI cards match `models/final_metrics.csv`. To regenerate it:

```bash
python dashboard/build_dashboard.py
```

## 9. How to run

```bash
pip install -r requirements.txt
jupyter notebook notebook/ecommerce_purchase_prediction.ipynb   # run all cells from top to bottom
```

The notebook already contains all outputs. To score new customers without re-running the notebook:

```python
import joblib, pandas as pd, numpy as np
bundle = joblib.load("models/purchase_model.joblib")
# keys: model (full Pipeline), cleaning_params (imputation values and outlier caps), num_cols, cat_cols
```

New data must be cleaned with `cleaning_params` (as the `clean()` function in the notebook does) before calling `bundle["model"].predict_proba`.

## 10. Limitations

* A ROC-AUC of 0.74 is moderate: each feature is only weakly related to purchase. A non-linear model (Random Forest, Gradient Boosting) could be tested to see whether feature interactions improve accuracy.
* At the 0.5 threshold the model wrongly predicts "Purchase" for 423 of 704 non-buyers. Raising the threshold increases precision (0.65 gives about 80%) at the cost of recall; the trade-off table is in the notebook.
* The cause of the 2,105 empty-cart-with-value rows is unknown and should be checked with the data team.
* The data has no dates, so seasonality and campaign effects cannot be studied. The coefficients describe associations, not proven causes.

## Repository structure

```
ecommerce-purchase-prediction-logistic-regression/
├── README.md
├── requirements.txt
├── data/
│   ├── ecommerce_purchase_prediction_10000.xls   (original, unedited)
│   └── cleaned_data.csv                          (after imputation and outlier capping)
├── notebook/
│   └── ecommerce_purchase_prediction.ipynb       (full analysis with outputs)
├── dashboard/
│   └── build_dashboard.py                        (generates the one-page results dashboard)
├── models/
│   ├── purchase_model.joblib                     (trained pipeline + cleaning rules)
│   └── final_metrics.csv
└── screenshots/
    ├── dashboard.png                             (one-page results dashboard)
    ├── dashboard.pdf                             (same dashboard as PDF)
    └── 01_... to 10_...png                       (10 charts used in the analysis)
```
