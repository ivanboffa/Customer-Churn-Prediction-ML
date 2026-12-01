# Customer-Churn-Prediction-ML
Churn prediction and profit-based retention targeting for a meal-kit subscription service, comparing Logistic Regression, CART, Random Forest and Gradient Boosting in Python.

# 🍳 Who Is Leaving? Churn Prediction & Retention Targeting: The Plenzo Case

## Project Overview
**Plenzo** is a meal-kit subscription company losing on average **15.7% of its customers every month**. The retention team can send up to **800 free boxes** (€30 each) to at-risk customers, and about 1 in 3 of them stays after the offer. The question: *which customers active on 1 March 2026 will cancel, and how many boxes should Plenzo send to maximise profit?*

The project combines predictive modelling (who churns) with explanatory modelling (why they churn) and turns the predictions into a concrete, profit-optimised campaign. It was a group project for the *Data Science Methods* course (MSc Marketing Analytics & Data Science, University of Groningen).

## 🛠️ Methodological Workflow
The full pipeline is in [`plenzo_analysis.py`](plenzo_analysis.py):

* **Data Cleaning**: Removed 20 duplicates and fixed impossible values with business rules from the case (age 999, tenure > 60 months fixed using the price list, ratings on a 1–10 scale).
* **Feature Engineering**:
    * Missing ratings turned out not to be random (never-rated customers churn 22% vs 14%), so a **never-rated flag** was added instead of dropping rows.
    * Built a **promo phase** variable (months since the welcome discount ended), which revealed a non-linear churn peak that simple correlations missed.
    * Removed the exit-survey variable: it pushed the Gini from 0.74 to 0.92 only because it is part of the cancellation itself (**target leakage**).
    * Dropped price from the logit because of multicollinearity (VIF 45).
* **Modelling**: 75/25 estimation/validation split, with hyperparameters tuned by **5-fold cross-validation**:
    * Logistic Regression (full and **stepwise AIC**)
    * CART decision tree
    * Random Forest
    * Gradient Boosting
* **Validation**: Hit rate, confusion matrix, **Gini coefficient**, **top-decile lift**, lift curves and the share of churners captured in the top 16% (800 of 5,000 customers).
* **Business Evaluation**: Expected profit curve per number of boxes sent, with bootstrap ranges to check whether differences between models hold up.

## 📈 Key Findings
| Model | Gini | Top-decile lift | Churners in top 16% |
|---|---|---|---|
| Logit (stepwise AIC) | 0.737 | 4.63 | 54.8% |
| CART | 0.709 | 4.33 | 52.9% |
| Random Forest | 0.744 | 4.60 | 55.3% |
| **Gradient Boosting** | **0.757** | **4.74** | **57.0%** |

* **Churn Drivers** (odds ratios from the stepwise logit):
    * **5.4×** more likely to leave when the welcome discount ended 1–2 months ago (churn peaks at **46%** in that month).
    * **2.3×** more likely with a family box than with a duo box.
    * **1.75×** more likely for every delivery problem, **1.5×** for every skipped box.
    * About **half as likely** for app users and for every extra rating star.
* **Interactions**: Boosting picks up combinations the logit misses. Customers whose discount just ended, who skipped 2+ boxes and pay over €247/month churn at **78%**. Price matters mainly at the moment the discount ends.
* **Targeting Power**: Among the customers that boosting ranks as riskiest, **57% really leave**, against 15% when picking at random.

## 💡 Strategic Recommendations
* **Send 643 boxes, not 800**: expected profit of about **€11.4k**, keeping about 128 customers for €19,290 in boxes. Sending all 800 would earn about €500 less.
* **Use both models**: Boosting picks *who* gets the offer, and the logit explains the drivers to the retention team.
* **Act at the end of the discount**: the months right after the welcome promo are the critical moment for retention.
* **Run a control group**: keep a random group of at-risk customers without the offer, to measure the real effect of the box and test the 1-in-3 assumption.

## 📂 Repository Structure
```
├── plenzo_analysis.py        # Full pipeline: cleaning, features, 5 models, validation, profit, predictions
├── requirements.txt          # Package versions used
├── data/                     # Training (25,020 customers) and test (5,000 customers) data
├── figures/                  # Lift curves, profit curve, feature importances, decision tree, model comparison
├── outputs/                  # Final predictions: customer_id, churn_probability, send_offer
└── docs/                     # Presentation slides and written report
```

## ▶️ How to Run
```bash
pip install -r requirements.txt
python plenzo_analysis.py     # about 3 minutes, mostly the grid searches
```
Random seeds are fixed (1234 for the split and the bootstrap, 42 for cross-validation and all models), so the predictions file can be reproduced exactly.

## 💻 Tech Stack
* **Language**: Python 3.12
* **Key Libraries**: `pandas`, `numpy`, `scikit-learn`, `statsmodels`, `matplotlib`
