# Customer Churn Prediction: the Plenzo Case

Churn prediction and retention targeting for a meal-kit subscription service, written in Python. Group project for the course Data Science Methods (MSc Marketing Analytics & Data Science, University of Groningen, 2026).

**Result:** send 643 retention offers instead of the 800 budgeted, for an expected profit of about €11,400.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/key-result-dark.svg">
  <img src="figures/key-result-light.svg" width="640" alt="Bar chart: churn is about 13% during the welcome discount, 46% and 43% in the first two months after it ends, and below 9% afterwards.">
</picture>

## Problem

Plenzo, a meal-kit subscription company, loses on average 15.7% of its customers each month. The retention team can send up to 800 free boxes (€30 each) to customers at risk of leaving, and roughly one in three of them stays after receiving one. The task was to estimate, for each of the 5,000 customers active on 1 March 2026, the probability that they cancel in March, and to decide how many boxes to send.

## Data and preparation

The training set covers 25,020 customers with subscription, usage, satisfaction and demographic variables.

- Removed 20 duplicate records and corrected impossible values using the rules given in the case (age 999, tenure above 60 months, ratings on a 1–10 scale instead of 1–5).
- Missing meal ratings were not random: customers who never rated a meal churned at 22% against 14% for the others. Instead of dropping them, a never-rated indicator was added.
- Added a variable for the number of months since the welcome discount ended. Churn peaks at 46% in the first month after the discount, a pattern that a simple correlation with tenure does not show.
- Excluded the exit-survey variable. It raised the Gini from 0.74 to 0.92, but only because it is recorded as part of the cancellation itself.
- Left price out of the logistic regression because of multicollinearity (VIF 45).

## Models

The data was split 75/25 into estimation and validation samples, and tuning parameters were chosen with 5-fold cross-validation. Five models were compared: logistic regression (full and stepwise by AIC), a CART tree, a random forest and gradient boosting.

Because 85% of customers stay anyway, models were compared on how well they rank customers rather than on accuracy: Gini coefficient, top-decile lift, and the share of churners among the 800 highest-risk customers (top 16%).

| Model | Gini | Top-decile lift | Churners in top 16% |
|---|---|---|---|
| Logistic regression (stepwise) | 0.737 | 4.63 | 54.8% |
| CART | 0.709 | 4.33 | 52.9% |
| Random forest | 0.744 | 4.60 | 55.3% |
| Gradient boosting | 0.757 | 4.74 | 57.0% |

The differences are small and the bootstrapped profit ranges overlap. Gradient boosting was used to select customers; the logistic regression was kept to explain the drivers.

## Findings

Odds ratios from the stepwise logistic regression, compared with otherwise similar customers:

- 5.4 times more likely to leave when the welcome discount ended one to two months ago
- 2.3 times more likely with a family box than with a box for two
- 1.75 times more likely for each delivery problem, 1.5 times for each skipped box
- About half as likely for app users and for each additional rating star

The tree-based models also pick up interactions. Among customers whose discount just ended, who skipped two or more boxes and pay more than €247 a month, 78% leave. Price matters mostly at the moment the discount runs out.

## Recommendation

Send 643 boxes rather than the full 800. Under the case assumptions (a retained customer stays six months, an active customer is worth €40 a month, one in three saved), this gives an expected profit of about €11,400, retaining around 128 customers for €19,290 in boxes. Sending all 800 boxes would earn about €500 less.

We also recommended keeping a random control group of at-risk customers who do not receive the offer, so that the actual effect of the box, and the one-in-three assumption, can be measured.

## Repository

```
plenzo_analysis.py   full analysis: cleaning, features, models, validation, profit, predictions
requirements.txt     package versions used
data/                training data and test features
figures/             key chart, lift curves, profit curve, variable importance, decision tree, model comparison
outputs/             predictions: customer_id, churn_probability, send_offer
docs/                presentation slides and written report
```

To reproduce the results (about three minutes, mostly the grid searches):

```bash
pip install -r requirements.txt
python plenzo_analysis.py
```

Random seeds are fixed, so the predictions file is reproduced exactly.
