# -*- coding: utf-8 -*-
# Data Science Methods for MADS - Assignment 1 - Plenzo case
# Group 3_2
#
# Script structure follows the Titanic notebooks from Lecture 1 and 2:
#   Part 1  load data and descriptives
#   Part 2  data checks and cleaning
#   Part 3  exploration (churn rates per group)
#   Part 4  feature engineering + estimation / validation sample
#   Part 5  models: logit, stepwise logit, CART, random forest, boosting
#   Part 6  validation: hit rate, confusion matrix, TDL, Gini, lift curve
#   Part 7  business evaluation: expected profit of the campaign
#   Part 8  final model on all training data + predictions file
#
# The problem in data science terms:
#   unit of analysis : one customer active on 1 March 2026
#   target           : churn_next_month (1 = cancelled during March 2026)
#   model output     : predicted probability of churn per customer
#   evaluation       : ranking quality (Gini, top decile lift, churners in the
#                      top 16% = 800 of 5,000) and expected profit of the campaign,
#                      not the hit rate (85% of customers stay anyway)
#   decision rule    : offer to the customers with the highest churn probability,
#                      only if the expected profit is positive, max 800 offers
#
# Run from the repository root; the csv files are read from data/ (in Colab: mount Drive and set
# DATA_DIR to the folder with the files). Figures go to /figures.
#
# How the approach changed compared to our analysis plan (4 Nov):
#  - Plan: "removing missings". Data: missing ratings are not random, customers who
#    never rated churn more (22% vs 14%). So we kept them with a never_rated dummy and
#    filled the value with the median instead of deleting rows.
#  - Plan: "identifying outliers". Data: the extreme values were impossible values
#    (age 999, tenure 130 months, ratings on a 1-10 scale), so data errors, not
#    outliers. We fixed them with rules from the case (and the price list for tenure).
#  - Plan: correlations. Correlation of tenure with churn is only -0.15, but churn per
#    month since the discount ended shows a peak of 46%. Correlations miss this
#    non-linear pattern, so we used churn rates per group.
#  - Plan: PCA/EFA and clustering. Not done: there are few variables, they are easy
#    to interpret, and we have a labelled outcome, so supervised models answer the
#    question directly. The "segment" follows from the profile of the customers the
#    model selects. Variable selection was done with stepwise AIC (Lecture 2).
#  - Plan: "which segment should Plenzo target". We changed this to which individual
#    customers and how many, with an expected profit rule, because the budget is per
#    offer (800) and the plan had no evaluation criterion or decision rule yet.
#  - Not in the plan: exit_survey_started turned out to be leakage and was removed.
#
# Use of AI: Claude (Claude Code) was used for data checks, translating our R
# cleaning script to Python following the course notebooks, and checking the script
# against the grading rubric. See the AI paragraph in the report for tasks and prompts.

# %%
# Part 1 ---------------------------------------------------------------

# Import necessary packages
import os
import numpy as np
import pandas as pd
import statsmodels.api as sm
import matplotlib
matplotlib.use("Agg")  # save plots to file instead of showing them
import matplotlib.pyplot as plt

from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.metrics import confusion_matrix, accuracy_score, roc_auc_score

os.makedirs("figures", exist_ok=True)
pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 20)

# Open Plenzo data
# train = customers with the outcome, test = 5,000 customers Sofia wants a recommendation for
DATA_DIR = "data"  # e.g. "/content/drive/MyDrive/DSM/Plenzo" in Colab
train_raw = pd.read_csv(os.path.join(DATA_DIR, "plenzo_churn_train.csv"))
test_raw = pd.read_csv(os.path.join(DATA_DIR, "plenzo_churn_test_features.csv"))

print(train_raw.shape, test_raw.shape)
print(train_raw.head())

# %%
# Get descriptives
print(train_raw.describe().T)
print(train_raw.isna().sum())
print("Churn rate in training data:", round(train_raw["churn_next_month"].mean(), 4))

# %%
# Part 2: data checks ----------------------------------------------------
# The data team did not check the data, so we check every variable against
# what the case tells us. We count the problems in train AND test.

def data_checks(df, name):
    print("\n----", name, "----")
    print("exact duplicate rows:     ", df.duplicated().sum())
    print("duplicate customer_id:    ", df["customer_id"].duplicated().sum())
    # Plenzo started March 2021, snapshot is 1 March 2026 -> max 60 months
    print("tenure > 60 months:       ", (df["tenure_months"] > 60).sum())
    # customers must be 18+, ages above 100 are not realistic
    print("age < 18 or > 100:        ", ((df["age"] < 18) | (df["age"] > 100)).sum())
    print("age missing:              ", df["age"].isna().sum())
    # ratings are on a 1-5 star scale
    print("rating > 5:               ", (df["avg_meal_rating"] > 5).sum())
    print("rating missing (never rated):", df["avg_meal_rating"].isna().sum())
    # duo box = 2 people, family box = households of 3-5
    print("duo box with household > 2:", ((df["box_size"] == "duo") & (df["household_size"] > 2)).sum())
    print("family box with household < 3:", ((df["box_size"] == "family") & (df["household_size"] < 3)).sum())
    # a weekly box: max 13 boxes in 3 months
    print("boxes skipped > 13:       ", (df["boxes_skipped_last3m"] > 13).sum())
    # promo should only be active during the first 2/3/4 months
    promo_length = df["signup_channel"].map({"referral": 2, "influencer_code": 4,
                                             "organic": 3, "paid_social": 3})
    print("promo active but should have ended:",
          ((df["promo_active"] == 1) & (df["tenure_months"] > promo_length)).sum())
    print("promo not active but should be:    ",
          ((df["promo_active"] == 0) & (df["tenure_months"] <= promo_length)).sum())

data_checks(train_raw, "train")
data_checks(test_raw, "test")

# Category values: same and valid in train and test? (no unknown levels in test)
for col in ["box_size", "menu_type", "signup_channel", "urban_area", "favorite_cuisine",
            "signup_weekday", "meals_per_week", "uses_app", "promo_active"]:
    print(col, sorted(train_raw[col].unique()), "| same in test:",
          set(test_raw[col].unique()) == set(train_raw[col].unique()))

# Price check: the regular price should depend on box size, meals per week, menu and
# the signup period (price increases in January 2023 and January 2025).
# Signup period from tenure: <=14 months = 2025 or later, 15-38 = 2023-2024, >=39 = before 2023
price_check = train_raw.drop_duplicates().copy()
price_check["signup_period"] = np.select([price_check["tenure_months"] <= 14,
                                          price_check["tenure_months"] <= 38],
                                         ["2025+", "2023-24"], "before 2023")
price_check["price_ratio"] = (price_check["monthly_price"] /
                              price_check.groupby(["box_size", "meals_per_week"])["monthly_price"].transform("max")).round(2)
print(pd.crosstab(price_check["price_ratio"], [price_check["signup_period"], price_check["menu_type"]]))
# Result: classic 2025+ = 1.00, classic 2023-24 = 0.96, classic before 2023 = 0.92, veggie
# about 7% cheaper in every period. So the price follows the rules and mainly tells us
# WHEN someone signed up. Only 29 customers do not fit, and these are exactly 29 of the
# 32 customers with an impossible tenure (> 60). Their price says they signed up in
# 2023-24 or 2025, so the tenure value is wrong, not the price:
print(price_check.loc[price_check["tenure_months"] > 60].groupby(["menu_type", "price_ratio"]).size())

# %%
# Look at the impossible values themselves
print(train_raw.loc[train_raw["tenure_months"] > 60, "tenure_months"].sort_values().values)
print(train_raw.loc[(train_raw["age"] < 18) | (train_raw["age"] > 100), "age"].value_counts())
print(train_raw.loc[train_raw["avg_meal_rating"] > 5, "avg_meal_rating"].describe())
print(pd.crosstab(train_raw["household_size"], train_raw["box_size"]))

# Is exit_survey_started a usable predictor?
print(train_raw.groupby("exit_survey_started")["churn_next_month"].agg(["count", "mean"]))
# 87% of customers who started the exit survey churn vs 5% of the rest.
# The survey is only shown when a customer cancels, so a started survey means the
# customer has already started cancelling. It does not predict churn, it IS (the start
# of) churn. A model with it would mostly find people who already decided to leave,
# which is too late for Sofia's goal of acting before customers leave. So it is
# treated as leakage and NOT used as a predictor (see the check in Part 5a).

# %%
# Cleaning decisions (same function for train and test):
#  - duplicates: 20 exact copies in train -> remove (test has none)
#  - tenure > 60: impossible (company is 60 months old). 32 rows in train, 3 in test.
#    The price shows the signup period, so we set tenure to the middle of that period
#    (2025+ and no promo anymore: 10, 2023-24: 26, before 2023: 50). All these
#    customers are past their discount, so their promo phase stays the same.
#  - age < 18 or > 100: impossible / typing errors (0, 999, 150, 12 ...) -> missing
#  - rating > 5: these look like answers on a 1-10 scale -> divide by 2
#  - household_size: duplicate information of box_size and has impossible
#    combinations (duo with 6-9 people) -> not used as predictor
#  - promo_active mismatches (38): kept as recorded, we use our own promo timing
#    variable based on tenure and channel (see Part 4)
#  - exit_survey_started: leakage -> dropped

# Promo check in the report: does promo_active match the discount rules?
_cleaned = train_raw.drop_duplicates()
_len = _cleaned["signup_channel"].map({"referral": 2, "influencer_code": 4, "organic": 3, "paid_social": 3})
_should = (_cleaned["tenure_months"] <= _len).astype(int)
print("promo_active vs rule (rows = actual, columns = expected):")
print(pd.crosstab(_cleaned["promo_active"], _should))
print("rows that match the rule:", int((_cleaned["promo_active"] == _should).sum()),
      "| mismatch:", int((_cleaned["promo_active"] != _should).sum()))
# Correlation of tenure with churn (report: only about -0.15)
print("corr(tenure, churn):", round(_cleaned["tenure_months"].corr(_cleaned["churn_next_month"]), 3))

# highest (= newest, classic) price per box size and meals per week, from the price list
# in the training data; used to find the signup period from the price
max_price = train_raw.groupby(["box_size", "meals_per_week"])["monthly_price"].max()

def signup_period_from_price(df):
    ratio = df["monthly_price"] / df.set_index(["box_size", "meals_per_week"]).index.map(max_price).values
    # veggie is about 7% cheaper: put it on the classic scale first
    ratio = np.where(df["menu_type"] == "veggie", ratio / 0.93, ratio)
    return np.select([ratio >= 0.98, ratio >= 0.94], ["2025+", "2023-24"], "before 2023")

def clean_plenzo(df):
    df = df.drop_duplicates().copy()
    wrong_tenure = df["tenure_months"] > 60
    period = signup_period_from_price(df)
    middle_of_period = pd.Series(period, index=df.index).map({"2025+": 10, "2023-24": 26, "before 2023": 50})
    df.loc[wrong_tenure, "tenure_months"] = middle_of_period[wrong_tenure]
    df.loc[(df["age"] < 18) | (df["age"] > 100), "age"] = np.nan
    df.loc[df["avg_meal_rating"] > 5, "avg_meal_rating"] = df["avg_meal_rating"] / 2
    df = df.drop(columns=["household_size", "exit_survey_started"])
    return df

train = clean_plenzo(train_raw)
test = clean_plenzo(test_raw)
print(train.shape, test.shape)  # 25000 and 5000 rows

# %%
# Part 3: exploration ----------------------------------------------------
# churn rate per group, to see which variables matter and in what shape

def churn_by(df, var):
    print(df.groupby(var)["churn_next_month"].agg(n="count", churn_rate="mean").round(3), "\n")

promo_length_map = {"referral": 2, "influencer_code": 4, "organic": 3, "paid_social": 3}
explore = train.copy()
explore["months_since_promo_end"] = explore["tenure_months"] - explore["signup_channel"].map(promo_length_map)
explore["never_rated"] = explore["avg_meal_rating"].isna().astype(int)

churn_by(explore, explore["months_since_promo_end"].clip(-3, 8))
churn_by(explore, explore["boxes_skipped_last3m"].clip(upper=6))
churn_by(explore, explore["delivery_issues_last3m"].clip(upper=3))
churn_by(explore, explore["service_contacts_last3m"].clip(upper=4))
churn_by(explore, "never_rated")
churn_by(explore, "uses_app")
churn_by(explore, "signup_channel")
churn_by(explore, "box_size")
churn_by(explore, "meals_per_week")
churn_by(explore, "menu_type")
churn_by(explore, "urban_area")
churn_by(explore, "favorite_cuisine")
churn_by(explore, "signup_weekday")

# Plot: churn by months since the intro discount ended (strongest pattern)
plot_df = explore.groupby(explore["months_since_promo_end"].clip(-3, 12))["churn_next_month"].mean()
plt.figure(figsize=(8, 4))
plt.bar(plot_df.index, plot_df.values)
plt.axvline(0.5, color="gray", linestyle="--")
plt.xlabel("Months since introductory discount ended (<=0 = still on discount)")
plt.ylabel("Churn rate in March 2026")
plt.title("Churn peaks 1-2 months after the discount ends")
plt.tight_layout()
plt.savefig("figures/churn_by_promo_timing.png", dpi=150)
plt.close()

# %%
# Part 4: feature engineering ----------------------------------------------
# Missing values are filled with the median. The medians are learned on the
# data used for estimation only, and then applied to the other data (like the
# StandardScaler in the ANN template: fit on training data only).

def get_medians(df):
    return {"age": df["age"].median(), "avg_meal_rating": df["avg_meal_rating"].median()}

def make_features(df, medians):
    df = df.copy()
    # promo timing: the discount lasts 2 (referral), 4 (influencer) or 3 months
    df["months_since_promo_end"] = df["tenure_months"] - df["signup_channel"].map(promo_length_map)
    # the churn rate is not linear in this variable (peak right after the end),
    # so for the logit we make phase dummies (reference = still on discount)
    df["promo_ended_1_2m"] = df["months_since_promo_end"].between(1, 2).astype(int)
    df["promo_ended_3_5m"] = df["months_since_promo_end"].between(3, 5).astype(int)
    df["promo_ended_6plus"] = (df["months_since_promo_end"] >= 6).astype(int)
    # signup period (price list): reference = signed up in 2025 or later
    df["signup_2023_24"] = df["tenure_months"].between(15, 38).astype(int)
    df["signup_before_2023"] = (df["tenure_months"] >= 39).astype(int)
    # missing dummies first, then fill (same idea as age_missing in Titanic)
    df["never_rated"] = df["avg_meal_rating"].isna().astype(int)
    df["age_missing"] = df["age"].isna().astype(int)
    df["avg_meal_rating"] = df["avg_meal_rating"].fillna(medians["avg_meal_rating"])
    df["age"] = df["age"].fillna(medians["age"])
    # dummies for categorical variables (first category is the reference)
    df = pd.get_dummies(df, columns=["box_size", "menu_type", "signup_channel", "urban_area",
                                     "favorite_cuisine", "signup_weekday"],
                        drop_first=True, dtype=int)
    # promo_active is almost the same as "not ended yet" (99.8% equal) -> drop to avoid
    # two versions of the same thing in the logit
    df = df.drop(columns=["promo_active"])
    return df

# Out of sample validation ------------------------------------------------
# Get a 75% estimation sample and 25% validation sample (as in Lecture 1)
np.random.seed(1234)
train["estimation_sample"] = np.random.binomial(1, 0.75, size=len(train))

est_raw = train[train["estimation_sample"] == 1]
val_raw = train[train["estimation_sample"] == 0]

medians_est = get_medians(est_raw)
estimation_sample = make_features(est_raw, medians_est)
validation_sample = make_features(val_raw, medians_est)

print(estimation_sample.shape, validation_sample.shape)
print("churn est:", estimation_sample["churn_next_month"].mean().round(4),
      "churn val:", validation_sample["churn_next_month"].mean().round(4))

target = "churn_next_month"
not_predictors = ["customer_id", target, "estimation_sample"]
all_features = [c for c in estimation_sample.columns if c not in not_predictors]
print(len(all_features), all_features)

y_est = estimation_sample[target]
y_val = validation_sample[target]

# %%
# Part 5a: Logistic regression (full model, Lecture 1) ----------------------
# For the logit we leave out the raw months_since_promo_end and tenure_months
# because the phase dummies already describe the promo timing (otherwise very
# high correlation between them). We also leave out monthly_price: it is almost
# completely determined by box size, meals per week, menu and signup period (VIF of 45
# when we include it, see the check below), so its coefficient cannot be interpreted.
# The signup period dummies carry the same information in a clear way (we tested both,
# see "price check" below: same Gini on validation, lower AIC without price).
logit_features = [c for c in all_features if c not in ["months_since_promo_end", "tenure_months", "monthly_price"]]

# NB: the Titanic script used .astype(int); we use float, otherwise age and
# avg_meal_rating would be cut to whole numbers.
X = sm.add_constant(estimation_sample[logit_features].astype(float))
logistic_regression1 = sm.Logit(y_est, X).fit(disp=0)
print(logistic_regression1.summary())

X_validation = sm.add_constant(validation_sample[logit_features].astype(float))
predictions_logit = logistic_regression1.predict(X_validation)

# Odds ratios for interpretation
odds = pd.DataFrame({"coef": logistic_regression1.params,
                     "odds_ratio": np.exp(logistic_regression1.params),
                     "p_value": logistic_regression1.pvalues}).round(3)
print(odds)

# Multicollinearity check (VIF): first with monthly_price added, to show why we left it
# out, then for the model we actually use (all VIFs should be low)
from statsmodels.stats.outliers_influence import variance_inflation_factor
X_vif = estimation_sample[logit_features + ["monthly_price"]].astype(float)
vif = pd.Series([variance_inflation_factor(sm.add_constant(X_vif).values, i + 1) for i in range(X_vif.shape[1])],
                index=X_vif.columns).sort_values(ascending=False)
print("VIF with monthly_price (top 5):\n", vif.head(5).round(1))
X_vif = X.drop(columns=["const"])
vif = pd.Series([variance_inflation_factor(X.values, i + 1) for i in range(X_vif.shape[1])],
                index=X_vif.columns).sort_values(ascending=False)
print("VIF final logit (top 5):\n", vif.head(5).round(1))

# Price check: logit WITH monthly_price, compared with the model we use
logit_price = sm.Logit(y_est, sm.add_constant(estimation_sample[logit_features + ["monthly_price"]].astype(float))).fit(disp=0)
pred_price = logit_price.predict(sm.add_constant(validation_sample[logit_features + ["monthly_price"]].astype(float)))
print("Logit WITHOUT price: Gini", round(2 * roc_auc_score(y_val, predictions_logit) - 1, 3), "AIC", round(logistic_regression1.aic, 1))
print("Logit WITH price:    Gini", round(2 * roc_auc_score(y_val, pred_price) - 1, 3), "AIC", round(logit_price.aic, 1))

# Leakage check: what happens if we WOULD use exit_survey_started?
exit_survey = train_raw.drop_duplicates().set_index("customer_id")["exit_survey_started"]
leak_est = est_raw["customer_id"].map(exit_survey).values
leak_val = val_raw["customer_id"].map(exit_survey).values
X_leak = X.assign(exit_survey_started=leak_est)
X_leak_val = X_validation.assign(exit_survey_started=leak_val)
logit_leak = sm.Logit(y_est, X_leak).fit(disp=0)
print("Gini logit WITHOUT exit survey:", round(2 * roc_auc_score(y_val, predictions_logit) - 1, 3))
print("Gini logit WITH exit survey:   ", round(2 * roc_auc_score(y_val, logit_leak.predict(X_leak_val)) - 1, 3))
# The model looks much better, but only because it partly uses the outcome itself.

# %%
# Part 5b: Forward stepwise logistic regression using AIC (Lecture 2) ---------
# Same function as in the Lecture 2 notebook, only .astype(float) instead of int.

def forward_selection(data, response, criterion="AIC"):
    initial_features = []
    remaining_features = list(data.columns)
    best_score = float("inf")
    selected_model = None
    best_features_set = []

    while True:
        scores = []
        if not remaining_features:
            break
        for feature in remaining_features:
            current_candidate_features = initial_features + [feature]
            X_candidate = sm.add_constant(data[current_candidate_features].astype(float))
            try:
                model = sm.Logit(response, X_candidate).fit(disp=0, maxiter=100)
                score = model.aic if criterion == "AIC" else model.bic
                scores.append((score, feature, model))
            except Exception as e:
                print(f"Warning: model failed for {current_candidate_features}: {e}")
                continue
        if not scores:
            break
        scores.sort(key=lambda x: x[0])
        best_new_score, best_feature, best_new_model = scores[0]
        if best_new_score < best_score:
            best_score = best_new_score
            initial_features.append(best_feature)
            remaining_features.remove(best_feature)
            selected_model = best_new_model
            best_features_set = list(initial_features)
        else:
            break
    return selected_model, best_features_set

stepwise_model, stepwise_features = forward_selection(estimation_sample[logit_features], y_est, criterion="AIC")
print("Selected features (in order of entry):", stepwise_features)
print("Dropped by stepwise:", [f for f in logit_features if f not in stepwise_features])
print(stepwise_model.summary())

predictions_stepwise = stepwise_model.predict(
    sm.add_constant(validation_sample[stepwise_features].astype(float)))

# %%
# Part 5c: CART tree (Lecture 2) ----------------------------------------------
# Trees can find the non-linear promo pattern themselves, so they get the raw
# tenure and months_since_promo_end as well.
# Tree size is tuned with 5-fold cross-validation INSIDE the estimation sample,
# so the validation sample is only used once, for the final comparison.
X_est = estimation_sample[all_features]
X_val = validation_sample[all_features]

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

cart_grid = GridSearchCV(
    DecisionTreeClassifier(criterion="gini", random_state=42),
    param_grid={"max_depth": [3, 4, 5, 6, 8], "min_samples_leaf": [25, 50, 100]},
    scoring="roc_auc", cv=cv)
cart_grid.fit(X_est, y_est)
print("CART best parameters:", cart_grid.best_params_, "CV AUC:", round(cart_grid.best_score_, 4))
cart_model = cart_grid.best_estimator_
predictions_cart = cart_model.predict_proba(X_val)[:, 1]

# Visualize a small version of the tree (depth 3) for the report/presentation
cart_small = DecisionTreeClassifier(criterion="gini", max_depth=3, min_samples_leaf=50, random_state=42)
cart_small.fit(X_est, y_est)
plt.figure(figsize=(22, 9))
plot_tree(cart_small, feature_names=X_est.columns, class_names=["Stay", "Churn"],
          filled=True, proportion=True, fontsize=9)
plt.savefig("figures/cart_tree_depth3.png", dpi=120, bbox_inches="tight")
plt.close()

# %%
# Part 5d: Random forest (Lecture 3) --------------------------------------------
# max_features = "sqrt": at each split a random set of sqrt(#variables), as on the slides
rf_grid = GridSearchCV(
    RandomForestClassifier(n_estimators=500, max_features="sqrt", random_state=42, n_jobs=-1),
    param_grid={"min_samples_leaf": [5, 20, 50], "max_depth": [None, 10]},
    scoring="roc_auc", cv=cv)
rf_grid.fit(X_est, y_est)
print("RF best parameters:", rf_grid.best_params_, "CV AUC:", round(rf_grid.best_score_, 4))
rf_model = rf_grid.best_estimator_
predictions_rf = rf_model.predict_proba(X_val)[:, 1]

# %%
# Part 5e: Boosting (Lecture 2) ---------------------------------------------------
# Sequence of small trees, each one focusing on what the previous trees got wrong
gb_grid = GridSearchCV(
    GradientBoostingClassifier(random_state=42),
    param_grid={"n_estimators": [100, 300], "learning_rate": [0.05, 0.1], "max_depth": [2, 3]},
    scoring="roc_auc", cv=cv)
gb_grid.fit(X_est, y_est)
print("Boosting best parameters:", gb_grid.best_params_, "CV AUC:", round(gb_grid.best_score_, 4))
gb_model = gb_grid.best_estimator_
predictions_gb = gb_model.predict_proba(X_val)[:, 1]

# %%
# Part 6: validation (metrics from Lecture 1) -----------------------------------

def calculate_gini(y_true, y_pred):
    # Gini coefficient is 2 * AUC - 1
    return 2 * roc_auc_score(y_true, y_pred) - 1

def top_lift(y_true, y_pred, share):
    df = pd.DataFrame({"true": np.asarray(y_true), "pred": np.asarray(y_pred)})
    df = df.sort_values(by="pred", ascending=False)
    top = df.head(int(len(df) * share))
    return top["true"].mean() / df["true"].mean(), top["true"].mean()

# 800 offers for 5,000 customers = top 16% -> this is the group the campaign reaches
campaign_share = 800 / 5000

def evaluate(name, y_true, y_pred):
    predicted_binary = (np.asarray(y_pred) >= 0.5).astype(int)
    tdl, _ = top_lift(y_true, y_pred, 0.10)
    lift16, precision16 = top_lift(y_true, y_pred, campaign_share)
    return {"model": name,
            "hit_rate": accuracy_score(y_true, predicted_binary),
            "gini": calculate_gini(y_true, y_pred),
            "top_decile_lift": tdl,
            "lift_top16": lift16,
            "churners_in_top16": precision16}

models = {"Logit (full)": predictions_logit,
          "Logit (stepwise AIC)": predictions_stepwise,
          "CART": predictions_cart,
          "Random forest": predictions_rf,
          "Boosting": predictions_gb}

results = pd.DataFrame([evaluate(n, y_val, p) for n, p in models.items()]).set_index("model")
print("\nValidation sample results (n =", len(y_val), ")")
print(results.round(3))
print("Hit rate if we predict 'no churn' for everybody:", round(1 - y_val.mean(), 3))
results.round(4).to_csv("figures/model_comparison.csv")

# Confusion matrices at cut-off 0.5
for name, p in models.items():
    print(name)
    print(confusion_matrix(y_val, (np.asarray(p) >= 0.5).astype(int)))

# %%
# Lift curve (cumulative gains) for all models in one plot
plt.figure(figsize=(8, 6))
for name, p in models.items():
    df = pd.DataFrame({"true": np.asarray(y_val), "pred": np.asarray(p)})
    df = df.sort_values(by="pred", ascending=False).reset_index(drop=True)
    x = (df.index + 1) / len(df)
    yy = df["true"].cumsum() / df["true"].sum()
    plt.plot(x, yy, label=name)
plt.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Random model")
plt.axvline(campaign_share, color="black", linestyle=":", label="800 offers (16%)")
plt.xlabel("Percentage of customers (sorted by predicted churn)")
plt.ylabel("Percentage of all churners reached")
plt.title("Lift curves on the validation sample")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("figures/lift_curves.png", dpi=150)
plt.close()

# %%
# Calibration check: for the profit calculation we use the predicted
# probabilities themselves, so they should be close to the real churn rates.
def calibration_table(y_true, y_pred):
    df = pd.DataFrame({"true": np.asarray(y_true), "pred": np.asarray(y_pred)})
    df["decile"] = pd.qcut(df["pred"].rank(method="first"), 10, labels=False) + 1
    return df.groupby("decile").agg(mean_predicted=("pred", "mean"), actual_churn=("true", "mean")).round(3)

for name, p in models.items():
    print(name)
    print(calibration_table(y_val, p).T)

# %%
# Variable importance (Lecture 2/3: feature_importances_ + barh)
best_tree_model = {"Random forest": rf_model, "Boosting": gb_model}
for name, m in best_tree_model.items():
    imp = pd.Series(m.feature_importances_, index=all_features).sort_values()
    print(name, "\n", imp.sort_values(ascending=False).head(10).round(3))
    plt.figure(figsize=(7, 8))
    imp.tail(15).plot.barh()
    plt.title(f"Variable importance - {name}")
    plt.tight_layout()
    plt.savefig(f"figures/importance_{name.replace(' ', '_').lower()}.png", dpi=150)
    plt.close()

# %%
# Part 7: business evaluation ------------------------------------------------
# Numbers from the case:
#   offer (free box) costs 30 euro for every customer that gets it
#   1 in 3 customers who were about to cancel stay after the offer
#   active customer = 40 euro margin per month
#   max 800 offers
# Assumption (ours): a customer who is saved stays MONTHS_SAVED extra months.
# With only 1 month (just March) an offer never pays back: 1/3 * 40 = 13.3 < 30.
# The case does not give this number, so we use 6 months as base case and show
# what happens with other values.
COST_OFFER = 30
SAVE_RATE = 1 / 3
MARGIN = 40
MAX_OFFERS = 800
MONTHS_SAVED = 6

def break_even_probability(months_saved):
    # send offer if p * 1/3 * 40 * months > 30
    return COST_OFFER / (SAVE_RATE * MARGIN * months_saved)

for m in [1, 3, 6, 12]:
    print(f"months saved = {m:2d} -> send offer only if churn probability > {break_even_probability(m):.3f}")

# Profit on the validation sample when we target the top k customers of each model,
# using the REAL outcomes of the validation customers
def realized_profit(y_true, y_pred, k, months_saved=MONTHS_SAVED):
    df = pd.DataFrame({"true": np.asarray(y_true), "pred": np.asarray(y_pred)})
    top = df.sort_values("pred", ascending=False).head(k)
    return top["true"].sum() * SAVE_RATE * MARGIN * months_saved - COST_OFFER * k

k_val = int(round(campaign_share * len(y_val)))  # same share as 800 out of 5,000
profit_rows = []
for name, p in models.items():
    profit_rows.append({"model": name,
                        "offers": k_val,
                        "churners_reached": int(pd.Series(np.asarray(y_val))[np.argsort(-np.asarray(p))[:k_val]].sum()),
                        "profit_3m": realized_profit(y_val, p, k_val, 3),
                        "profit_6m": realized_profit(y_val, p, k_val, 6),
                        "profit_12m": realized_profit(y_val, p, k_val, 12)})
random_profit = y_val.mean() * k_val * SAVE_RATE * MARGIN * MONTHS_SAVED - COST_OFFER * k_val
profit_table = pd.DataFrame(profit_rows).set_index("model")
print(f"\nValidation: profit when targeting top {k_val} customers (16%)")
print(profit_table.round(0))
print("Random targeting of the same number (6 months):", round(random_profit))

# Uncertainty: bootstrap the validation customers (1,000 times) and recompute the
# number of churners in the top 16% and the profit, for the logit and boosting
np.random.seed(1234)
boot = {"Logit (stepwise AIC)": [], "Boosting": []}
y_arr = np.asarray(y_val)
for b in range(1000):
    idx = np.random.randint(0, len(y_arr), len(y_arr))
    for name in boot:
        p_b = np.asarray(models[name])[idx]
        boot[name].append(realized_profit(y_arr[idx], p_b, k_val) / len(y_arr) * 5000)
for name, vals in boot.items():
    lo, hi = np.percentile(vals, [2.5, 97.5])
    print(f"{name}: profit per 5,000 customers (6 months) mean {np.mean(vals):.0f}, 95% interval [{lo:.0f}, {hi:.0f}]")

# Profit curve: how many offers is best?
plt.figure(figsize=(8, 5))
ks = np.arange(50, len(y_val) // 2, 25)
for name, p in models.items():
    plt.plot(ks / len(y_val) * 5000, [realized_profit(y_val, p, k) / len(y_val) * 5000 for k in ks], label=name)
plt.axvline(800, color="black", linestyle=":", label="budget 800")
plt.axhline(0, color="gray")
plt.xlabel("Number of offers (scaled to 5,000 customers)")
plt.ylabel("Profit in euro (scaled to 5,000 customers)")
plt.title(f"Campaign profit on validation sample (saved customer stays {MONTHS_SAVED} months)")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("figures/profit_curve.png", dpi=150)
plt.close()

# %%
# Part 8: final model and predictions for the 5,000 test customers -----------
# CHOSEN_MODEL is set after looking at the validation results above
# (see report: comparison on Gini, top decile lift, top-16% and profit).
CHOSEN_MODEL = "Boosting"

# Refit on ALL training data (estimation + validation) with the tuned settings,
# medians now from the full training data
medians_all = get_medians(train)
train_all = make_features(train.drop(columns=["estimation_sample"]), medians_all)
test_f = make_features(test, medians_all)
# make sure test has exactly the same columns as train (missing dummy -> 0)
test_f = test_f.reindex(columns=[c for c in train_all.columns if c != target], fill_value=0)

if CHOSEN_MODEL == "Boosting":
    final_model = GradientBoostingClassifier(random_state=42, **gb_grid.best_params_)
    final_model.fit(train_all[all_features], train_all[target])
    test_prob = final_model.predict_proba(test_f[all_features])[:, 1]
elif CHOSEN_MODEL == "Random forest":
    final_model = RandomForestClassifier(n_estimators=500, max_features="sqrt", random_state=42,
                                         n_jobs=-1, **rf_grid.best_params_)
    final_model.fit(train_all[all_features], train_all[target])
    test_prob = final_model.predict_proba(test_f[all_features])[:, 1]
else:
    final_model = sm.Logit(train_all[target], sm.add_constant(train_all[stepwise_features].astype(float))).fit(disp=0)
    test_prob = final_model.predict(sm.add_constant(test_f[stepwise_features].astype(float))).values

# Decision rule: rank on churn probability, send offer to the highest ones as long as
# the expected profit is positive (p > break-even) and with max 800 offers
threshold = break_even_probability(MONTHS_SAVED)
predictions = pd.DataFrame({"customer_id": test_f["customer_id"].values,
                            "churn_probability": np.round(test_prob, 6)})
predictions = predictions.sort_values("churn_probability", ascending=False).reset_index(drop=True)
predictions["send_offer"] = ((predictions.index < MAX_OFFERS) &
                             (predictions["churn_probability"] > threshold)).astype(int)

n_offers = predictions["send_offer"].sum()
targeted = predictions[predictions["send_offer"] == 1]
exp_churners = targeted["churn_probability"].sum()
exp_saved = exp_churners * SAVE_RATE
exp_profit = exp_saved * MARGIN * MONTHS_SAVED - COST_OFFER * n_offers
print(f"\nTest customers: {len(predictions)}")
print(f"Expected churners among all 5,000: {predictions['churn_probability'].sum():.0f}")
print(f"Offers sent: {n_offers} (threshold p > {threshold:.3f}, max {MAX_OFFERS})")
print(f"Expected churners among offered customers: {exp_churners:.0f}")
print(f"Expected customers saved: {exp_saved:.0f}")
print(f"Campaign cost: {COST_OFFER * n_offers} euro, expected profit ({MONTHS_SAVED} months): {exp_profit:.0f} euro")

# sensitivity of the number of offers to the months-saved assumption
for m in [3, 6, 12]:
    t = break_even_probability(m)
    n = min(MAX_OFFERS, (predictions["churn_probability"] > t).sum())
    sel = predictions.head(n)
    prof = sel["churn_probability"].sum() * SAVE_RATE * MARGIN * m - COST_OFFER * n
    print(f"months saved {m:2d}: offers = {n}, expected profit = {prof:.0f} euro")
    # what if we simply used the whole budget of 800 offers?
    top800 = predictions.head(MAX_OFFERS)
    prof800 = top800["churn_probability"].sum() * SAVE_RATE * MARGIN * m - COST_OFFER * MAX_OFFERS
    print(f"               all {MAX_OFFERS} offers: expected profit = {prof800:.0f} euro")

# the extra customers between the break-even offer count and 800 (base case)
extra = predictions.iloc[int(n_offers):MAX_OFFERS]
print(f"Customers 644-800 (extra when sending all {MAX_OFFERS}): {len(extra)}, "
      f"churn probability {extra['churn_probability'].min():.3f} to {extra['churn_probability'].max():.3f}")

# Who gets the offer? profile of targeted vs. not targeted customers
profile = test.merge(predictions, on="customer_id")
profile["months_since_promo_end"] = profile["tenure_months"] - profile["signup_channel"].map(promo_length_map)
print(profile.groupby("send_offer")[["churn_probability", "tenure_months", "months_since_promo_end",
                                      "boxes_skipped_last3m", "delivery_issues_last3m",
                                      "service_contacts_last3m", "uses_app"]].mean().round(2).T)

# Save in the original order of the test file, three columns as asked
out = test_raw[["customer_id"]].merge(predictions, on="customer_id", how="left")
assert len(out) == 5000 and out["churn_probability"].notna().all()
os.makedirs("outputs", exist_ok=True)
out.to_csv("outputs/plenzo_predictions.csv", index=False)
print("Saved plenzo_predictions_group3_2.csv")
