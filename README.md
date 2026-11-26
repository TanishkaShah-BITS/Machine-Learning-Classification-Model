# Hotel Booking Cancellation Prediction - Comparing Five Classification Models

**M.Tech (AIML / DSE) - Machine Learning - Assignment 2**

---

## 1. Problem Statement

Hotels lose revenue every time a booked room is cancelled too late to be resold. To protect
themselves, revenue managers *overbook*: they accept more reservations than rooms, betting that
some guests will cancel. Overbook too little and rooms stay empty; overbook too much and guests
with confirmed reservations have to be turned away.

The aim of this project is to **predict, at booking time, whether a hotel reservation will be
cancelled** (binary classification: `is_canceled` = 1 / 0). A reliable prediction lets the hotel
overbook based on the actual risk of each booking, send reminders or targeted offers to high-risk
guests, and make more realistic occupancy forecasts.

I implement and compare five classifiers on the same data - **Logistic Regression, Decision
Tree, k-Nearest Neighbours, Gaussian Naive Bayes and Random Forest** - and evaluate each with six
metrics: Accuracy, AUC, Precision, Recall, F1 and MCC.

---

## 2. Dataset Description

| Item | Detail |
|---|---|
| **Name** | Hotel Booking Demand |
| **Source** | Kaggle - <https://www.kaggle.com/datasets/jessemostipak/hotel-booking-demand> |
| **Original publication** | Antonio, N., de Almeida, A. & Nunes, L. (2019). *Hotel booking demand datasets.* Data in Brief, 22, 41-49. <https://doi.org/10.1016/j.dib.2018.11.126> |
| **Instances** | 119,390 bookings (a city hotel and a resort hotel in Portugal, arrivals Jul 2015 - Aug 2017) |
| **Columns** | 32 = 1 target + 31 candidate features |
| **Target variable** | `is_canceled` (1 = booking cancelled, 0 = guest arrived) |
| **Task type** | Binary classification |

### 2.1 Why I chose this dataset

* **It's a real business problem with a measurable cost.** Cancellations directly affect hotel
  revenue, so the model's errors have a clear meaning: a false negative is a room left empty, a
  false positive is an overbooked guest.
* **It meets every requirement of the assignment:** far more than 12 features and 1,000 rows,
  genuine missing values, a large number of duplicate rows, many categorical features that need
  encoding, and numeric features on very different scales that need scaling.
* **It needs careful thinking, not just running code.** The data has columns that leak the
  answer and thousands of duplicates. Handling these correctly was the most important decision
  in the project (Section 2.4).

### 2.2 Feature types

The raw file has **12 text (categorical) columns and 20 numeric columns**. After my cleaning and
feature engineering, the models use **30 input features**:

| Type | Count | Features |
|---|---|---|
| **Categorical (nominal)** | 10 | `hotel`, `arrival_date_month`, `meal`, `country`, `market_segment`, `distribution_channel`, `reserved_room_type`, `deposit_type`, `agent` (an ID, so I treat it as a category), `customer_type` |
| **Numeric - counts / continuous** | 17 | `lead_time`, `arrival_date_year`, `arrival_date_week_number`, `arrival_date_day_of_month`, `stays_in_weekend_nights`, `stays_in_week_nights`, `adults`, `children`, `babies`, `previous_cancellations`, `previous_bookings_not_canceled`, `booking_changes`, `days_in_waiting_list`, `adr` (average daily rate), `required_car_parking_spaces`, `total_of_special_requests`, `is_repeated_guest` (binary) |
| **Engineered by me** | 3 | `total_nights` (weekend + week nights), `total_guests` (adults + children + babies), `has_company` (1 if a company ID exists) |

After one-hot encoding, these 30 features become **192 model inputs**.

### 2.3 Class distribution (class imbalance)

![Class distribution](results/class_distribution.png)

| Class | Raw data | After cleaning |
|---|---|---|
| Not Cancelled (0) | 75,166 (63.0 %) | 62,260 (72.4 %) |
| Cancelled (1) | 44,224 (37.0 %) | 23,715 (27.6 %) |

The data is **moderately imbalanced at about 72 : 28**. Removing duplicates shifted the balance
noticeably: most duplicate rows were cancelled group bookings. One example: bookings with a
`Non Refund` deposit fall from 14,587 raw rows to just 1,011 unique ones.

Consequences of the imbalance I designed for:
1. **A model that always predicts "Not Cancelled" scores 72.4 % accuracy while being useless.**
   This is why I don't rely on accuracy alone. I tune on **MCC**, which only rewards models that
   do well on *both* classes.
2. The train/test split is **stratified**, so both sets have exactly 27.58 % cancellations.
3. `class_weight` (none vs. balanced) is part of every applicable model's hyper-parameter search,
   so the data decides whether re-weighting the minority class helps.

### 2.4 Data preprocessing

![Missing values](results/missing_values.png)

| Step | What I did | Why |
|---|---|---|
| **Data leakage** | Dropped `reservation_status`, `reservation_status_date` and `assigned_room_type` | `reservation_status` literally contains "Canceled" / "Check-Out", so it *is* the answer. The status date and the room assigned at check-in are only known after the outcome. Keeping them gives a fake ~100 % accuracy. |
| **Missing: `agent`** (16,340 rows, 13.7 %) | Filled with the category `"No Agent"` | Missing here means the booking was made without a travel agent. That's real information, so filling in the most common agent would be factually wrong. |
| **Missing: `company`** (112,593 rows, 94.3 %) | Replaced the column with a binary `has_company` flag | An ID that is 94 % empty can't be learned as a category, but *whether* a company booked is a useful signal. |
| **Missing: `country`** (488 rows) | Most-frequent imputation, **inside the pipeline** | The fill value is learned from training data only. |
| **Missing: `children`** (4 rows) | Median imputation, **inside the pipeline** | Same reason: fitted on training data only. |
| **Inconsistent category** | `meal = "Undefined"` merged into `"SC"` | The dataset documentation defines both as "no meal package". |
| **Invalid rows** | Removed 181 rows with 0 guests or a negative daily rate | These can't be real bookings, so they're data-entry errors. |
| **Duplicates** | Removed **33,234** duplicate rows (31,994 exact duplicates in the raw file, plus rows that became identical once the leakage columns were dropped) | There is no booking ID, so duplicates can't be told apart. If kept, the same booking could appear in both train and test sets and inflate the test score. |
| **Encoding** | One-hot encoding for the 10 categorical features. Categories seen fewer than 50 times in training are grouped as "infrequent", and unseen test categories map to that group. | Nominal categories have no order, so one-hot avoids implying one. Grouping rare countries and agents prevents the models from memorising tiny groups. |
| **Scaling** | `StandardScaler` on numeric features, **only for Logistic Regression, kNN and Naive Bayes** | These models depend on feature magnitude (distances, gradients, Gaussian likelihoods). Trees split on thresholds and are unaffected by scaling, so I skip it for the Decision Tree and Random Forest. |
| **Train-test split** | 80 : 20, `stratify=y`, `random_state=2026` -> 68,780 train / 17,195 test | Fixed seed for reproducibility. Stratified to keep the class ratio. |

**No preprocessing leaks from the test set.** Every step that *learns* something (imputers,
one-hot categories, scaler) sits inside an sklearn `Pipeline` together with the model, so it's
fitted on the training split only, including within each cross-validation fold. The
rule-based steps applied before the split (e.g. "missing agent -> No Agent") don't learn
anything from the data.

The clean, untransformed 20 % test set is saved as [`test_data.csv`](test_data.csv) (17,195 rows,
30 features + the true label).

---

## 3. GitHub Repository Link

**Repository:** <https://github.com/TanishkaShah-BITS/Machine-Learning-Classification-Model>

### Repository structure

```
Machine-Learning-Classification-Model/
├── README.md                     <- this document
├── requirements.txt              <- Python dependencies
├── test_data.csv                 <- the 20 % stratified test split used for all metrics
├── data/                         <- not committed; the notebook downloads the raw CSV here on first run
│   └── hotel_bookings.csv        <- raw Kaggle dataset (119,390 rows)
├── model/
│   ├── hotel_cancellation_classification.ipynb  <- ALL code: EDA, preprocessing, 5 models, evaluation, charts
│   └── saved_models/             <- fitted pipelines for all 5 models (*.joblib)
└── results/                      <- metrics table, tuned parameters (CSV) and all charts
```

The notebook is organised to follow the assignment steps:

| Notebook section | Content |
|---|---|
| 1. Setup | imports, configuration (seed, paths, feature lists), chart style |
| 2. Dataset exploration | feature types, missing values, duplicates |
| 3. Preprocessing | cleaning, class distribution, stratified 80:20 split, preprocessing transformer |
| 4. Model training | shared tuning procedure + one section per model (4.2 - 4.6) |
| 5. Evaluation | all 6 metrics for all 5 models, comparison table |
| 6. Visual comparison | metric bar chart, heatmap, ROC curves, confusion matrices, feature importance |
| 7. Saved-model check | reloads the saved models and re-scores `test_data.csv` |

### How to run

```bash
# 0. get the code
git clone https://github.com/TanishkaShah-BITS/Machine-Learning-Classification-Model.git
cd Machine-Learning-Classification-Model

# 1. install dependencies (tested on Python 3.12)
pip install -r requirements.txt

# 2. open the notebook, then run  Kernel -> Restart & Run All  (about 4-5 minutes)
jupyter notebook model/hotel_cancellation_classification.ipynb
```

Every source of randomness is fixed (`RANDOM_SEED = 2026`), so each run produces identical numbers.
Section 7 of the notebook reloads the saved models and confirms that they reproduce the exact table below.

---

## 4. Models Used

### 4.1 Model configurations

Every model is a `Pipeline(preprocessing -> classifier)`. It's tuned with `GridSearchCV`
(3-fold **stratified** CV, scoring = **MCC**) on the training data only, then refitted on the
full training set with the best parameters.

| Model | Search grid | Selected parameters | CV MCC |
|---|---|---|---|
| **Logistic Regression** (scaled) | `C` ∈ {0.01, 0.1, 1, 10}, `class_weight` ∈ {None, balanced} | `C = 0.1`, `class_weight = balanced` | 0.511 |
| **Decision Tree** (unscaled) | `criterion` ∈ {gini, entropy}, `max_depth` ∈ {8, 12, 16, 24, None}, `min_samples_leaf` ∈ {1, 5, 10}, `class_weight` ∈ {None, balanced} | `entropy`, `max_depth = 12`, `min_samples_leaf = 1`, `balanced` | 0.555 |
| **kNN** (scaled) | `n_neighbors` ∈ {11, 25, 45}, `weights` ∈ {uniform, distance} | `k = 25`, `weights = distance`, Euclidean | 0.484 |
| **Gaussian Naive Bayes** (scaled) | `var_smoothing` ∈ {1e-9 ... 1e-1} | `var_smoothing = 0.01` | 0.342 |
| **Random Forest** (unscaled) | `max_features` ∈ {sqrt, 0.3}, `min_samples_leaf` ∈ {2, 3}, `class_weight` ∈ {None, balanced_subsample}, fixed 300 trees | `max_features = 0.3`, `min_samples_leaf = 3`, `balanced_subsample` | 0.618 |

Each selected value lies *inside* its search range (I widened the LR, DT and kNN grids after a first
run hit their edges), so the optimum was actually found rather than cut off by the grid.
GaussianNB was chosen over MultinomialNB because the standardised features can be negative, and
MultinomialNB only accepts non-negative counts.

### 4.2 Comparison table (test set, positive class = Cancelled)

| ML Model Name | Accuracy | AUC | Precision | Recall | F1 | MCC |
|---|---|---|---|---|---|---|
| Logistic Regression | 0.7641 | 0.8534 | 0.5495 | 0.8031 | 0.6525 | 0.5032 |
| Decision Tree | 0.7880 | 0.8833 | 0.5779 | **0.8579** | 0.6906 | 0.5628 |
| kNN | 0.8063 | 0.8428 | 0.6885 | 0.5437 | 0.6076 | 0.4873 |
| Naive Bayes | 0.6081 | 0.7631 | 0.4005 | 0.8471 | 0.5439 | 0.3301 |
| Random Forest (Ensemble) | **0.8457** | **0.9152** | **0.7059** | 0.7550 | **0.7296** | **0.6225** |

### 4.3 Visual comparison of all metrics

**All six metrics for all five models:**

![Metric comparison bar chart](results/metrics_comparison_bar.png)

**The same numbers as a heatmap (darker = better):**

![Metric heatmap](results/metrics_heatmap.png)

**ROC curves - how well each model ranks risky bookings across all thresholds:**

![ROC curves](results/roc_curves.png)

**Confusion matrices - where each model makes its mistakes:**

![Confusion matrices](results/confusion_matrices.png)

**What drives a cancellation (Random Forest feature importance):**

![Random Forest feature importance](results/rf_feature_importance.png)

### 4.4 Observations on model performance

| ML Model Name | Observation about model performance |
|---|---|
| **Logistic Regression** | A solid linear baseline: AUC 0.853 shows it ranks risky bookings well. The search chose `class_weight = balanced`, which makes it catch 80 % of cancellations (recall 0.803). The price is 3,123 false alarms, so precision is only 0.55 and accuracy is 0.764, only about 4 points above the 72.4 % a model gets by always predicting "not cancelled". Its main limitation is the straight-line decision boundary: it can't express interactions such as "long lead time **and** online travel agent". Strong regularisation (`C = 0.1`) was preferred because 192 one-hot inputs make overfitting easy. |
| **Decision Tree** | Capturing non-linear rules helps right away: compared with Logistic Regression, AUC rises from 0.853 to 0.883 and MCC from 0.503 to 0.563. It has the **highest recall of all models (0.858)**, missing only 674 of 4,743 cancellations, but its balanced class weighting also flags 2,972 honoured bookings (precision 0.578). CV chose `max_depth = 12` over an unlimited tree, which confirms that a fully grown tree overfits this data. A single tree is also unstable: small changes in the data can change its splits completely. |
| **kNN** | It has the second-best accuracy (0.806) and precision (0.689), but only because it leans towards the majority class. It finds just **54 % of cancellations** (2,164 missed), giving the lowest recall and an MCC of only 0.487. kNN can't use class weights, so in most neighbourhoods "not cancelled" bookings outvote the rest. With 192 dimensions, distances also become less informative (the curse of dimensionality). It's also the slowest model to predict, because every test booking is compared with all 68,780 training bookings. |
| **Naive Bayes** | The weakest model on every balanced metric: accuracy 0.608, MCC 0.330. Its high recall (0.847) is misleading: it flags **48 % of all honoured bookings** as cancellations (6,014 false alarms, precision 0.40). Its core assumption, that features are independent given the class, is clearly broken here: `total_nights` is the exact sum of two other features, and one-hot columns are 0/1 variables rather than Gaussian. The large selected `var_smoothing = 0.01` shows that the model needed heavy smoothing to cope. It's still useful as evidence of how much the independence assumption costs on correlated tabular data. |
| **Random Forest (Ensemble)** | **Best on 5 of 6 metrics**: accuracy 0.846, AUC 0.915, precision 0.706, F1 0.730, MCC 0.623. Averaging 300 decorrelated trees removes most of the single tree's variance, adding +0.06 MCC and +0.03 AUC over the Decision Tree. It also gives the best balance between the two error types: it catches 3 out of 4 cancellations, and about 7 out of 10 bookings it flags really do cancel. Its recall (0.755) is lower than the tree's because it raises fewer false alarms, a trade-off MCC rewards. The most important features make business sense: **lead time** (cancelled bookings were made a median of 79 days ahead vs. 37 for honoured ones), **domestic (Portuguese) guests**, **daily rate**, and **parking / special requests**, which signal a guest who is committed to arriving. |

### 4.5 Overall winner for this dataset

**🏆 Random Forest (Ensemble)** is the clear winner. It is the best model on accuracy, AUC,
precision, F1 and MCC, and it has the ROC curve that sits above every other model's at almost
every threshold.

Its AUC of 0.915 means that, given a random cancelled booking and a random honoured one, it ranks
the cancelled one as riskier **91.5 % of the time**. For a hotel, this is enough to use the
predicted probability as a risk score: overbook in proportion to the expected cancellations, or
contact the highest-risk guests before their arrival date.

**A note on the reported scores.** Many public notebooks on this dataset report 95-100 %
accuracy. Those results come from keeping `reservation_status` (which contains the answer) and/or
from leaving the ~32 k duplicates in place, so identical rows appear in both the training and test
sets. I removed both on purpose. The ~85 % accuracy and 0.92 AUC here are what a model can
honestly achieve on bookings it has never seen.

---

## 5. Tools and Libraries

Python 3.12 · scikit-learn 1.5.1 · pandas · NumPy · Matplotlib · joblib · Jupyter Notebook
