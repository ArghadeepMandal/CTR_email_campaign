# Email Campaign Click-Through-Rate (CTR) Prediction

## Predict the click rate of an email marketing campaign from its content (subject and body length, calls to action, images, discounts and so on) and its sending details (sender, day, time of day, product, target audience). The final model is a blend of Extra Trees and XGBoost and reaches a cross-validated R² of about 0.55 (RMSE about 0.056), compared with an R² of about 0.27 for the best model in the first version.

### 1. Problem statement

Most organizations use email campaigns to pitch products and build relationships with users. Each campaign contains one or more calls to action (CTA), and the goal is to maximize the click-through rate (CTR):

CTR = number of users who clicked at least one CTA / number of emails delivered

CTR depends on design, content, personalization and timing. The task is to build a model that predicts the CTR of an email campaign, and to learn which factors matter most to the marketing team.

#### Task: regression, predicting click_rate (a value between 0 and 1) for every campaign in the test set.
#### Metrics used in this project: RMSE (lower is better) and R² (higher is better).

### 2. Dataset
#### File	Rows	Description
train_F3fUq2S.csv	1,888	Campaign features plus the target click_rate
test_Bk2wfZ3.csv	762	Same features, no target
sample_submission_LJ2N3ZQ.csv	762	Format of the submission file (a placeholder with one constant value)
Column	Meaning
campaign_id	Unique identifier of the campaign
sender	Sender of the email
subject_len	Number of characters in the subject
body_len	Number of characters in the body
mean_paragraph_len	Average characters per paragraph
day_of_week	Day the email was sent
is_weekend	1 if sent on a weekend
times_of_day	Morning, Noon or Evening
category, product	Category and type of the product the email is about
no_of_CTA, mean_CTA_len	Number of calls to action and their average length
is_image, is_personalised, is_quote, is_timer, is_emoticons, is_discount, is_price, is_urgency	Content flags
target_audience	Cluster label of the target audience
click_rate	Target: click rate of the campaign

#### What the data shows:

No missing values and no duplicate rows.
The click rate is very skewed: median about 0.011, mean 0.042, maximum 0.90, and 44 campaigns above 0.3. This makes scores noisy, so validation is repeated.
Shorter emails, fewer calls to action and longer paragraphs go with more clicks. Weekend and morning/noon emails do better than weekday and evening ones. No single feature is strongly correlated with the target (the largest is body_len at -0.25), so models that combine features are needed.
The test set looks like a random sample of the same data as train (similar sender mix and email lengths).
### 3. Approach
Inspection and cleaning: check missing values, duplicates, and unseen sender or product values in the test set. No rows are removed.
Exploratory analysis: target distribution, click rate by time of day and weekend flag, correlation matrix.
Feature engineering:
times_of_day becomes an ordered number (Morning 0, Noon 1, Evening 2).
campaign_id is dropped because it is only an identifier.
All original columns are kept.
New features: number of content flags, total CTA text length, body length per CTA, and an estimate of the number of paragraphs.
Validation: random 5-fold cross-validation repeated twice, comparing Linear Regression, Random Forest, Extra Trees, XGBoost and a blend, with RMSE and R².
Final model: Extra Trees and XGBoost trained on all training data, predictions averaged and clipped to the range 0 to 1.

### 4. Results

Mean over repeated 5-fold cross-validation:

Approach	RMSE	R²
Predicting the average	0.0836	-0.01
Linear Regression	0.0768	0.14
Random Forest	0.0601	0.48
XGBoost	0.0571	0.53
Extra Trees	0.0564	0.53
Blend: Extra Trees + XGBoost (final)	0.0556	0.55

For comparison, the best model in version 1 (Linear Regression) reported an R² of about 0.27 and an RMSE of about 0.072.

### 5. Important fixes: what was wrong in version 1
#	Problem in version 1	Why it was wrong	Fix
1	pd.to_numeric(times_of_day, errors='coerce') on text	Turned the whole column into missing values (100% missing)	Map Morning/Noon/Evening to 0/1/2
2	Dropped sender, subject_len, body_len, mean_paragraph_len, no_of_CTA, mean_CTA_len and replaced them with products like subject_len * product * category	Multiplying by ID codes has no meaning and removes useful information	Keep the original columns and add meaningful ratios
3	One-hot encoding of numeric columns such as Total_CTA, content_len, campaign_id	About 3,960 columns for 1,888 rows, and train and test encoded separately gave mismatched columns	No encoding of numeric columns; same function for train and test
4	campaign_id used as a feature	It is only an identifier	Dropped
5	Final model predicted Total_CTA (R² 0.98)	Total_CTA is a feature built from other columns, not the target	Predict click_rate
6	Classification cells (XGBClassifier, StratifiedKFold, LogisticRegression)	Wrong for a continuous target, and they crashed	Regressors and RMSE / R²
7	Cells using names that were never created (test_original, xgbm, y_pred, LR), plus leftover text from other projects	Notebook could not run, and no valid submission was produced	One clean pipeline from data to submission
8	np.object, deprecated XGBoost options, hard-coded / paths	Fail on current libraries or other machines	Updated code, relative paths
### 6. How to run
bash
git clone <your-repo-url>
cd <repo-name>
pip install pandas numpy scikit-learn xgboost matplotlib seaborn jupyter
jupyter notebook CTR_corrected.ipynb

Keep train_F3fUq2S.csv, test_Bk2wfZ3.csv and sample_submission_LJ2N3ZQ.csv in the same folder as the notebook. Running all cells prints the validation scores and writes my_submission_ctr_improved.csv.

### 7. Repository structure
├── CTR_corrected.ipynb               # final notebook, split into steps
├── train_F3fUq2S.csv
├── test_Bk2wfZ3.csv
├── sample_submission_LJ2N3ZQ.csv
├── my_submission_ctr_improved.csv    # predictions for the test set
└── README.md

If you keep the first notebook (CTR_prediction.ipynb), move it to an old_version/ folder and mention that it contains the problems listed in section 5.

### 8. Future improvements
Tune the Extra Trees and XGBoost settings with GridSearchCV or Optuna.
Try LightGBM or CatBoost and add them to the blend.
Add more features, such as text-based features from the subject line if the raw text is available.
Confirm the official competition metric and report it if it is not RMSE or R².
9. Tech stack

Python, pandas, NumPy, scikit-learn, XGBoost, Matplotlib, Seaborn, Jupyter Notebook.
