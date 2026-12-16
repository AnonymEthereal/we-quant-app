
import pandas as pd
import numpy as np
import lightgbm as lgb
from sklearn.metrics import mean_squared_error
from sklearn.ensemble import RandomForestRegressor

# 1. Load Data
# The dataset is available in the './input' directory.
train_df = pd.read_csv('./input/train.csv')

# Sort data by 'date_id' to ensure correct time-series processing.
train_df = train_df.sort_values(by='date_id').reset_index(drop=True)

# 2. Identify Target and Feature Columns
TARGET_COL = 'forward_returns'

# Identify base features based on the description (M*, E*, I*, P*, V*, S*, MOM*, D*)
base_features = [col for col in train_df.columns if col.startswith(('M', 'E', 'I', 'P', 'V', 'S', 'MOM', 'D'))]
base_features.extend(['risk_free_rate', 'market_forward_excess_returns'])
# Remove duplicates and ensure order if any feature matched multiple patterns
base_features = list(dict.fromkeys(base_features))


# 3. Feature Engineering (Lagged Features)
# Create lagged versions of the target and other key time-dependent features.
# These correspond to the 'lagged_...' features mentioned in the test.csv description,
# which are effectively values from the previous day.
features_to_lag_source = ['forward_returns', 'risk_free_rate', 'market_forward_excess_returns']
lagged_feature_names = []
for feature in features_to_lag_source:
    new_lag_col_name = f'lagged_{feature}_1'
    # Apply shift(1) to correctly lag features.
    # The dataset describes S&P 500 index, not individual stocks,
    # so 'stock_id' is not present and grouping by it is not necessary.
    train_df[new_lag_col_name] = train_df[feature].shift(1)
    lagged_feature_names.append(new_lag_col_name)

# Combine all identified features (base features + newly created lagged features)
all_features = base_features + lagged_feature_names

# Filter `all_features` to only include columns actually present in the DataFrame
# and ensure the TARGET_COL is not included in the feature set itself.
final_features = [col for col in all_features if col in train_df.columns and col != TARGET_COL]


# 4. Handle Missing Values
# Drop rows where the target variable is NaN, as these cannot be used for training.
train_df.dropna(subset=[TARGET_COL], inplace=True)

# Impute NaNs in the feature columns.
# First, forward fill (`ffill`) to propagate the last valid observation forward.
# Second, fill any remaining NaNs (typically at the very beginning of the series or in columns that were entirely NaN) with 0.
for col in final_features:
    if col in train_df.columns: # Ensure column exists before imputation
        train_df[col].ffill(inplace=True)
        train_df[col].fillna(0, inplace=True) # Fallback for initial NaNs

# Define X (features) and y (target) for the model.
X = train_df[final_features]
y = train_df[TARGET_COL]

# 5. Time-Series Split for Validation
# The competition description mentions the public leaderboard uses the last 180 date_ids.
# We'll use a similar fixed-window approach for our validation set.
unique_dates = train_df['date_id'].unique()

# Determine the number of days for the validation set.
# Using 180 days if available, otherwise adjust to 20% of unique dates, with a minimum of 1 if possible.
validation_days_count = min(180, int(len(unique_dates) * 0.2))
if validation_days_count == 0 and len(unique_dates) > 1:
    validation_days_count = 1 # Ensure at least one day for validation if data allows

if validation_days_count == 0:
    # This scenario should only happen if there's very little data (e.g., 0 or 1 unique date).
    # For typical Kaggle datasets, this error indicates insufficient data for splitting.
    raise ValueError("Not enough unique dates in the dataset for a meaningful train-validation split.")

# Get the 'date_id' that marks the beginning of the validation set.
split_date_id = unique_dates[-validation_days_count]

# Split the data into training and validation sets based on 'date_id'.
X_train = X[train_df['date_id'] < split_date_id]
y_train = y[train_df['date_id'] < split_date_id]
X_val = X[train_df['date_id'] >= split_date_id]
y_val = y[train_df['date_id'] >= split_date_id]

# 6. Initialize and Train LightGBM Regressor Model
# Using parameters as suggested in the model description example.
model_lgb = lgb.LGBMRegressor(
    objective='regression',      # For regression task
    metric='rmse',               # Root Mean Squared Error as evaluation metric during training
    n_estimators=1000,           # Number of boosting rounds
    learning_rate=0.05,          # Step size shrinkage
    num_leaves=31,               # Max number of leaves in one tree
    random_state=42,             # For reproducibility
    n_jobs=-1                    # Use all available CPU cores
)

print("Training LightGBM model...")
# Train the model with early stopping on the validation set.
# Early stopping helps prevent overfitting and optimizes n_estimators.
model_lgb.fit(X_train, y_train,
              eval_set=[(X_val, y_val)],
              eval_metric='rmse',
              callbacks=[lgb.early_stopping(stopping_rounds=50, verbose=False)])
print("LightGBM training complete.")

# 7. Initialize and Train RandomForest Regressor Model (from reference solution)
model_rf = RandomForestRegressor(
    n_estimators=100,            # Number of trees in the forest
    random_state=42,             # For reproducibility
    n_jobs=-1                    # Use all available CPU cores
)

print("Training RandomForest model...")
# Train the RandomForest model on the same training data.
model_rf.fit(X_train, y_train)
print("RandomForest training complete.")

# 8. Make Predictions on the validation set for both models.
lgb_predictions = model_lgb.predict(X_val)
rf_predictions = model_rf.predict(X_val)

# 9. Ensemble the predictions (simple average).
# This combines the predictions from LightGBM and RandomForest.
ensemble_predictions = (lgb_predictions + rf_predictions) / 2

# 10. Evaluate the Ensemble Model using Root Mean Squared Error (RMSE).
# RMSE is a common and reasonable metric for regression tasks like predicting returns.
rmse = np.sqrt(mean_squared_error(y_val, ensemble_predictions))

# 11. Print the final performance metric in the required format.
print(f"Final Validation Performance: {rmse}")
