
import pandas as pd
import numpy as np
import lightgbm as lgb
from sklearn.metrics import mean_squared_error
from sklearn.ensemble import RandomForestRegressor
import gc # For garbage collection

# --- 1. Standardize Data Preparation and Validation Split ---
# Adopt the data loading, sorting by date_id, and date_id-based time-series validation split logic from Solution 1
# as the master data split. This ensures a consistent dataset for training and evaluation.

# Load Data
train_df_master = pd.read_csv('./input/train.csv')

# Sort data by 'date_id' to ensure correct time-series processing.
train_df_master = train_df_master.sort_values(by='date_id').reset_index(drop=True)

# Identify Target Column (aligned with Solution 1's target)
TARGET_COL = 'forward_returns'

# Drop rows where the target variable is NaN, as these cannot be used for training.
train_df_master.dropna(subset=[TARGET_COL], inplace=True)
train_df_master.reset_index(drop=True, inplace=True) # Reset index after dropping rows

# Time-Series Split for Validation (from Solution 1 logic)
unique_dates = train_df_master['date_id'].unique()

# Determine the number of days for the validation set.
# Using 180 days if available, otherwise adjust to 20% of unique dates, with a minimum of 1 if possible.
validation_days_count = min(180, int(len(unique_dates) * 0.2))
if validation_days_count == 0 and len(unique_dates) > 1:
    validation_days_count = 1

if validation_days_count == 0:
    raise ValueError("Not enough unique dates in the dataset for a meaningful train-validation split.")

# Get the 'date_id' that marks the beginning of the validation set.
split_date_id = unique_dates[-validation_days_count]

# Create masks for splitting the master DataFrame
train_mask = train_df_master['date_id'] < split_date_id
val_mask = train_df_master['date_id'] >= split_date_id

# Master target for training and validation, used by both solutions
y_train_master = train_df_master.loc[train_mask, TARGET_COL]
y_val_master = train_df_master.loc[val_mask, TARGET_COL]

# --- 2. Prepare and Run Solution 1 ---

# Apply Solution 1's feature engineering
base_features_S1 = [col for col in train_df_master.columns if col.startswith(('M', 'E', 'I', 'P', 'V', 'S', 'MOM', 'D'))]
base_features_S1.extend(['risk_free_rate', 'market_forward_excess_returns'])
base_features_S1 = list(dict.fromkeys(base_features_S1)) # Remove duplicates if any

final_features_S1 = [col for col in base_features_S1 if col in train_df_master.columns and col != TARGET_COL]

# Prepare X (features) for Solution 1 using the master split
X_train_S1 = train_df_master.loc[train_mask, final_features_S1].copy()
X_val_S1 = train_df_master.loc[val_mask, final_features_S1].copy()

# Apply Solution 1's missing value imputation strategy (`ffill` then `fillna(0)`)
for col in final_features_S1:
    if col in X_train_S1.columns:
        X_train_S1[col].ffill(inplace=True)
        X_train_S1[col].fillna(0, inplace=True)
    if col in X_val_S1.columns:
        X_val_S1[col].ffill(inplace=True)
        X_val_S1[col].fillna(0, inplace=True)

# Initialize and Train LightGBM Regressor Model (Solution 1 parameters)
model_lgb_S1 = lgb.LGBMRegressor(
    objective='regression',
    metric='rmse',
    n_estimators=1000,
    learning_rate=0.05,
    num_leaves=31,
    random_state=42,
    n_jobs=-1
)

print("Training LightGBM model for Solution 1...")
model_lgb_S1.fit(X_train_S1, y_train_master,
              eval_set=[(X_val_S1, y_val_master)],
              eval_metric='rmse',
              callbacks=[lgb.early_stopping(stopping_rounds=50, verbose=False)])
print("LightGBM (Solution 1) training complete.")

# Initialize and Train RandomForest Regressor Model (Solution 1 parameters)
model_rf_S1 = RandomForestRegressor(
    n_estimators=100,
    random_state=42,
    n_jobs=-1
)

print("Training RandomForest model for Solution 1...")
model_rf_S1.fit(X_train_S1, y_train_master)
print("RandomForest (Solution 1) training complete.")

# Generate validation predictions from both models on the prepared X_val_S1
lgb_predictions_S1 = model_lgb_S1.predict(X_val_S1)
rf_predictions_S1 = model_rf_S1.predict(X_val_S1)

# Calculate Solution 1's combined prediction by taking the simple average
predictions_S1 = (lgb_predictions_S1 + rf_predictions_S1) / 2

# Calculate RMSE for Solution 1's combined predictions
rmse_S1 = np.sqrt(mean_squared_error(y_val_master, predictions_S1))
print(f"Solution 1 Validation RMSE: {rmse_S1}")

# Clear memory for Solution 1 models and data
del X_train_S1, model_lgb_S1, model_rf_S1, lgb_predictions_S1, rf_predictions_S1
gc.collect()


# --- 3. Prepare and Run Solution 2 with Target Alignment ---

# Modify Solution 2's target to 'forward_returns' (already handled by y_train_master/y_val_master)

# Apply Solution 2's feature selection
all_cols_S2 = train_df_master.columns.tolist()
# Exclude identifiers, the target itself, and other specified columns
excluded_cols_S2_base = ['date_id', TARGET_COL, 'risk_free_rate', 'market_forward_excess_returns']
feature_columns_S2 = [col for col in all_cols_S2 if col not in excluded_cols_S2_base and not col.startswith('MOM')]

# Prepare X (features) for Solution 2 using the master split
X_train_S2 = train_df_master.loc[train_mask, feature_columns_S2].copy()
X_val_S2 = train_df_master.loc[val_mask, feature_columns_S2].copy()

# Solution 2 relies on LightGBM's implicit handling of NaNs, so no explicit imputation here for S2's features.

# Initialize and Train LightGBM Regressor Model (Solution 2 parameters)
model_lgb_S2 = lgb.LGBMRegressor(objective='regression', metric='rmse', random_state=42, n_jobs=-1, n_estimators=50)

print("Training LightGBM model for Solution 2...")
# Train LightGBM model on X_train_S2 and the unified y_train_master
model_lgb_S2.fit(X_train_S2, y_train_master)
print("LightGBM (Solution 2) training complete.")

# Generate validation predictions on the specifically prepared X_val_S2
predictions_S2 = model_lgb_S2.predict(X_val_S2)

# Calculate RMSE for Solution 2
rmse_S2 = np.sqrt(mean_squared_error(y_val_master, predictions_S2))
print(f"Solution 2 Validation RMSE: {rmse_S2}")

# Clear memory for Solution 2 model and data
del X_train_S2, model_lgb_S2
gc.collect()


# --- 4. Final Weighted Averaging Ensemble ---

# Calculate Root Mean Squared Error (RMSE) for each individual solution (already done above)
# rmse_S1 and rmse_S2 are available.

# Implement a weighted average ensemble: Assign weights inversely proportional to their respective RMSE scores
# Add a small epsilon to avoid potential division by zero if RMSE happens to be extremely small
epsilon = 1e-6
weight_S1 = 1 / (rmse_S1 + epsilon)
weight_S2 = 1 / (rmse_S2 + epsilon)

# Calculate the final ensemble predictions
final_ensemble_predictions = (weight_S1 * predictions_S1 + weight_S2 * predictions_S2) / (weight_S1 + weight_S2)

# Evaluate the final ensemble model using Root Mean Squared Error (RMSE)
rmse_final_ensemble = np.sqrt(mean_squared_error(y_val_master, final_ensemble_predictions))

# Print the final performance metric in the required format
print(f"Final Validation Performance: {rmse_final_ensemble}")
