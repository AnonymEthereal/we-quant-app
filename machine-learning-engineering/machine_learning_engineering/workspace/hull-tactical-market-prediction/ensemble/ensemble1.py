
import pandas as pd
import numpy as np
import lightgbm as lgb
from sklearn.metrics import mean_squared_error
from sklearn.ensemble import RandomForestRegressor
import gc

# 1. Standardize Data Preparation and Validation Split
# Load the training data
train_df = pd.read_csv("./input/train.csv")

# Sort data by 'date_id' to ensure correct time-series processing.
train_df = train_df.sort_values(by='date_id').reset_index(drop=True)

# Remove rows with NaN in 'forward_returns' as these cannot be used for the primary target.
train_df.dropna(subset=['forward_returns'], inplace=True)
train_df.reset_index(drop=True, inplace=True) # Reset index after dropping rows

# Determine the number of days for the validation set using Solution 1's logic.
unique_dates = train_df['date_id'].unique()
validation_days_count = min(180, int(len(unique_dates) * 0.2))
if validation_days_count == 0 and len(unique_dates) > 1:
    validation_days_count = 1
if validation_days_count == 0:
    raise ValueError("Not enough unique dates in the dataset for a meaningful train-validation split.")

# Get the 'date_id' that marks the beginning of the validation set.
split_date_id = unique_dates[-validation_days_count]

# Split the data into training and validation sets based on 'date_id'.
train_df_train = train_df[train_df['date_id'] < split_date_id].reset_index(drop=True)
train_df_val = train_df[train_df['date_id'] >= split_date_id].reset_index(drop=True)

print(f"Total data size: {len(train_df)} samples")
print(f"Training data size: {len(train_df_train)} samples")
print(f"Validation data size: {len(train_df_val)} samples")


# 2. Prepare and Run Solution 1 (Predicting 'forward_returns')

# Identify Target and Feature Columns for Solution 1
TARGET_COL_S1 = 'forward_returns'
base_features_S1 = [col for col in train_df.columns if col.startswith(('M', 'E', 'I', 'P', 'V', 'S', 'MOM', 'D'))]
base_features_S1.extend(['risk_free_rate', 'market_forward_excess_returns'])
base_features_S1 = list(dict.fromkeys(base_features_S1)) # Remove duplicates

final_features_S1 = [col for col in base_features_S1 if col in train_df.columns and col != TARGET_COL_S1]

# Define X (features) and y (target) for Solution 1.
X_train_S1 = train_df_train[final_features_S1].copy()
y_train_S1 = train_df_train[TARGET_COL_S1]
X_val_S1 = train_df_val[final_features_S1].copy()
y_val_S1 = train_df_val[TARGET_COL_S1]

# Handle Missing Values for Solution 1's features (separately for train/val to prevent leakage)
for col in final_features_S1:
    if col in X_train_S1.columns:
        X_train_S1[col].ffill(inplace=True)
        X_train_S1[col].fillna(0, inplace=True)
    if col in X_val_S1.columns:
        X_val_S1[col].ffill(inplace=True)
        X_val_S1[col].fillna(0, inplace=True)

# Initialize and Train LightGBM Regressor Model (S1)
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
model_lgb_S1.fit(X_train_S1, y_train_S1,
                 eval_set=[(X_val_S1, y_val_S1)],
                 eval_metric='rmse',
                 callbacks=[lgb.early_stopping(stopping_rounds=50, verbose=False)])
print("LightGBM (S1) training complete.")

# Initialize and Train RandomForest Regressor Model (S1)
model_rf_S1 = RandomForestRegressor(
    n_estimators=100,
    random_state=42,
    n_jobs=-1
)
print("Training RandomForest model for Solution 1...")
model_rf_S1.fit(X_train_S1, y_train_S1)
print("RandomForest (S1) training complete.")

# Make Predictions on the validation set for Solution 1
lgb_predictions_S1 = model_lgb_S1.predict(X_val_S1)
rf_predictions_S1 = model_rf_S1.predict(X_val_S1)
predictions_S1 = (lgb_predictions_S1 + rf_predictions_S1) / 2


# 3. Prepare and Run Solution 2 (Predicting 'market_forward_excess_returns')

# Identify Target and Feature Columns for Solution 2
TARGET_COL_S2 = 'market_forward_excess_returns'
excluded_cols_S2 = ['date_id', 'forward_returns', 'risk_free_rate', TARGET_COL_S2]
feature_columns_S2 = [col for col in train_df.columns if col not in excluded_cols_S2 and not col.startswith('MOM')]

# Define X (features) and y (target) for Solution 2.
X_train_S2 = train_df_train[feature_columns_S2]
y_train_S2 = train_df_train[TARGET_COL_S2]
X_val_S2 = train_df_val[feature_columns_S2] # No target y_val needed for S2 here, only for final ensemble eval

# Clear some memory (as per Solution 2)
del train_df
gc.collect()

# Initialize and Train LightGBM Regressor for Solution 2
model_S2 = lgb.LGBMRegressor(objective='regression', metric='rmse', random_state=42, n_jobs=-1, n_estimators=50)
print("Training LightGBM model for Solution 2...")
# LightGBM handles NaN values in feature columns automatically, so no explicit imputation for S2.
model_S2.fit(X_train_S2, y_train_S2)
print("LightGBM (S2) training complete.")

# Make Predictions on the validation set for Solution 2
predictions_S2_excess = model_S2.predict(X_val_S2)

# Transform Solution 2's predictions back to 'forward_returns' space
predictions_S2_forward_returns = predictions_S2_excess + train_df_val['risk_free_rate'].values


# 4. Final Simple Averaging Ensemble
final_ensemble_predictions = (predictions_S1 + predictions_S2_forward_returns) / 2

# Calculate the Root Mean Squared Error (RMSE) of the ensemble model.
rmse = np.sqrt(mean_squared_error(y_val_S1, final_ensemble_predictions))

# Print the final performance metric in the required format.
print(f"Final Validation Performance: {rmse}")

