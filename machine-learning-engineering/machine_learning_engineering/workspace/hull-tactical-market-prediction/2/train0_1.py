
import numpy as np
import pandas as pd
import lightgbm as lgb
import xgboost as xgb
from sklearn.metrics import mean_squared_error
import gc # For garbage collection

# Load the training data from the specified path
train_df = pd.read_csv("./input/train.csv")

# Define the target column
target_column = 'market_forward_excess_returns'

# Identify feature columns based on the task description.
# The task lists 'M*', 'E*', 'I*', 'P*', 'V*', 'S*', 'MOM*', 'D*' as features.
# 'date_id', 'forward_returns', 'risk_free_rate', and the target_column itself
# should be excluded from features. 'forward_returns' and 'risk_free_rate'
# are used to derive the target, so including them as features would lead to
# data leakage.
all_cols = train_df.columns.tolist()
excluded_cols = ['date_id', 'forward_returns', 'risk_free_rate', target_column]
feature_columns = [col for col in all_cols if col not in excluded_cols]

# Drop rows where the target variable is NaN, as these cannot be used for training.
train_df.dropna(subset=[target_column], inplace=True)
# Reset index after dropping rows to ensure continuous indexing
train_df.reset_index(drop=True, inplace=True)

# Ensure data is sorted by 'date_id' before splitting to maintain chronological order.
# This is crucial for a time-series validation split.
train_df = train_df.sort_values(by='date_id').reset_index(drop=True)

# Prepare feature and target datasets
X = train_df[feature_columns]
y = train_df[target_column]

# Perform a chronological train-validation split.
# The competition description implies using the last 180 days for validation,
# consistent with the public leaderboard's structure.
VAL_DAYS = 180

# Check if there are enough samples for validation
if len(X) < VAL_DAYS:
    raise ValueError(f"Not enough data for validation. Need at least {VAL_DAYS} samples, but got {len(X)}.")

train_size = len(train_df) - VAL_DAYS
X_train, X_val = X.iloc[:train_size], X.iloc[train_size:]
y_train, y_val = y.iloc[:train_size], y.iloc[train_size:]

print(f"Training data size: {len(X_train)} samples")
print(f"Validation data size: {len(X_val)} samples")
print(f"Number of features: {len(feature_columns)}")

# Clear original DataFrame and X, y to free up memory
del train_df, X, y
gc.collect()

# Initialize and train LightGBM Regressor
# As requested, this is a simple solution without extensive hyper-parameter optimization.
# LightGBM's default 'regression' objective corresponds to L2 loss (MSE), and 'rmse'
# is a common metric for this type of problem.
print("Training LightGBM model...")
lgbm_model = lgb.LGBMRegressor(objective='regression', metric='rmse', random_state=42, n_jobs=-1)
lgbm_model.fit(X_train, y_train)
print("LightGBM model trained.")

# Initialize and train XGBoost Regressor
# As requested, this is a simple solution without extensive hyper-parameter optimization.
# objective='reg:squarederror' is the standard objective for regression tasks (minimizes MSE).
# eval_metric='rmse' is included to align with the example.
print("Training XGBoost model...")
xgb_model = xgb.XGBRegressor(objective='reg:squarederror', eval_metric='rmse', n_jobs=-1, random_state=42)
xgb_model.fit(X_train, y_train)
print("XGBoost model trained.")

# Make predictions on the validation set for both models
print("Making predictions...")
y_pred_lgbm = lgbm_model.predict(X_val)
y_pred_xgb = xgb_model.predict(X_val)

# Ensemble the predictions by averaging
# A simple average is used for ensembling as requested for a simple design.
y_pred_ensemble = (y_pred_lgbm + y_pred_xgb) / 2
print("Predictions ensembled.")

# Evaluate the ensembled model using Root Mean Squared Error (RMSE).
# RMSE is a suitable metric for this regression task.
rmse = np.sqrt(mean_squared_error(y_val, y_pred_ensemble))

# Print the final validation performance in the specified format
print(f'Final Validation Performance: {rmse}')

