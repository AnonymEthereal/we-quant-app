
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import mean_squared_error
import gc # For garbage collection

# Load the training data from the specified path
train_df = pd.read_csv("./input/train.csv")

# Define features (X) and target (y)
# The task description lists 'M*', 'E*', 'I*', 'P*', 'V*', 'S*', 'MOM*', 'D*' as features.
# 'forward_returns' and 'risk_free_rate' are also in train.csv, but the target
# 'market_forward_excess_returns' is derived from them. Therefore, these should not
# be used as features to avoid data leakage or redundancy with the target's definition.
# 'date_id' is an identifier and not a predictive feature itself.


import lightgbm as lgb
import gc

target_column = 'market_forward_excess_returns'

# Identify feature columns based on prefixes, excluding identifiers and target-related columns
all_cols = train_df.columns.tolist()
excluded_cols = ['date_id', 'forward_returns', 'risk_free_rate', target_column]
feature_columns = [col for col in all_cols if col not in excluded_cols]

# Drop rows where the target variable is NaN. These rows cannot be used for training.
train_df.dropna(subset=[target_column], inplace=True)
# Reset index after dropping rows to ensure continuous indexing
train_df.reset_index(drop=True, inplace=True)

# Prepare feature and target datasets
X = train_df[feature_columns]
y = train_df[target_column]

# Perform a chronological train-validation split.
# The competition description mentions using the last 180 date IDs for the public leaderboard
# during the training phase. This implies a time-series split is appropriate for validation.
# We will use the last 180 samples as the validation set.
VAL_DAYS = 180

# Ensure data is sorted by 'date_id' before splitting to maintain chronological order
train_df = train_df.sort_values(by='date_id').reset_index(drop=True)

# Split data by index based on the number of validation days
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
# is a common metric for this type of problem, consistent with the example.
# n_jobs=-1 uses all available CPU cores for training.
#
# Improvement Plan Implementation:
# 1. Reduce learning_rate to allow for finer learning steps.
# 2. Increase n_estimators to a large number, as early stopping will determine the actual number.
# 3. Introduce early stopping using a validation set to prevent overfitting and optimize n_estimators.
model = lgb.LGBMRegressor(
    objective='regression',
    metric='rmse',
    random_state=42,
    n_jobs=-1,
    learning_rate=0.05,  # Reduced learning rate as per plan (e.g., 0.03-0.05)
    n_estimators=2000    # Increased n_estimators to allow early stopping to find the optimum
)

model.fit(X_train, y_train,
          eval_set=[(X_val, y_val)],
          eval_metric='rmse',
          callbacks=[lgb.early_stopping(stopping_rounds=100, verbose=False)]) # Early stopping with 100 rounds patience


# Fit the model on the training data.
# LightGBM handles NaN values in feature columns automatically.
model.fit(X_train, y_train)

# Make predictions on the validation set
y_pred_val = model.predict(X_val)

# Evaluate the model using Root Mean Squared Error (RMSE).
# RMSE is a suitable metric for this regression task as it penalizes larger errors
# and is commonly used in financial forecasting to measure prediction accuracy.
rmse = np.sqrt(mean_squared_error(y_val, y_pred_val))

# Print the final validation performance in the specified format
print(f'Final Validation Performance: {rmse}')
