
import pandas as pd
from sklearn.model_selection import train_test_split
import lightgbm as lgb
from sklearn.ensemble import RandomForestRegressor # Added from reference solution
from sklearn.metrics import mean_squared_error
import numpy as np
import os

# Define paths to the datasets
input_dir = "./input"
train_file = os.path.join(input_dir, "train.csv")
test_file = os.path.join(input_dir, "test.csv")

# Load the datasets
train_df = pd.read_csv(train_file)
test_df = pd.read_csv(test_file)

# Separate target variable from features in the training data
X = train_df.drop("median_house_value", axis=1)
y = train_df["median_house_value"]

# Handle missing values
# Calculate median of 'total_bedrooms' from the training features only to avoid data leakage
median_total_bedrooms = X['total_bedrooms'].median()

# Impute missing values in both training features and test set using the training median
X['total_bedrooms'].fillna(median_total_bedrooms, inplace=True)
test_df['total_bedrooms'].fillna(median_total_bedrooms, inplace=True)

# For validation, split the training data into training and validation sets
X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)

# --- Model Training and Prediction ---

# 1. Train LightGBM Regressor (from base solution)
lgbm_model = lgb.LGBMRegressor(objective='regression', n_estimators=100, learning_rate=0.1, random_state=42, n_jobs=-1)
lgbm_model.fit(X_train, y_train)

# Make predictions on the validation and test sets using LightGBM
y_pred_val_lgbm = lgbm_model.predict(X_val)
test_predictions_lgbm = lgbm_model.predict(test_df)

# 2. Train RandomForestRegressor (from reference solution)
rf_model = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
rf_model.fit(X_train, y_train)

# Make predictions on the validation and test sets using RandomForest
y_pred_val_rf = rf_model.predict(X_val)
test_predictions_rf = rf_model.predict(test_df)

# --- Ensembling Models ---
# Simple averaging of predictions from both models
y_pred_val_ensemble = (y_pred_val_lgbm + y_pred_val_rf) / 2
test_predictions_ensemble = (test_predictions_lgbm + test_predictions_rf) / 2

# Calculate Root Mean Squared Error (RMSE) for the ensembled validation predictions
rmse_val = np.sqrt(mean_squared_error(y_val, y_pred_val_ensemble))
print(f'Final Validation Performance: {rmse_val}')

# Create submission file as per the format using ensembled predictions
submission_df = pd.DataFrame({'median_house_value': test_predictions_ensemble})

# Save the submission file
output_dir = "./"
submission_file_path = os.path.join(output_dir, "submission.csv")
submission_df.to_csv(submission_file_path, index=False, header=True)
