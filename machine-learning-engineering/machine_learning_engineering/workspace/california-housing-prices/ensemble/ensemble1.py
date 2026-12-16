
import sys
import subprocess
import os

# Function to install a package if it's not already installed
def install_package(package):
    try:
        __import__(package)
        print(f"{package} is already installed.")
    except ImportError:
        print(f"{package} not found. Installing...")
        try:
            subprocess.check_call([sys.executable, "-m", "pip", "install", package])
            print(f"{package} installed successfully.")
        except Exception as e:
            print(f"Error installing {package}: {e}")
            sys.exit(1) # Exit if essential package cannot be installed

# Install necessary packages for both solutions
install_package('pandas')
install_package('numpy')
install_package('scikit-learn')
install_package('xgboost')
install_package('lightgbm') # Required for Solution 2

# Common imports for both solutions or ensemble
import pandas as pd
import numpy as np
from sklearn.metrics import mean_squared_error

# --- Python Solution 1 Integration ---
print("--- Running Python Solution 1 ---")

# Specific imports for Solution 1
import xgboost as xgb
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

# Load the datasets for Solution 1
try:
    train_df_sol1 = pd.read_csv("./input/train.csv")
    test_df_sol1 = pd.read_csv("./input/test.csv")
except FileNotFoundError:
    print("Ensure train.csv and test.csv are in the './input' directory.")
    sys.exit(1)

# Separate target variable for Solution 1
X_sol1 = train_df_sol1.drop("median_house_value", axis=1)
y_sol1 = train_df_sol1["median_house_value"]

# Preprocessing for numerical features for Solution 1
numerical_transformer_sol1 = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler())
])

# Identify numerical features for Solution 1
numerical_features_sol1 = X_sol1.select_dtypes(include=np.number).columns

# Apply preprocessing to numerical features for Solution 1
X_processed_sol1 = numerical_transformer_sol1.fit_transform(X_sol1[numerical_features_sol1])
test_processed_sol1 = numerical_transformer_sol1.transform(test_df_sol1[numerical_features_sol1])

# Convert processed arrays back to DataFrame for Solution 1
X_processed_df_sol1 = pd.DataFrame(X_processed_sol1, columns=numerical_features_sol1, index=X_sol1.index)
test_processed_df_sol1 = pd.DataFrame(test_processed_sol1, columns=numerical_features_sol1, index=test_df_sol1.index)

# XGBoost Model Parameters for Solution 1
xgb_params_sol1 = {
    'objective': 'reg:squarederror',
    'eval_metric': 'rmse',
    'n_estimators': 2000,
    'learning_rate': 0.01,
    'max_depth': 8,
    'subsample': 0.7,
    'colsample_bytree': 0.7,
    'random_state': 42,
    'n_jobs': -1,
    'tree_method': 'hist',
    'early_stopping_rounds': 100
}

# Cross-validation setup for Solution 1
kf_sol1 = KFold(n_splits=5, shuffle=True, random_state=42)
oof_predictions_sol1 = np.zeros(X_processed_df_sol1.shape[0])
test_predictions_sol1_intermediate = np.zeros(test_processed_df_sol1.shape[0])
models_sol1 = []
val_rmse_scores_sol1 = []

for fold, (train_index, val_index) in enumerate(kf_sol1.split(X_processed_df_sol1, y_sol1)):
    print(f"Fold {fold+1} (Solution 1)")
    X_train_sol1, X_val_sol1 = X_processed_df_sol1.iloc[train_index], X_processed_df_sol1.iloc[val_index]
    y_train_sol1, y_val_sol1 = y_sol1.iloc[train_index], y_sol1.iloc[val_index]

    model_sol1 = xgb.XGBRegressor(**xgb_params_sol1)
    model_sol1.fit(X_train_sol1, y_train_sol1,
              eval_set=[(X_val_sol1, y_val_sol1)],
              verbose=False)

    oof_preds_fold_sol1 = model_sol1.predict(X_val_sol1)
    oof_predictions_sol1[val_index] = oof_preds_fold_sol1
    
    test_predictions_fold_sol1 = model_sol1.predict(test_processed_df_sol1)
    test_predictions_sol1_intermediate += test_predictions_fold_sol1 / kf_sol1.n_splits
    
    fold_rmse_sol1 = np.sqrt(mean_squared_error(y_val_sol1, oof_preds_fold_sol1))
    val_rmse_scores_sol1.append(fold_rmse_sol1)
    print(f"Fold {fold+1} RMSE (Solution 1): {fold_rmse_sol1}")
    models_sol1.append(model_sol1)

final_validation_rmse_sol1 = np.sqrt(mean_squared_error(y_sol1, oof_predictions_sol1))
print(f"Final Validation Performance (Solution 1): {final_validation_rmse_sol1}")

# Capture test predictions from Solution 1
test_predictions_sol1 = test_predictions_sol1_intermediate

print("\n--- Running Python Solution 2 ---")
# --- Python Solution 2 Integration ---

# Specific imports for Solution 2
from sklearn.model_selection import train_test_split
import lightgbm as lgb

# Define paths to the datasets for Solution 2 (redundant but keeping for minimal change principle)
input_dir_sol2 = "./input"
train_file_sol2 = os.path.join(input_dir_sol2, "train.csv")
test_file_sol2 = os.path.join(input_dir_sol2, "test.csv")

# Load the datasets for Solution 2
train_df_sol2 = pd.read_csv(train_file_sol2)
test_df_sol2 = pd.read_csv(test_file_sol2)

# Separate target variable from features in the training data for Solution 2
# Drop 'total_bedrooms' as per the improvement plan
X_sol2 = train_df_sol2.drop(["median_house_value", "total_bedrooms"], axis=1)
y_sol2 = train_df_sol2["median_house_value"]

# Drop 'total_bedrooms' from the test set as per the improvement plan for Solution 2
test_df_sol2 = test_df_sol2.drop("total_bedrooms", axis=1)

# For validation, split the training data into training and validation sets for Solution 2
X_train_sol2, X_val_sol2, y_train_sol2, y_val_sol2 = train_test_split(X_sol2, y_sol2, test_size=0.2, random_state=42)

# Initialize and train the LightGBM Regressor model for Solution 2
model_sol2 = lgb.LGBMRegressor(objective='regression', n_estimators=100, learning_rate=0.1, random_state=42, n_jobs=-1)
model_sol2.fit(X_train_sol2, y_train_sol2)

# Make predictions on the validation set for Solution 2
y_pred_val_sol2 = model_sol2.predict(X_val_sol2)

# Calculate Root Mean Squared Error (RMSE) for validation for Solution 2
rmse_val_sol2 = np.sqrt(mean_squared_error(y_val_sol2, y_pred_val_sol2))
print(f'Final Validation Performance (Solution 2): {rmse_val_sol2}')

# Make predictions on the test set for Solution 2
test_predictions_sol2 = model_sol2.predict(test_df_sol2)

# --- Ensemble Logic ---
print("\n--- Applying Ensemble Logic ---")
# 3. Calculate the final predictions by taking the arithmetic mean of the predictions from both solutions.
final_prediction = (test_predictions_sol1 + test_predictions_sol2) / 2

# 4. Create the final submission file using these final_prediction values.
submission_df = pd.DataFrame({'median_house_value': final_prediction})

# The output directory is the current working directory for submission
output_dir = "./"
submission_file_path = os.path.join(output_dir, "submission.csv")
submission_df.to_csv(submission_file_path, index=False, float_format='%.6f')

print("Ensembled submission file created successfully!")

# Print the final performance metric computed on a hold-out validation set.
# Using the aggregated RMSE from Solution 1's KFold cross-validation as the representative validation performance.
print(f'Final Validation Performance: {final_validation_rmse_sol1}')
