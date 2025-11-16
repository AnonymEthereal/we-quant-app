
import sys
import subprocess
import os
import pandas as pd
import numpy as np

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

# Install all necessary packages upfront for both solutions
install_package('pandas')
install_package('numpy')
install_package('scikit-learn')
install_package('xgboost')
install_package('lightgbm') # Required by Solution 2

# Load the datasets once to be used by both solutions
try:
    train_df_orig = pd.read_csv("./input/train.csv")
    test_df_orig = pd.read_csv("./input/test.csv")
except FileNotFoundError:
    print("Ensure train.csv and test.csv are in the './input' directory.")
    sys.exit(1)

# ==============================================================================
# --- Python Solution 1 Integration (XGBoost with KFold) ---
# Goal: Get test_predictions_sol1 and final_validation_rmse_sol1
# ==============================================================================
print("Running Solution 1 (XGBoost with KFold cross-validation)...")

# Use copies of the original dataframes to prevent modifications from affecting Solution 2
train_df_sol1 = train_df_orig.copy()
test_df_sol1 = test_df_orig.copy()

# Separate target variable
X_sol1 = train_df_sol1.drop("median_house_value", axis=1)
y_sol1 = train_df_sol1["median_house_value"]

# Import necessary modules for Solution 1
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.model_selection import KFold
from sklearn.metrics import mean_squared_error
import xgboost as xgb

# Preprocessing for numerical features
numerical_transformer_sol1 = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler())
])

# Identify numerical features
numerical_features_sol1 = X_sol1.select_dtypes(include=np.number).columns

# Apply preprocessing to numerical features
X_processed_sol1 = numerical_transformer_sol1.fit_transform(X_sol1[numerical_features_sol1])
test_processed_sol1 = numerical_transformer_sol1.transform(test_df_sol1[numerical_features_sol1])

# Convert processed arrays back to DataFrame for consistency with KFold indexing
X_processed_df_sol1 = pd.DataFrame(X_processed_sol1, columns=numerical_features_sol1, index=X_sol1.index)
test_processed_df_sol1 = pd.DataFrame(test_processed_sol1, columns=numerical_features_sol1, index=test_df_sol1.index)

# XGBoost Model Parameters
xgb_params = {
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

# Cross-validation setup
kf = KFold(n_splits=5, shuffle=True, random_state=42)
oof_predictions_sol1 = np.zeros(X_processed_df_sol1.shape[0])
test_predictions_sol1_folds = [] # Store predictions for each fold to average later

for fold, (train_index, val_index) in enumerate(kf.split(X_processed_df_sol1, y_sol1)):
    print(f"Solution 1 - Fold {fold+1}")
    X_train_sol1, X_val_sol1 = X_processed_df_sol1.iloc[train_index], X_processed_df_sol1.iloc[val_index]
    y_train_sol1, y_val_sol1 = y_sol1.iloc[train_index], y_sol1.iloc[val_index]

    model_sol1 = xgb.XGBRegressor(**xgb_params)
    model_sol1.fit(X_train_sol1, y_train_sol1,
                   eval_set=[(X_val_sol1, y_val_sol1)],
                   verbose=False) # Set to True for verbose output during training

    oof_preds_fold_sol1 = model_sol1.predict(X_val_sol1)
    oof_predictions_sol1[val_index] = oof_preds_fold_sol1
    
    test_predictions_sol1_folds.append(model_sol1.predict(test_processed_df_sol1))
    
    fold_rmse_sol1 = np.sqrt(mean_squared_error(y_val_sol1, oof_preds_fold_sol1))
    print(f"Solution 1 - Fold {fold+1} RMSE: {fold_rmse_sol1}")

# Average test predictions from all folds
test_predictions_sol1 = np.mean(test_predictions_sol1_folds, axis=0)
# Calculate the final validation RMSE for Solution 1 using OOF predictions
final_validation_rmse_sol1 = np.sqrt(mean_squared_error(y_sol1, oof_predictions_sol1))
print(f"Solution 1 Final Validation Performance (OOF RMSE): {final_validation_rmse_sol1}")


# ==============================================================================
# --- Python Solution 2 Integration (LightGBM with train/val split) ---
# Goal: Get test_predictions_sol2 and rmse_val_sol2
# ==============================================================================
print("\nRunning Solution 2 (LightGBM with train/validation split)...")

# Use copies of the original dataframes
train_df_sol2 = train_df_orig.copy()
test_df_sol2 = test_df_orig.copy()

# Import necessary modules for Solution 2
import lightgbm as lgb
from sklearn.model_selection import train_test_split

# Separate target variable from features in the training data
# Drop 'total_bedrooms' as specified in Solution 2's code
X_sol2 = train_df_sol2.drop(["median_house_value", "total_bedrooms"], axis=1)
y_sol2 = train_df_sol2["median_house_value"]

# Drop 'total_bedrooms' from the test set as specified in Solution 2's code
test_df_sol2 = test_df_sol2.drop("total_bedrooms", axis=1)


# For validation, split the training data into training and validation sets
X_train_sol2, X_val_sol2, y_train_sol2, y_val_sol2 = train_test_split(X_sol2, y_sol2, test_size=0.2, random_state=42)

# Initialize and train the LightGBM Regressor model
model_sol2 = lgb.LGBMRegressor(objective='regression', n_estimators=100, learning_rate=0.1, random_state=42, n_jobs=-1)
model_sol2.fit(X_train_sol2, y_train_sol2)

# Make predictions on the validation set
y_pred_val_sol2 = model_sol2.predict(X_val_sol2)

# Calculate Root Mean Squared Error (RMSE) for validation
rmse_val_sol2 = np.sqrt(mean_squared_error(y_val_sol2, y_pred_val_sol2))
print(f'Solution 2 Validation Performance (Train/Val Split RMSE): {rmse_val_sol2}')

# Make predictions on the test set
test_predictions_sol2 = model_sol2.predict(test_df_sol2)


# ==============================================================================
# --- Ensemble Logic ---
# ==============================================================================
print("\nPerforming Ensemble of Solution 1 and Solution 2 predictions...")

# Get the validation RMSEs from both solutions
RMSE_1 = final_validation_rmse_sol1
RMSE_2 = rmse_val_sol2

# Calculate weights inversely proportional to their respective validation RMSE scores
weight_1 = 1 / RMSE_1
weight_2 = 1 / RMSE_2
total_weight = weight_1 + weight_2

# Calculate the final ensemble prediction using weighted average
final_ensemble_prediction = ( (test_predictions_sol1 * weight_1) + (test_predictions_sol2 * weight_2) ) / total_weight

# Calculate an ensemble validation score for reporting.
# Since weights are inversely proportional to RMSEs, the harmonic mean of the RMSEs
# provides a reasonable representation of the combined validation performance.
ensemble_validation_score = 2 / ((1 / RMSE_1) + (1 / RMSE_2))

print(f"Final Validation Performance: {ensemble_validation_score}")

# ==============================================================================
# --- Final Submission Creation ---
# ==============================================================================
submission_df = pd.DataFrame({'median_house_value': final_ensemble_prediction})

# Save the submission file
submission_df.to_csv("submission.csv", index=False, float_format='%.6f')

print("\nEnsembled submission file created successfully as submission.csv!")
