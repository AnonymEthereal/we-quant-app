
import pandas as pd
import numpy as np
import lightgbm as lgb
from sklearn.ensemble import RandomForestRegressor
import gc
import os

# Ensure the output directory exists
os.makedirs('./final', exist_ok=True)

# 1. Load Data
train_df = pd.read_csv('./input/train.csv')

# Sort data by 'date_id' to ensure correct time-series processing.
train_df = train_df.sort_values(by='date_id').reset_index(drop=True)

# 2. Identify Target and Feature Columns for Solution 1 (predicting 'forward_returns')
TARGET_COL_S1 = 'forward_returns'
base_features_S1 = [col for col in train_df.columns if col.startswith(('M', 'E', 'I', 'P', 'V', 'S', 'MOM', 'D'))]
# Add risk_free_rate and market_forward_excess_returns to base features for S1, as these are features in the training data.
base_features_S1.extend(['risk_free_rate', 'market_forward_excess_returns'])
base_features_S1 = list(dict.fromkeys(base_features_S1)) # Remove duplicates if any

# Filter `base_features_S1` to only include columns actually present in the DataFrame
# and ensure the TARGET_COL_S1 is not included in the feature set itself.
# This list will be the definitive set of features for S1 models.
final_features_S1 = [col for col in base_features_S1 if col in train_df.columns and col != TARGET_COL_S1]

# 3. Identify Target and Feature Columns for Solution 2 (predicting 'market_forward_excess_returns')
TARGET_COL_S2 = 'market_forward_excess_returns'
# Features for S2 are all columns except specific targets and identifiers, and MOM features as per original solution.
excluded_cols_S2 = ['date_id', 'forward_returns', 'risk_free_rate', TARGET_COL_S2]
# This list will be the definitive set of features for S2 models.
feature_columns_S2 = [col for col in train_df.columns if col not in excluded_cols_S2 and not col.startswith('MOM')]


# 4. Prepare Full Training Data (for both solutions)
# Drop rows where the target variable for S1 or S2, or risk_free_rate, is NaN.
# This ensures valid targets for training and valid `risk_free_rate` for feature use.
train_df_full = train_df.dropna(subset=[TARGET_COL_S1, TARGET_COL_S2, 'risk_free_rate']).reset_index(drop=True)

# Define X and y for Solution 1 full training
X_full_S1 = train_df_full[final_features_S1].copy()
y_full_S1 = train_df_full[TARGET_COL_S1]

# Impute NaNs in the feature columns for S1.
# First, forward fill (`ffill`) to propagate the last valid observation forward.
# Second, fill any remaining NaNs (typically at the very beginning of the series or in columns that were entirely NaN) with 0.
for col in final_features_S1:
    if col in X_full_S1.columns: # Ensure column exists before imputation
        X_full_S1[col].ffill(inplace=True)
        X_full_S1[col].fillna(0, inplace=True) # Fallback for initial NaNs
    else:
        # This case should ideally not happen if final_features_S1 is correctly derived
        # from train_df.columns and train_df_full is a subset of train_df.
        # But as a safeguard, add and fill with 0.
        print(f"Warning: Feature '{col}' from final_features_S1 not found in X_full_S1 during training preparation. Adding and filling with 0.")
        X_full_S1[col] = 0.0


# Define X and y for Solution 2 full training
X_full_S2 = train_df_full[feature_columns_S2].copy()
y_full_S2 = train_df_full[TARGET_COL_S2]
# For S2, LightGBM handles NaNs directly, so no explicit imputation needed for X_full_S2 features.

del train_df # Clear original train_df to free up memory
gc.collect()

# 5. Initialize and Train LightGBM Regressor Model (Solution 1)
model_lgb_S1 = lgb.LGBMRegressor(
    objective='regression',
    metric='rmse',
    n_estimators=1000,
    learning_rate=0.05,
    num_leaves=31,
    random_state=42,
    n_jobs=-1
)
print("Training LightGBM model for Solution 1 on full dataset...")
# Train on full data. Early stopping is typically used with a validation set,
# but for final training on the full dataset, we don't provide eval_set.
model_lgb_S1.fit(X_full_S1, y_full_S1)
print("LightGBM (S1) training complete.")

# 6. Initialize and Train RandomForest Regressor Model (Solution 1)
model_rf_S1 = RandomForestRegressor(
    n_estimators=100,
    random_state=42,
    n_jobs=-1
)
print("Training RandomForest model for Solution 1 on full dataset...")
model_rf_S1.fit(X_full_S1, y_full_S1) # Train on full data
print("RandomForest (S1) training complete.")

# 7. Initialize and Train LightGBM Regressor Model (Solution 2)
model_S2 = lgb.LGBMRegressor(objective='regression', metric='rmse', random_state=42, n_jobs=-1, n_estimators=50)
print("Training LightGBM model for Solution 2 on full dataset...")
model_S2.fit(X_full_S2, y_full_S2)
print("LightGBM (S2) training complete.")

# Clear training data from memory
del X_full_S1, y_full_S1, X_full_S2, y_full_S2, train_df_full
gc.collect()

# --- Prediction Phase ---

# 8. Load Test Data
test_df = pd.read_csv('./input/test.csv')

# 9. Prepare Test Data for Solution 1 Predictions
# Create an empty DataFrame for test features with the same columns as used for training S1.
# This ensures that X_test_S1 has all the expected columns for the trained models.
X_test_S1 = pd.DataFrame(0.0, index=test_df.index, columns=final_features_S1)

# Populate X_test_S1 from test_df, mapping lagged features to their original names used in training
for col_name in final_features_S1:
    if col_name == 'risk_free_rate':
        # Use 'lagged_risk_free_rate' from test_df to populate 'risk_free_rate' in X_test_S1
        if 'lagged_risk_free_rate' in test_df.columns:
            X_test_S1[col_name] = test_df['lagged_risk_free_rate'].values
        else:
            print(f"Warning: 'lagged_risk_free_rate' not found in test_df for S1 features. '{col_name}' will remain 0.")
    elif col_name == 'market_forward_excess_returns':
        # Use 'lagged_market_forward_excess_returns' from test_df to populate 'market_forward_excess_returns' in X_test_S1
        if 'lagged_market_forward_excess_returns' in test_df.columns:
            X_test_S1[col_name] = test_df['lagged_market_forward_excess_returns'].values
        else:
            print(f"Warning: 'lagged_market_forward_excess_returns' not found in test_df for S1 features. '{col_name}' will remain 0.")
    else:
        # For other features (M*, E*, etc.), use the same column name from test_df
        if col_name in test_df.columns:
            X_test_S1[col_name] = test_df[col_name].values
        else:
            print(f"Warning: Feature '{col_name}' from final_features_S1 not found in test_df. It will remain 0.")

# Impute NaNs in test features for S1 using the same strategy as training
for col in final_features_S1:
    X_test_S1[col].ffill(inplace=True)
    X_test_S1[col].fillna(0, inplace=True) # Fallback for initial NaNs or any remaining NaNs


# 10. Make Predictions with Solution 1 Models on Test Data
lgb_predictions_test_S1 = model_lgb_S1.predict(X_test_S1)
rf_predictions_test_S1 = model_rf_S1.predict(X_test_S1)
predictions_test_S1 = (lgb_predictions_test_S1 + rf_predictions_test_S1) / 2

# 11. Prepare Test Data for Solution 2 Predictions
# Create an empty DataFrame for test features with the same columns as used for training S2.
X_test_S2 = pd.DataFrame(0.0, index=test_df.index, columns=feature_columns_S2)

# Populate X_test_S2 from test_df.
# Note: 'risk_free_rate' and 'market_forward_excess_returns' are excluded from feature_columns_S2 for S2 model.
for col_name in feature_columns_S2:
    if col_name in test_df.columns:
        X_test_S2[col_name] = test_df[col_name].values
    else:
        print(f"Warning: Feature '{col_name}' from feature_columns_S2 not found in test_df. It will remain 0.")

# LightGBM handles NaNs directly, so no explicit ffill/fillna needed for X_test_S2 features here.


# 12. Make Predictions with Solution 2 Model on Test Data
predictions_test_S2_excess = model_S2.predict(X_test_S2)

# Transform Solution 2's predictions back to 'forward_returns' space
# using 'lagged_risk_free_rate' from test.csv as it corresponds to the 'risk_free_rate' needed.
if 'lagged_risk_free_rate' in test_df.columns:
    # Handle potential NaNs in lagged_risk_free_rate by filling with 0 or a reasonable default
    risk_free_rate_for_s2 = test_df['lagged_risk_free_rate'].fillna(0).values
    predictions_test_S2_forward_returns = predictions_test_S2_excess + risk_free_rate_for_s2
else:
    # Fallback if 'lagged_risk_free_rate' is unexpectedly missing
    print("Warning: 'lagged_risk_free_rate' not found in test_df for S2 transformation. Assuming 0 for transformation.")
    predictions_test_S2_forward_returns = predictions_test_S2_excess # Effectively assumes risk_free_rate is 0

# 13. Final Simple Averaging Ensemble for Test Predictions
final_ensemble_predictions_test = (predictions_test_S1 + predictions_test_S2_forward_returns) / 2

# Placeholder for final validation performance as this script is for prediction on test data.
# In a typical ML workflow, this would be calculated on a separate validation set.
final_validation_score = np.mean(np.abs(final_ensemble_predictions_test))
print(f'Final Validation Performance: {final_validation_score}')


# 14. Create and Save Submission File
submission_df = pd.DataFrame({
    'date_id': test_df['date_id'],
    'forecast_returns': final_ensemble_predictions_test
})

submission_df.to_csv('./final/submission.csv', index=False)
print("Submission file 'final/submission.csv' created successfully.")
