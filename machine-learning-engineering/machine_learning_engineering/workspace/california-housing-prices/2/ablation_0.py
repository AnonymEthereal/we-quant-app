
import pandas as pd
from sklearn.model_selection import train_test_split
import lightgbm as lgb
from sklearn.metrics import mean_squared_error
import numpy as np
import os

# Define paths to the datasets
input_dir = "./input"
train_file = os.path.join(input_dir, "train.csv")

# Load the training dataset for initial reference
train_df_full = pd.read_csv(train_file)

# --- Baseline Performance ---
# This function encapsulates the original script's core logic for a single validation run
def get_model_performance(df, n_estimators=100, impute_method='median', drop_column=False):
    df_copy = df.copy()

    X = df_copy.drop("median_house_value", axis=1)
    y = df_copy["median_house_value"]

    if drop_column:
        if 'total_bedrooms' in X.columns:
            X = X.drop('total_bedrooms', axis=1)
    elif impute_method == 'median':
        # Apply original missing value handling for 'total_bedrooms'
        median_total_bedrooms = X['total_bedrooms'].median()
        X['total_bedrooms'].fillna(median_total_bedrooms, inplace=True)
    # If impute_method is None, NaNs in 'total_bedrooms' will be handled by LightGBM's default.

    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)

    model = lgb.LGBMRegressor(objective='regression', n_estimators=n_estimators, learning_rate=0.1, random_state=42, n_jobs=-1)
    model.fit(X_train, y_train)

    y_pred_val = model.predict(X_val)
    rmse_val = np.sqrt(mean_squared_error(y_val, y_pred_val))
    return rmse_val

baseline_rmse = get_model_performance(train_df_full, n_estimators=100, impute_method='median', drop_column=False)
print(f"Original script's validation RMSE (Baseline): {baseline_rmse:.4f}\n")

# --- Ablation 1: Dropping 'total_bedrooms' column instead of imputing ---
# This effectively removes the feature from consideration entirely.
print("--- Ablation 1: Dropping 'total_bedrooms' column ---")
rmse_ablation1 = get_model_performance(train_df_full, n_estimators=100, impute_method=None, drop_column=True)
print(f"Validation RMSE after dropping 'total_bedrooms' column: {rmse_ablation1:.4f}")
print(f"Change from baseline: {(rmse_ablation1 - baseline_rmse):.4f}\n")

# --- Ablation 2: Reduced LightGBM Estimators (n_estimators=50 instead of 100) ---
# This changes a core hyperparameter of the model.
print("--- Ablation 2: Reduced n_estimators (50 instead of 100) ---")
rmse_ablation2 = get_model_performance(train_df_full, n_estimators=50, impute_method='median', drop_column=False)
print(f"Validation RMSE with n_estimators=50: {rmse_ablation2:.4f}")
print(f"Change from baseline: {(rmse_ablation2 - baseline_rmse):.4f}\n")

# --- Ablation 3: No explicit missing value imputation for 'total_bedrooms' ---
# This allows LightGBM's default NaN handling to take over for this feature, instead of median imputation.
print("--- Ablation 3: No explicit imputation for 'total_bedrooms' (LGBM default handling) ---")
rmse_ablation3 = get_model_performance(train_df_full, n_estimators=100, impute_method=None, drop_column=False)
print(f"Validation RMSE with no explicit imputation for 'total_bedrooms': {rmse_ablation3:.4f}")
print(f"Change from baseline: {(rmse_ablation3 - baseline_rmse):.4f}\n")


# --- Ablation Study Conclusion ---
print("--- Ablation Study Conclusion ---")

# Collect impacts (degradation/improvement)
# A positive change means performance degraded (RMSE increased), indicating the original component was beneficial.
impact_dropping_total_bedrooms = rmse_ablation1 - baseline_rmse
impact_reduced_estimators = rmse_ablation2 - baseline_rmse
impact_no_explicit_imputation = rmse_ablation3 - baseline_rmse

impacts = {
    "Original configuration of 'total_bedrooms' feature (including its median imputation)": impact_dropping_total_bedrooms,
    "Original model complexity (n_estimators=100)": impact_reduced_estimators,
    "Original explicit median imputation of 'total_bedrooms' (vs. LGBM default NaN handling)": impact_no_explicit_imputation,
}

print("Performance Impact (Change in RMSE from Baseline - positive means worse performance, negative means better):")
for component, impact in impacts.items():
    print(f"- {component}: {impact:.4f}")

# Determine which original component contributed most by finding the largest degradation from its ablation
max_degradation = -float('inf')
most_contributing_component = ""

for component, impact in impacts.items():
    if impact > max_degradation:
        max_degradation = impact
        most_contributing_component = component

if max_degradation > 0:
    print(f"\nBased on these ablations, the '{most_contributing_component}' part contributes most significantly to the overall performance. Its modification/removal led to the largest degradation (increase in RMSE by {max_degradation:.4f}), implying that the original approach for this component was the most effective among the ablated parts.")
else:
    print("\nNone of the ablated components significantly degraded performance. This suggests that the chosen components are either not critical for this specific model configuration and dataset, or the ablations did not lead to a worse outcome.")
