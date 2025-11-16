
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import mean_squared_error
import gc # For garbage collection

# Load the training data from the specified path
train_df_original = pd.read_csv("./input/train.csv")

target_column = 'market_forward_excess_returns'

# Identify feature columns based on prefixes, excluding identifiers and target-related columns
all_cols = train_df_original.columns.tolist()
excluded_cols = ['date_id', 'forward_returns', 'risk_free_rate', target_column]
base_feature_columns = [col for col in all_cols if col not in excluded_cols]

# Drop rows where the target variable is NaN and ensure data is sorted by 'date_id'
# This processed DataFrame will be used consistently across all ablations.
train_df_processed = train_df_original.dropna(subset=[target_column]).sort_values(by='date_id').reset_index(drop=True)

# Define a helper function for training and evaluation to avoid repetition
def run_experiment(features, model_params=None, description=""):
    """
    Trains and evaluates a LightGBM model with specified features and model parameters.

    Args:
        features (list): List of feature column names to use.
        model_params (dict, optional): Dictionary of LightGBM model parameters to override defaults.
        description (str): A descriptive string for the current experiment.

    Returns:
        float: The RMSE performance on the validation set.
    """
    X = train_df_processed[features]
    y = train_df_processed[target_column]

    # Perform a chronological train-validation split
    VAL_DAYS = 180
    train_size = len(train_df_processed) - VAL_DAYS

    X_train, X_val = X.iloc[:train_size], X.iloc[train_size:]
    y_train, y_val = y.iloc[:train_size], y.iloc[train_size:]

    # Default model parameters matching the original solution
    default_model_params = {
        'objective': 'regression',
        'metric': 'rmse',
        'random_state': 42,
        'n_jobs': -1,
        'n_estimators': 100 # Default for LGBMRegressor, implicitly used in original solution
    }
    if model_params:
        default_model_params.update(model_params)

    model = lgb.LGBMRegressor(**default_model_params)
    model.fit(X_train, y_train)
    y_pred_val = model.predict(X_val)
    rmse = np.sqrt(mean_squared_error(y_val, y_pred_val))
    print(f'Performance for "{description}": {rmse}')
    gc.collect() # Clean up memory after each run
    return rmse

# --- Ablation Study ---
print("--- Starting Ablation Study ---")

# 1. Baseline Run (Original Solution)
baseline_rmse = run_experiment(
    features=base_feature_columns,
    description="Baseline (Original Solution)"
)

# 2. Ablation 1: Reduced n_estimators
# This ablation modifies a key model hyperparameter, potentially leading to underfitting.
ablation1_rmse = run_experiment(
    features=base_feature_columns, # Keep all features
    model_params={'n_estimators': 50}, # Reduce the number of boosting rounds
    description="Ablation 1: Reduced n_estimators (from 100 to 50)"
)

# 3. Ablation 2: Exclude 'MOM' Features
# This ablation removes a specific category of features (momentum-related).
features_no_mom = [col for col in base_feature_columns if not col.startswith('MOM')]
ablation2_rmse = run_experiment(
    features=features_no_mom,
    description="Ablation 2: Exclude 'MOM' features"
)

# 4. Ablation 3: Exclude 'V' Features
# This ablation removes another specific category of features (volatility-related).
features_no_V = [col for col in base_feature_columns if not col.startswith('V')]
ablation3_rmse = run_experiment(
    features=features_no_V,
    description="Ablation 3: Exclude 'V' features"
)

# --- Compare and Conclude ---
performance_deltas = {
    "Reduced n_estimators (from 100 to 50)": ablation1_rmse - baseline_rmse,
    "Exclude 'MOM' features": ablation2_rmse - baseline_rmse,
    "Exclude 'V' features": ablation3_rmse - baseline_rmse
}

print("\n--- Ablation Study Summary ---")
print(f"Baseline RMSE: {baseline_rmse}")

# Print performance changes for each ablation
for desc, delta in performance_deltas.items():
    print(f"Change for '{desc}': {delta:.6f} (positive means performance degraded, negative means improved)")

# Determine which part contributed most positively to the overall performance.
# This means its modification or removal caused the largest degradation (largest increase in RMSE).
most_contributing_component = None
max_degradation = -float('inf') # Initialize with a very small number

for desc, delta in performance_deltas.items():
    if delta > max_degradation:
        max_degradation = delta
        most_contributing_component = desc

print("\n--- Conclusion ---")
if max_degradation > 0:
    print(f"Based on this ablation study, the part of the code that contributes the most to the overall performance (i.e., its modification or removal caused the largest degradation in RMSE) is: '{most_contributing_component}'.")
else:
    print("Based on this ablation study, none of the ablated components significantly degraded performance. It's possible that some components could be removed without harm, or that the baseline parameters are not optimal.")
