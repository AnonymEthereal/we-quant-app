
import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.model_selection import KFold
from sklearn.metrics import mean_squared_error
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
import sys

# Load the training dataset for the ablation study
try:
    train_df = pd.read_csv("./input/train.csv")
except FileNotFoundError:
    print("Ensure train.csv is in the './input' directory for the ablation study.")
    sys.exit(1)

# Separate target variable
X = train_df.drop("median_house_value", axis=1)
y = train_df["median_house_value"]

# Identify numerical features for preprocessing
numerical_features = X.select_dtypes(include=np.number).columns

# Base XGBoost Model Parameters
base_xgb_params = {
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

def run_experiment(pipeline_steps, xgb_params_config, experiment_name):
    """
    Runs a cross-validation experiment with specified preprocessing pipeline
    and XGBoost parameters, returning the final validation RMSE.
    """
    print(f"\n--- Running Experiment: {experiment_name} ---")

    # Build the preprocessor pipeline
    preprocessor = Pipeline(steps=pipeline_steps)

    # Apply preprocessing to numerical features
    X_processed = preprocessor.fit_transform(X[numerical_features])
    X_processed_df = pd.DataFrame(X_processed, columns=numerical_features, index=X.index)

    # Cross-validation setup
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    oof_predictions = np.zeros(X_processed_df.shape[0])
    
    # Check if early stopping is enabled in the current configuration
    use_early_stopping = 'early_stopping_rounds' in xgb_params_config and xgb_params_config['early_stopping_rounds'] is not None

    for fold, (train_index, val_index) in enumerate(kf.split(X_processed_df, y)):
        X_train, X_val = X_processed_df.iloc[train_index], X_processed_df.iloc[val_index]
        y_train, y_val = y.iloc[train_index], y.iloc[val_index]

        model = xgb.XGBRegressor(**xgb_params_config)

        fit_params = {}
        if use_early_stopping:
            fit_params['eval_set'] = [(X_val, y_val)]
            fit_params['verbose'] = False # Suppress verbose output for clean console

        model.fit(X_train, y_train, **fit_params)

        oof_preds_fold = model.predict(X_val)
        oof_predictions[val_index] = oof_preds_fold
    
    final_validation_rmse = np.sqrt(mean_squared_error(y, oof_predictions))
    print(f"Overall Validation RMSE for {experiment_name}: {final_validation_rmse:.6f}")
    return final_validation_rmse

# --- Base Case: Original Solution ---
base_pipeline_steps = [
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler())
]
base_rmse = run_experiment(base_pipeline_steps, base_xgb_params, "Base Solution (Original)")

# --- Ablation 1: Remove StandardScaler ---
# This checks the impact of feature scaling.
no_scaler_pipeline_steps = [
    ('imputer', SimpleImputer(strategy='median'))
]
no_scaler_rmse = run_experiment(no_scaler_pipeline_steps, base_xgb_params, "Ablation: No StandardScaler")

# --- Ablation 2: Remove Early Stopping ---
# This checks the impact of the early stopping mechanism on preventing overfitting.
no_early_stopping_xgb_params = base_xgb_params.copy()
no_early_stopping_xgb_params.pop('early_stopping_rounds', None) # Remove early_stopping_rounds parameter

# When early stopping is removed, the model will train for the full n_estimators (2000 in this case).
# We still pass eval_set to fit, but it's not used for early stopping.
no_early_stopping_rmse = run_experiment(base_pipeline_steps, no_early_stopping_xgb_params, "Ablation: No Early Stopping")


# --- Ablation Study Summary and Performance Impact ---
print("\n--- Ablation Study Summary ---")
print(f"Base Solution RMSE:                      {base_rmse:.6f}")
print(f"Ablation (No StandardScaler) RMSE:       {no_scaler_rmse:.6f}")
print(f"Ablation (No Early Stopping) RMSE:       {no_early_stopping_rmse:.6f}")

print("\n--- How modifications affect performance (Change in RMSE from Base) ---")
change_no_scaler = no_scaler_rmse - base_rmse
change_no_early_stopping = no_early_stopping_rmse - base_rmse

print(f"Removing StandardScaler:               {change_no_scaler:+.6f} (positive means worse, negative means better)")
print(f"Removing Early Stopping:               {change_no_early_stopping:+.6f} (positive means worse, negative means better)")

# --- Conclusion: Contribution Analysis ---
print("\n--- Contribution Analysis ---")

# Determine which ablation led to the largest degradation (or improvement)
impacts = {
    "StandardScaler": change_no_scaler,
    "Early Stopping": change_no_early_stopping
}

# Identify the component whose removal caused the largest positive change (worsening)
most_impactful_component = None
max_degradation = 0

for component, degradation in impacts.items():
    if degradation > max_degradation:
        max_degradation = degradation
        most_impactful_component = component

if most_impactful_component:
    print(f"The removal of '{most_impactful_component}' resulted in the largest degradation in performance (RMSE increased by {max_degradation:.6f}).")
    print(f"Therefore, '{most_impactful_component}' appears to contribute the most to the overall performance of the original solution, likely by {'improving feature distributions' if most_impactful_component == 'StandardScaler' else 'preventing overfitting'}.")
elif all(impact < 0 for impact in impacts.values()):
    print("Interestingly, removing either component resulted in a slight improvement in performance compared to the base solution. Further tuning might be beneficial.")
else:
    print("Neither of the ablated components showed a significantly larger positive impact on performance than the other when removed. Their contributions might be similar or minor.")

