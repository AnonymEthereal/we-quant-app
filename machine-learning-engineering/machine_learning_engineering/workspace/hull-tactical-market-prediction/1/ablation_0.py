
import pandas as pd
import numpy as np
import lightgbm as lgb
from sklearn.metrics import mean_squared_error
from sklearn.ensemble import RandomForestRegressor

def run_scenario(scenario_name, enable_lagged_features, enable_random_forest_and_ensemble):
    """
    Runs a specific scenario for the ablation study.
    Args:
        scenario_name (str): Name of the current scenario.
        enable_lagged_features (bool): If True, lagged features are created.
        enable_random_forest_and_ensemble (bool): If True, RandomForest is trained and predictions are ensembled.
    Returns:
        float: RMSE for the current scenario.
    """
    print(f"\n--- Running Scenario: {scenario_name} ---")

    # 1. Load Data
    train_df = pd.read_csv('./input/train.csv')
    train_df = train_df.sort_values(by='date_id').reset_index(drop=True)

    # 2. Identify Target and Feature Columns
    TARGET_COL = 'forward_returns'
    base_features = [col for col in train_df.columns if col.startswith(('M', 'E', 'I', 'P', 'V', 'S', 'MOM', 'D'))]
    base_features.extend(['risk_free_rate', 'market_forward_excess_returns'])
    base_features = list(dict.fromkeys(base_features))

    # 3. Feature Engineering (Lagged Features)
    lagged_feature_names = []
    if enable_lagged_features:
        features_to_lag_source = ['forward_returns', 'risk_free_rate', 'market_forward_excess_returns']
        for feature in features_to_lag_source:
            new_lag_col_name = f'lagged_{feature}_1'
            train_df[new_lag_col_name] = train_df[feature].shift(1)
            lagged_feature_names.append(new_lag_col_name)

    all_features = base_features + lagged_feature_names
    final_features = [col for col in all_features if col in train_df.columns and col != TARGET_COL]

    # 4. Handle Missing Values
    train_df.dropna(subset=[TARGET_COL], inplace=True)
    for col in final_features:
        if col in train_df.columns:
            train_df[col].ffill(inplace=True)
            train_df[col].fillna(0, inplace=True)

    X = train_df[final_features]
    y = train_df[TARGET_COL]

    # 5. Time-Series Split for Validation
    unique_dates = train_df['date_id'].unique()
    validation_days_count = min(180, int(len(unique_dates) * 0.2))
    if validation_days_count == 0 and len(unique_dates) > 1:
        validation_days_count = 1
    if validation_days_count == 0:
        raise ValueError("Not enough unique dates in the dataset for a meaningful train-validation split.")
    split_date_id = unique_dates[-validation_days_count]

    X_train = X[train_df['date_id'] < split_date_id]
    y_train = y[train_df['date_id'] < split_date_id]
    X_val = X[train_df['date_id'] >= split_date_id]
    y_val = y[train_df['date_id'] >= split_date_id]

    # 6. Initialize and Train LightGBM Regressor Model
    model_lgb = lgb.LGBMRegressor(
        objective='regression', metric='rmse', n_estimators=1000,
        learning_rate=0.05, num_leaves=31, random_state=42, n_jobs=-1
    )
    model_lgb.fit(X_train, y_train,
                  eval_set=[(X_val, y_val)],
                  eval_metric='rmse',
                  callbacks=[lgb.early_stopping(stopping_rounds=50, verbose=False)])

    lgb_predictions = model_lgb.predict(X_val)

    # 7. Initialize and Train RandomForest Regressor Model (optional)
    if enable_random_forest_and_ensemble:
        model_rf = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
        model_rf.fit(X_train, y_train)
        rf_predictions = model_rf.predict(X_val)
        # 9. Ensemble the predictions
        ensemble_predictions = (lgb_predictions + rf_predictions) / 2
    else:
        # If no RF/Ensembling, use only LGBM predictions
        ensemble_predictions = lgb_predictions

    # 10. Evaluate the Model
    rmse = np.sqrt(mean_squared_error(y_val, ensemble_predictions))
    print(f"Scenario '{scenario_name}' RMSE: {rmse:.6f}")
    return rmse

if __name__ == "__main__":
    # --- Baseline Scenario ---
    # Original solution: lagged features ON, RandomForest and Ensembling ON
    baseline_rmse = run_scenario("Baseline (Full Solution)", True, True)

    # --- Ablation 1: No Lagged Features ---
    # Disable lagged feature creation, keep RandomForest and Ensembling
    ablation_no_lagged_features_rmse = run_scenario("Ablation: No Lagged Features", False, True)

    # --- Ablation 2: LightGBM Only (No RandomForest, No Ensembling) ---
    # Keep lagged features, disable RandomForest and Ensembling
    ablation_lgbm_only_rmse = run_scenario("Ablation: LightGBM Only", True, False)

    print("\n--- Ablation Study Summary ---")
    print(f"Baseline RMSE (Full Solution): {baseline_rmse:.6f}")
    print(f"Ablation RMSE (No Lagged Features): {ablation_no_lagged_features_rmse:.6f}")
    print(f"Ablation RMSE (LightGBM Only): {ablation_lgbm_only_rmse:.6f}")

    # Determine which part contributed the most
    # A higher RMSE in an ablation scenario compared to the baseline indicates that the removed part
    # was beneficial, and its removal significantly hurt performance.
    impact_lagged_features = ablation_no_lagged_features_rmse - baseline_rmse
    impact_ensembling = ablation_lgbm_only_rmse - baseline_rmse

    if impact_lagged_features <= 0 and impact_ensembling <= 0:
        print("\nAll ablations performed equal or better than the baseline. This suggests the removed components do not significantly contribute positively to performance in this specific validation setup, or their contribution is negligible.")
    elif impact_lagged_features >= impact_ensembling:
        print(f"\nBased on this ablation study, 'Lagged Features' engineering contributes the most to the overall performance. Removing it caused an increase in RMSE of {impact_lagged_features:.6f}.")
    else:
        print(f"\nBased on this ablation study, 'Ensembling with RandomForest' contributes the most to the overall performance. Removing it (and RandomForest) caused an increase in RMSE of {impact_ensembling:.6f}.")

