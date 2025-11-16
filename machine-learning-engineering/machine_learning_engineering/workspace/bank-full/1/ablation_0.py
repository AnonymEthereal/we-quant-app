
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler, OneHotEncoder, MinMaxScaler
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
import lightgbm as lgb
from sklearn.metrics import roc_auc_score
import numpy as np
import os

def _evaluate_model_configuration(
    X_train, X_test, y_train, y_test,
    use_lgbm=True, use_lr=True, ensemble=True,
    numerical_scaler_type='StandardScaler' # Options: 'StandardScaler', 'MinMaxScaler', None
):
    """
    Helper function to train and evaluate models with specified configurations.
    """
    # Define Preprocessing for Features
    categorical_features = X_train.select_dtypes(include=['object']).columns
    numerical_features = X_train.select_dtypes(include=['int64', 'float64']).columns

    transformers = []

    if len(numerical_features) > 0:
        if numerical_scaler_type == 'StandardScaler':
            transformers.append(('num_standard', StandardScaler(), numerical_features))
        elif numerical_scaler_type == 'MinMaxScaler':
            transformers.append(('num_minmax', MinMaxScaler(), numerical_features))
        # If numerical_scaler_type is None, numerical features are passed through by 'remainder'

    if len(categorical_features) > 0:
        transformers.append(('cat_ohe', OneHotEncoder(handle_unknown='ignore'), categorical_features))

    preprocessor = ColumnTransformer(
        transformers=transformers,
        remainder='passthrough' # Keep other columns (including unscaled numerical if numerical_scaler_type=None)
    )

    # Apply preprocessing
    X_train_processed = preprocessor.fit_transform(X_train)
    X_test_processed = preprocessor.transform(X_test)

    if hasattr(X_train_processed, "toarray"):
        X_train_processed = X_train_processed.toarray()
        X_test_processed = X_test_processed.toarray()

    y_pred_proba_lgbm = None
    y_pred_proba_lr = None
    at_least_one_model_used = False

    if use_lgbm:
        at_least_one_model_used = True
        lgbm = lgb.LGBMClassifier(objective='binary', random_state=42)
        lgbm.fit(X_train_processed, y_train)
        y_pred_proba_lgbm = lgbm.predict_proba(X_test_processed)[:, 1]

    if use_lr:
        at_least_one_model_used = True
        lr = LogisticRegression(solver='liblinear', random_state=42)
        lr.fit(X_train_processed, y_train)
        y_pred_proba_lr = lr.predict_proba(X_test_processed)[:, 1]

    if not at_least_one_model_used:
        raise ValueError("At least one model (LGBM or LR) must be used for evaluation.")

    # Ensemble the predictions or use single model
    if ensemble and use_lgbm and use_lr:
        y_pred_proba_final = (y_pred_proba_lgbm + y_pred_proba_lr) / 2
    elif use_lgbm:
        y_pred_proba_final = y_pred_proba_lgbm
    elif use_lr:
        y_pred_proba_final = y_pred_proba_lr
    else:
        raise ValueError("Ensembling logic error: Should not reach here if at_least_one_model_used is True.")

    # Calculate ROC AUC score
    roc_auc = roc_auc_score(y_test, y_pred_proba_final)
    return roc_auc

# --- Main Ablation Study ---
file_path = './input/bank-full.csv'
try:
    df = pd.read_csv(file_path, sep=';')
except FileNotFoundError:
    print(f"Error: The file '{file_path}' was not found.")
    print("Please ensure 'bank-full.csv' is located in the './input/' directory.")
    exit()
except Exception as e:
    print(f"An error occurred while loading the dataset: {e}")
    exit()

X = df.drop('y', axis=1)
y = df['y']
le_y = LabelEncoder()
y = le_y.fit_transform(y)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

results = {}

# 1. Original Full Model Configuration
print("Evaluating: Original Full Model (LGBM + LR Ensemble, StandardScaler)")
original_roc_auc = _evaluate_model_configuration(
    X_train, X_test, y_train, y_test,
    use_lgbm=True, use_lr=True, ensemble=True,
    numerical_scaler_type='StandardScaler'
)
results['Original Full Model'] = original_roc_auc
print(f'  ROC AUC: {original_roc_auc:.4f}\n')

# 2. Ablation: LightGBM Only (remove Logistic Regression and ensemble)
print("Evaluating Ablation: LightGBM Only (no LR, no ensemble)")
lgbm_only_roc_auc = _evaluate_model_configuration(
    X_train, X_test, y_train, y_test,
    use_lgbm=True, use_lr=False, ensemble=False,
    numerical_scaler_type='StandardScaler'
)
results['LightGBM Only'] = lgbm_only_roc_auc
print(f'  ROC AUC: {lgbm_only_roc_auc:.4f}\n')

# 3. Ablation: Logistic Regression Only (remove LightGBM and ensemble)
print("Evaluating Ablation: Logistic Regression Only (no LGBM, no ensemble)")
lr_only_roc_auc = _evaluate_model_configuration(
    X_train, X_test, y_train, y_test,
    use_lgbm=False, use_lr=True, ensemble=False,
    numerical_scaler_type='StandardScaler'
)
results['Logistic Regression Only'] = lr_only_roc_auc
print(f'  ROC AUC: {lr_only_roc_auc:.4f}\n')

# 4. Ablation: No Numerical Scaling (LGBM + LR Ensemble, numerical passthrough)
print("Evaluating Ablation: No Numerical Scaling (LGBM + LR Ensemble)")
no_scaling_roc_auc = _evaluate_model_configuration(
    X_train, X_test, y_train, y_test,
    use_lgbm=True, use_lr=True, ensemble=True,
    numerical_scaler_type=None
)
results['No Numerical Scaling'] = no_scaling_roc_auc
print(f'  ROC AUC: {no_scaling_roc_auc:.4f}\n')

# --- Summary and Contribution Analysis ---
print("\n--- Ablation Study Results ---")
for name, auc in results.items():
    print(f"{name}: {auc:.4f}")

performance_drops = {
    "Logistic Regression model (its contribution to ensemble)": original_roc_auc - lgbm_only_roc_auc,
    "LightGBM model (its contribution to ensemble)": original_roc_auc - lr_only_roc_auc,
    "StandardScaler for numerical features": original_roc_auc - no_scaling_roc_auc
}

max_drop = -np.inf
most_contributing_part = "None identified (or original model performs worse than ablations, which is unexpected for 'contribution')."

for part, drop in performance_drops.items():
    if drop > max_drop:
        max_drop = drop
        most_contributing_part = part

print(f"\nBased on the ablation study, the part contributing the most to the overall performance (causing the largest drop when ablated) is: {most_contributing_part} with a performance drop of {max_drop:.4f}.")
