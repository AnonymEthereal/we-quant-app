
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
import xgboost as xgb
import os

# --- Helper function for data loading and preprocessing ---
def _load_and_preprocess_data(data_path='./input/bank-full.csv'):
    """
    Loads the Bank Marketing dataset, preprocesses it, and splits it into
    training and validation sets. Creates a dummy file if not found for demonstration.
    """
    try:
        df = pd.read_csv(data_path, sep=';')
    except FileNotFoundError:
        print(f"Error: The file '{data_path}' was not found. Please ensure it's in the './input/' directory.")
        # Create a dummy CSV for demonstration purposes if file not found
        print("Creating a dummy CSV for demonstration purposes...")
        data = {
            'age': [30, 45, 50, 35, 40, 32, 28, 55, 60, 48],
            'job': ['unemployed', 'services', 'management', 'student', 'technician', 'admin.', 'blue-collar', 'retired', 'self-employed', 'entrepreneur'],
            'marital': ['married', 'single', 'married', 'single', 'married', 'single', 'married', 'divorced', 'married', 'single'],
            'education': ['primary', 'secondary', 'tertiary', 'secondary', 'primary', 'tertiary', 'secondary', 'primary', 'tertiary', 'secondary'],
            'default': ['no', 'no', 'yes', 'no', 'no', 'no', 'yes', 'no', 'no', 'no'],
            'balance': [1787, 1000, 50, 2000, 800, 1500, 200, 3000, 1200, 900],
            'housing': ['no', 'yes', 'yes', 'no', 'yes', 'no', 'yes', 'no', 'yes', 'no'],
            'loan': ['no', 'no', 'yes', 'no', 'no', 'no', 'yes', 'no', 'no', 'no'],
            'contact': ['cellular', 'telephone', 'cellular', 'cellular', 'telephone', 'cellular', 'telephone', 'cellular', 'telephone', 'cellular'],
            'day': [19, 15, 20, 25, 10, 8, 22, 11, 14, 28],
            'month': ['oct', 'jul', 'aug', 'may', 'apr', 'jan', 'jun', 'nov', 'feb', 'mar'],
            'duration': [79, 100, 300, 150, 200, 400, 50, 120, 250, 180],
            'campaign': [1, 2, 1, 3, 1, 2, 1, 4, 1, 2],
            'pdays': [-1, 300, -1, 100, -1, 150, -1, 90, -1, 200],
            'previous': [0, 1, 0, 2, 0, 1, 0, 3, 0, 1],
            'poutcome': ['unknown', 'failure', 'unknown', 'success', 'unknown', 'failure', 'unknown', 'success', 'unknown', 'failure'],
            'y': ['no', 'yes', 'no', 'yes', 'no', 'yes', 'no', 'yes', 'no', 'yes']
        }
        df = pd.DataFrame(data)
        # Ensure 'input' directory exists if we create a dummy file
        os.makedirs(os.path.dirname(data_path), exist_ok=True)
        df.to_csv(data_path, sep=';', index=False)
        print(f"Dummy file created at '{data_path}'. Please replace with actual data for meaningful results.")
        print("Note: With dummy data, ROC AUC scores might be unstable or misleading due to small sample size.")
    except Exception as e:
        print(f"An error occurred while loading the dataset: {e}")
        return None, None, None, None

    # Separate target variable 'y' from features
    df['y'] = df['y'].apply(lambda x: 1 if x == 'yes' else 0)
    X = df.drop('y', axis=1)
    y = df['y']

    # Identify categorical and numerical features
    numerical_features = ['age', 'balance', 'day', 'duration', 'campaign', 'pdays', 'previous']
    categorical_features = ['job', 'marital', 'education', 'default', 'housing', 'loan', 'contact', 'month', 'poutcome']

    # Split data into training and validation sets
    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    # Create preprocessing pipelines
    numerical_transformer = StandardScaler()
    categorical_transformer = OneHotEncoder(handle_unknown='ignore')

    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numerical_transformer, numerical_features),
            ('cat', categorical_transformer, categorical_features)
        ],
        remainder='passthrough'
    )

    X_train_processed = preprocessor.fit_transform(X_train)
    X_val_processed = preprocessor.transform(X_val)

    return X_train_processed, X_val_processed, y_train, y_val

# --- Main ablation study function ---
def perform_ablation_study():
    """
    Performs an ablation study on the Bank Marketing prediction solution.
    It evaluates the full ensemble, then individual models, to understand
    their contribution to the overall performance.
    """
    X_train_processed, X_val_processed, y_train, y_val = _load_and_preprocess_data()

    if X_train_processed is None:
        return

    # Dictionary to store results for printing
    results = {}

    # --- BASELINE: Logistic Regression + XGBoost Ensemble ---
    print("\n--- Running Baseline Model (LR + XGBoost Ensemble) ---")
    # Train Logistic Regression model
    lr_model = LogisticRegression(solver='liblinear', random_state=42, class_weight='balanced', max_iter=1000)
    lr_model.fit(X_train_processed, y_train)
    y_pred_proba_lr = lr_model.predict_proba(X_val_processed)[:, 1]

    # Train XGBoost model
    xgb_model = xgb.XGBClassifier(
        objective='binary:logistic',
        eval_metric='logloss',
        use_label_encoder=False,
        random_state=42,
        n_estimators=100
    )
    xgb_model.fit(X_train_processed, y_train)
    y_pred_proba_xgb = xgb_model.predict_proba(X_val_processed)[:, 1]

    # Ensemble predictions by simple averaging
    y_pred_proba_ensemble = (y_pred_proba_lr + y_pred_proba_xgb) / 2
    baseline_score = roc_auc_score(y_val, y_pred_proba_ensemble)
    results['Baseline (LR + XGBoost Ensemble)'] = baseline_score

    # --- ABLATION 1: Only Logistic Regression ---
    print("\n--- Running Ablation 1 (Only Logistic Regression) ---")
    # Use predictions from the LR model trained above
    only_lr_score = roc_auc_score(y_val, y_pred_proba_lr)
    results['Ablation: Only Logistic Regression'] = only_lr_score

    # --- ABLATION 2: Only XGBoost ---
    print("\n--- Running Ablation 2 (Only XGBoost) ---")
    # Use predictions from the XGBoost model trained above
    only_xgb_score = roc_auc_score(y_val, y_pred_proba_xgb)
    results['Ablation: Only XGBoost'] = only_xgb_score

    # --- Print all ablation study results ---
    print("\n--- Ablation Study Results Summary ---")
    for ablation_name, score in results.items():
        print(f"- {ablation_name}: ROC AUC = {score:.4f}")

    # --- Determine which part contributes the most ---
    print("\n--- Contribution Analysis ---")

    # Contribution is assessed by measuring the performance drop when a component is removed
    drop_from_removing_lr = baseline_score - only_xgb_score
    drop_from_removing_xgb = baseline_score - only_lr_score

    print(f"Performance drop if Logistic Regression is removed (i.e., using only XGBoost): {drop_from_removing_lr:.4f}")
    print(f"Performance drop if XGBoost is removed (i.e., using only Logistic Regression): {drop_from_removing_xgb:.4f}")

    if drop_from_removing_lr > drop_from_removing_xgb:
        print(f"\nBased on this ablation study, the Logistic Regression model contributes more to the overall ensemble performance (larger drop when removed).")
    elif drop_from_removing_xgb > drop_from_removing_lr:
        print(f"\nBased on this ablation study, the XGBoost model contributes more to the overall ensemble performance (larger drop when removed).")
    else:
        print(f"\nBoth Logistic Regression and XGBoost models contribute similarly to the overall ensemble performance.")
    
    # Check if ensembling itself provides a benefit
    max_individual_score = max(only_lr_score, only_xgb_score)
    if baseline_score > max_individual_score:
        ensemble_gain = baseline_score - max_individual_score
        print(f"The ensembling process also contributes positively, providing a gain of {ensemble_gain:.4f} ROC AUC over the best individual model.")
    else:
        print(f"The ensembling process did not show a positive contribution beyond the best individual model.")


if __name__ == "__main__":
    perform_ablation_study()
