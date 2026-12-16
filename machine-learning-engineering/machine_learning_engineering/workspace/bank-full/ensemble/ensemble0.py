
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
import lightgbm as lgb
from sklearn.metrics import roc_auc_score
import xgboost as xgb
import os

# --- Python Solution 1 (Modified for Ensemble) ---
def run_bank_marketing_model_s1():
    """
    Loads the bank marketing dataset, preprocesses it,
    trains LightGBM and Logistic Regression classifiers,
    and returns their individual predictions and the true labels.
    """
    file_path = './input/bank-full.csv'

    # 1. Load data
    try:
        df = pd.read_csv(file_path, sep=';')
    except FileNotFoundError:
        print(f"Error: The file '{file_path}' was not found.")
        print("Please ensure 'bank-full.csv' is located in the './input/' directory.")
        return None, None, None
    except Exception as e:
        print(f"An error occurred while loading the dataset: {e}")
        return None, None, None

    # 2. Separate features (X) and target (y)
    X = df.drop('y', axis=1)
    y = df['y']

    # 3. Preprocessing Target Variable
    le_y = LabelEncoder()
    y = le_y.fit_transform(y)

    # 4. Split data into training and testing sets
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # 5. Define Preprocessing for Features
    categorical_features = X_train.select_dtypes(include=['object']).columns
    numerical_features = X_train.select_dtypes(include=['int64', 'float64']).columns

    preprocessor = ColumnTransformer(
        transformers=[
            ('num', StandardScaler(), numerical_features),
            ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_features)
        ],
        remainder='passthrough'
    )

    X_train_processed = preprocessor.fit_transform(X_train)
    X_test_processed = preprocessor.transform(X_test)

    if hasattr(X_train_processed, "toarray"):
        X_train_processed = X_train_processed.toarray()
        X_test_processed = X_test_processed.toarray()

    # --- Train LightGBM Model ---
    lgbm = lgb.LGBMClassifier(objective='binary', random_state=42)
    lgbm.fit(X_train_processed, y_train)
    y_pred_proba_lgbm = lgbm.predict_proba(X_test_processed)[:, 1]

    # --- Train Logistic Regression Model (from Solution 1) ---
    lr_s1 = LogisticRegression(solver='liblinear', random_state=42)
    lr_s1.fit(X_train_processed, y_train)
    y_pred_proba_lr_s1 = lr_s1.predict_proba(X_test_processed)[:, 1]

    return y_pred_proba_lgbm, y_pred_proba_lr_s1, y_test

# --- Python Solution 2 (Modified for Ensemble) ---
def run_bank_marketing_prediction_s2():
    """
    Loads the Bank Marketing dataset, preprocesses it,
    trains a Logistic Regression model and an XGBoost model,
    and returns their individual predictions and the true labels.
    """

    data_path = './input/bank-full.csv'

    try:
        df = pd.read_csv(data_path, sep=';')
    except FileNotFoundError:
        print(f"Error: The file '{data_path}' was not found. Please ensure it's in the './input/' directory.")
        return None, None, None
    except Exception as e:
        print(f"An error occurred while loading the dataset: {e}")
        return None, None, None

    # Separate target variable 'y' from features
    df['y'] = df['y'].apply(lambda x: 1 if x == 'yes' else 0)
    X = df.drop('y', axis=1)
    y = df['y']

    # Identify categorical and numerical features
    numerical_features = ['age', 'balance', 'day', 'duration', 'campaign', 'pdays', 'previous']
    categorical_features = ['job', 'marital', 'education', 'default', 'housing', 'loan', 'contact', 'month', 'poutcome']

    # Split data into training and validation sets
    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    # Create preprocessing pipelines for numerical and categorical features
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

    # --- Train Logistic Regression Model (from Solution 2 with class_weight) ---
    lr_s2 = LogisticRegression(solver='liblinear', random_state=42, class_weight='balanced')
    lr_s2.fit(X_train_processed, y_train)
    y_pred_proba_lr_s2 = lr_s2.predict_proba(X_val_processed)[:, 1]

    # --- Train XGBoost Model ---
    xgb_model = xgb.XGBClassifier(
        objective='binary:logistic',
        eval_metric='logloss',
        use_label_encoder=False,
        random_state=42,
        n_estimators=100
    )
    xgb_model.fit(X_train_processed, y_train)
    y_pred_proba_xgb = xgb_model.predict_proba(X_val_processed)[:, 1]

    return y_pred_proba_xgb, y_pred_proba_lr_s2, y_val

# --- Main Ensemble Script ---
if __name__ == '__main__':
    # 1. Extract individual model predictions from Solution 1
    lgbm_preds, lr_s1_preds, true_labels = run_bank_marketing_model_s1()

    # 2. Extract individual model predictions from Solution 2
    xgb_preds, lr_s2_preds, _ = run_bank_marketing_prediction_s2() # Discard y_val as it's the same as true_labels from S1

    if lgbm_preds is None or xgb_preds is None:
        print("One or more solutions failed to produce predictions. Cannot proceed with ensembling.")
    else:
        # 3. Combine the extracted predictions using weighted averaging
        # Initial weights (equal weights for simplicity, as per plan)
        w_lgbm = 1.0
        w_lr_s1 = 1.0
        w_xgb = 1.0
        w_lr_s2 = 1.0

        # Calculate the final ensemble predictions
        final_ensemble_preds = (
            w_lgbm * lgbm_preds +
            w_lr_s1 * lr_s1_preds +
            w_xgb * xgb_preds +
            w_lr_s2 * lr_s2_preds
        ) / (w_lgbm + w_lr_s1 + w_xgb + w_lr_s2)

        # 4. Evaluate the combined ensemble
        final_validation_score = roc_auc_score(true_labels, final_ensemble_preds)

        # Print the final validation performance as required
        print(f"Final Validation Performance: {final_validation_score}")

