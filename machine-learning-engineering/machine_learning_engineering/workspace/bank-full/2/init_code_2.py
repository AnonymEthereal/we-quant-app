
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score
import xgboost as xgb
import os

def run_xgb_bank_marketing():
    """
    Loads the Bank Marketing dataset, preprocesses it, trains an XGBoost Classifier,
    and evaluates its performance using ROC AUC score.
    """
    data_path = './input/bank-full.csv'

    # Load the dataset
    # The separator for this dataset is typically ';'
    try:
        df = pd.read_csv(data_path, sep=';')
    except FileNotFoundError:
        print(f"Error: The file '{data_path}' was not found. Please ensure it's in the './input/' directory.")
        return
    except Exception as e:
        print(f"An error occurred while loading the dataset: {e}")
        return

    # Separate features (X) and target (y)
    # Convert 'yes'/'no' in the target variable 'y' to 1/0
    df['y'] = df['y'].map({'yes': 1, 'no': 0})
    X = df.drop('y', axis=1)
    y = df['y']

    # Split data into training and validation sets
    # Using stratify=y to maintain the proportion of classes in both train and validation sets
    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    # Identify categorical columns for one-hot encoding
    # XGBoost works best with numerical input, so one-hot encoding is a standard practice for categories.
    categorical_cols = X.select_dtypes(include=['object', 'category']).columns

    # Apply One-Hot Encoding to categorical features for both training and validation sets
    X_train_processed = pd.get_dummies(X_train, columns=categorical_cols, drop_first=False)
    X_val_processed = pd.get_dummies(X_val, columns=categorical_cols, drop_first=False)

    # Align columns between training and validation sets after one-hot encoding
    # This step is crucial to ensure both datasets have the same features in the same order.
    train_cols = X_train_processed.columns
    val_cols = X_val_processed.columns

    missing_in_val = set(train_cols) - set(val_cols)
    for c in missing_in_val:
        X_val_processed[c] = 0

    missing_in_train = set(val_cols) - set(train_cols)
    for c in missing_in_train:
        X_train_processed[c] = 0
    
    # Ensure the order of columns is the same
    X_val_processed = X_val_processed[train_cols]

    # Initialize and train the XGBoost Classifier
    # objective='binary:logistic' for binary classification
    # eval_metric='logloss' is a good metric for binary classification
    # use_label_encoder=False to suppress a deprecation warning
    xgb_model = xgb.XGBClassifier(
        objective='binary:logistic',
        eval_metric='logloss',
        use_label_encoder=False,
        random_state=42,
        n_estimators=100 # A reasonable default number of trees
    )

    xgb_model.fit(X_train_processed, y_train)

    # Predict probabilities on the validation set
    # We need probabilities for ROC AUC score
    y_pred_proba = xgb_model.predict_proba(X_val_processed)[:, 1]

    # Evaluate the model using ROC AUC score
    # ROC AUC is a suitable metric for binary classification, especially with imbalanced datasets
    final_validation_score = roc_auc_score(y_val, y_pred_proba)

    # Print the final validation performance as required
    print(f"Final Validation Performance: {final_validation_score}")

if __name__ == "__main__":
    run_xgb_bank_marketing()
