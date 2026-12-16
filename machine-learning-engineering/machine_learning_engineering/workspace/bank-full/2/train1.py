
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
import xgboost as xgb
import os

def run_bank_marketing_prediction():
    """
    Loads the Bank Marketing dataset, preprocesses it, trains a Logistic Regression model
    and an XGBoost model, ensembles their predictions, and evaluates their performance.
    """

    data_path = './input/bank-full.csv'

    try:
        # Load the dataset
        # The separator is typically ';' for this dataset
        df = pd.read_csv(data_path, sep=';')
    except FileNotFoundError:
        print(f"Error: The file '{data_path}' was not found. Please ensure it's in the './input/' directory.")
        return
    except Exception as e:
        print(f"An error occurred while loading the dataset: {e}")
        return


    # Separate target variable 'y' from features
    # Convert 'yes'/'no' to 1/0 for the target variable
    df['y'] = df['y'].apply(lambda x: 1 if x == 'yes' else 0)
    X = df.drop('y', axis=1)
    y = df['y']

    # Identify categorical and numerical features
    numerical_features = ['age', 'balance', 'day', 'duration', 'campaign', 'pdays', 'previous']
    categorical_features = ['job', 'marital', 'education', 'default', 'housing', 'loan', 'contact', 'month', 'poutcome']

    # Split data into training and validation sets
    # Using stratify=y to maintain the proportion of classes in both train and validation sets
    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    # Create preprocessing pipelines for numerical and categorical features
    numerical_transformer = StandardScaler()
    categorical_transformer = OneHotEncoder(handle_unknown='ignore') # handle_unknown='ignore' for unseen categories

    # Create a column transformer to apply different transformations to different columns
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numerical_transformer, numerical_features),
            ('cat', categorical_transformer, categorical_features)
        ],
        remainder='passthrough' # Keep any other columns (shouldn't be any here)
    )

    # Fit the preprocessor on the training data and transform both training and validation data
    X_train_processed = preprocessor.fit_transform(X_train)
    X_val_processed = preprocessor.transform(X_val)

    # --- Train Logistic Regression Model (from base solution) ---
    # We use Logistic Regression as a simple, interpretable baseline model
    lr_model = LogisticRegression(solver='liblinear', random_state=42, class_weight='balanced')
    lr_model.fit(X_train_processed, y_train)
    y_pred_proba_lr = lr_model.predict_proba(X_val_processed)[:, 1]

    # --- Train XGBoost Model (from reference solution) ---
    xgb_model = xgb.XGBClassifier(
        objective='binary:logistic',
        eval_metric='logloss',
        use_label_encoder=False,  # Suppress deprecation warning
        random_state=42,
        n_estimators=100  # A reasonable default number of trees
    )
    xgb_model.fit(X_train_processed, y_train)
    y_pred_proba_xgb = xgb_model.predict_proba(X_val_processed)[:, 1]

    # --- Ensemble Predictions ---
    # Simple averaging of probabilities from both models
    y_pred_proba_ensemble = (y_pred_proba_lr + y_pred_proba_xgb) / 2

    # Evaluate the ensembled model using ROC AUC score
    # ROC AUC is a suitable metric for binary classification, especially with imbalanced datasets
    final_validation_score = roc_auc_score(y_val, y_pred_proba_ensemble)

    # Print the final validation performance as required
    print(f"Final Validation Performance: {final_validation_score}")

if __name__ == "__main__":
    run_bank_marketing_prediction()
