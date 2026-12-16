
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
import lightgbm as lgb
import xgboost as xgb
from sklearn.metrics import roc_auc_score
import os

# Solution 1 (modified to return predictions and true labels)
def run_bank_marketing_model():
    """
    Loads the bank marketing dataset, preprocesses it using a unified approach,
    trains LightGBM and Logistic Regression classifiers, ensemblies their predictions,
    and returns the ensemble's predictions and true labels.
    """
    file_path = './input/bank-full.csv'

    # 1. Load data
    try:
        # The dataset uses a semicolon as a separator
        df = pd.read_csv(file_path, sep=';')
    except FileNotFoundError:
        print(f"Error: The file '{file_path}' was not found.")
        print("Please ensure 'bank-full.csv' is located in the './input/' directory.")
        return None, None
    except Exception as e:
        print(f"An error occurred while loading the dataset: {e}")
        return None, None

    # 2. Separate features (X) and target (y)
    X = df.drop('y', axis=1)
    y = df['y']

    # 3. Preprocessing Target Variable
    # Convert 'y' to numerical (0 for 'no', 1 for 'yes')
    le_y = LabelEncoder()
    y = le_y.fit_transform(y)

    # 4. Split data into training and testing sets
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # 5. Define Preprocessing for Features (unified approach for both models)
    # Identify categorical and numerical features from the training set
    categorical_features = X_train.select_dtypes(include=['object']).columns
    numerical_features = X_train.select_dtypes(include=['int64', 'float64']).columns

    # Create a column transformer to apply different transformations to different columns
    # Numerical: Standardize features by removing the mean and scaling to unit variance
    # Categorical: One-hot encode features
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', StandardScaler(), numerical_features),
            ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_features)
        ],
        remainder='passthrough' # Keep any other columns (if present) as they are
    )

    # Apply preprocessing to training and test data
    X_train_processed = preprocessor.fit_transform(X_train)
    X_test_processed = preprocessor.transform(X_test)

    # Convert sparse matrix to dense array for compatibility if necessary
    if hasattr(X_train_processed, "toarray"):
        X_train_processed = X_train_processed.toarray()
        X_test_processed = X_test_processed.toarray()

    # --- Train LightGBM Model ---
    lgbm = lgb.LGBMClassifier(objective='binary', random_state=42)
    lgbm.fit(X_train_processed, y_train)
    y_pred_proba_lgbm = lgbm.predict_proba(X_test_processed)[:, 1]

    # --- Train Logistic Regression Model ---
    lr = LogisticRegression(solver='liblinear', random_state=42)
    lr.fit(X_train_processed, y_train)
    y_pred_proba_lr = lr.predict_proba(X_test_processed)[:, 1]

    # 6. Ensemble the predictions
    # Simple averaging of the predicted probabilities from both models
    y_pred_proba_ensemble = (y_pred_proba_lgbm + y_pred_proba_lr) / 2

    # 7. Return the ensemble predictions and true labels
    return y_pred_proba_ensemble, y_test

# Solution 2 (modified to return predictions and true labels)
def run_bank_marketing_prediction():
    """
    Loads the Bank Marketing dataset, preprocesses it, trains a Logistic Regression model
    and an XGBoost model, ensembles their predictions, and returns the ensemble's
    predictions and true labels.
    """

    data_path = './input/bank-full.csv'

    try:
        # Load the dataset
        df = pd.read_csv(data_path, sep=';')
    except FileNotFoundError:
        print(f"Error: The file '{data_path}' was not found. Please ensure it's in the './input/' directory.")
        return None, None
    except Exception as e:
        print(f"An error occurred while loading the dataset: {e}")
        return None, None


    # Separate target variable 'y' from features
    # Convert 'yes'/'no' to 1/0 for the target variable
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

    # Create a column transformer to apply different transformations to different columns
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numerical_transformer, numerical_features),
            ('cat', categorical_transformer, categorical_features)
        ],
        remainder='passthrough'
    )

    # Fit the preprocessor on the training data and transform both training and validation data
    X_train_processed = preprocessor.fit_transform(X_train)
    X_val_processed = preprocessor.transform(X_val)

    # --- Train Logistic Regression Model (from base solution) ---
    lr_model = LogisticRegression(solver='liblinear', random_state=42, class_weight='balanced')
    lr_model.fit(X_train_processed, y_train)
    y_pred_proba_lr = lr_model.predict_proba(X_val_processed)[:, 1]

    # --- Train XGBoost Model (from reference solution) ---
    xgb_model = xgb.XGBClassifier(
        objective='binary:logistic',
        eval_metric='logloss',
        use_label_encoder=False,
        random_state=42,
        n_estimators=100
    )
    xgb_model.fit(X_train_processed, y_train)
    y_pred_proba_xgb = xgb_model.predict_proba(X_val_processed)[:, 1]

    # --- Ensemble Predictions ---
    # Simple averaging of probabilities from both models
    y_pred_proba_ensemble = (y_pred_proba_lr + y_pred_proba_xgb) / 2

    # Return the ensemble predictions and true labels
    return y_pred_proba_ensemble, y_val


if __name__ == '__main__':
    # 3. Create a new script or section to combine these existing ensembles.
    # Call the modified function from Solution 1
    ensemble_preds_s1, true_labels = run_bank_marketing_model()

    if ensemble_preds_s1 is None:
        print("Error: Solution 1 failed to produce predictions. Exiting.")
    else:
        # Call the modified function from Solution 2
        # Discard y_val as true_labels from Solution 1 are identical due to shared random_state and stratify
        ensemble_preds_s2, _ = run_bank_marketing_prediction()

        if ensemble_preds_s2 is None:
            print("Error: Solution 2 failed to produce predictions. Exiting.")
        else:
            # 4. Combine the two ensemble predictions using simple averaging.
            final_combined_ensemble_preds = (ensemble_preds_s1 + ensemble_preds_s2) / 2

            # 5. Evaluate the final combined ensemble.
            final_validation_score = roc_auc_score(true_labels, final_combined_ensemble_preds)

            # Print this final ROC AUC score.
            print(f'Final Validation Performance: {final_validation_score}')

