
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
import lightgbm as lgb
from sklearn.metrics import roc_auc_score
import os
import numpy as np

def run_bank_marketing_model():
    """
    Loads the bank marketing dataset, preprocesses it using a unified approach,
    trains LightGBM and Logistic Regression classifiers, ensemblies their predictions,
    and evaluates the ensemble's performance using ROC AUC score.
    """

    import pandas as pd

    file_path = './input/bank-full.csv'

    # Define explicit dtypes for memory optimization
    # This dataset is common, so these dtypes are based on typical ranges and categories.
    data_types = {
        'age': 'uint8',
        'job': 'category',
        'marital': 'category',
        'education': 'category',
        'default': 'category',  # 'yes'/'no'
        'balance': 'int32',
        'housing': 'category',  # 'yes'/'no'
        'loan': 'category',     # 'yes'/'no'
        'contact': 'category',
        'day': 'uint8',
        'month': 'category',
        'duration': 'uint16',   # Max duration is around 4918, uint16 is sufficient
        'campaign': 'uint8',    # Max campaign is 63, uint8 is sufficient
        'pdays': 'int16',       # -1 for not contacted, max 871. int16 (32767) is sufficient
        'previous': 'uint8',    # Max previous is 275, uint8 (255) is sufficient, if exceeds, uint16
        'poutcome': 'category',
        'y': 'category'         # Target variable 'yes'/'no'
    }

    # 1. Load data
    try:
        # The dataset uses a semicolon as a separator
        df = pd.read_csv(file_path, sep=';', dtype=data_types)
    except FileNotFoundError:
        print(f"Error: The file '{file_path}' was not found.")
        print("Please ensure 'bank-full.csv' is located in the './input/' directory.")
        return
    except Exception as e:
        print(f"An error occurred while loading the dataset: {e}")
        return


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
    # The output of ColumnTransformer can be a sparse matrix, especially with OneHotEncoder
    X_train_processed = preprocessor.fit_transform(X_train)
    X_test_processed = preprocessor.transform(X_test)

    # Convert sparse matrix to dense array for compatibility if necessary
    # Many estimators, including LightGBM and LogisticRegression with certain solvers,
    # can handle sparse matrices directly, but converting to dense is generally safe.
    if hasattr(X_train_processed, "toarray"):
        X_train_processed = X_train_processed.toarray()
        X_test_processed = X_test_processed.toarray()

    # --- Train LightGBM Model ---
    lgbm = lgb.LGBMClassifier(objective='binary', random_state=42)
    lgbm.fit(X_train_processed, y_train)
    y_pred_proba_lgbm = lgbm.predict_proba(X_test_processed)[:, 1]

    # --- Train Logistic Regression Model ---
    # LogisticRegression with 'liblinear' solver, suitable for binary classification
    lr = LogisticRegression(solver='liblinear', random_state=42)
    lr.fit(X_train_processed, y_train)
    y_pred_proba_lr = lr.predict_proba(X_test_processed)[:, 1]

    # 6. Ensemble the predictions
    # Simple averaging of the predicted probabilities from both models
    y_pred_proba_ensemble = (y_pred_proba_lgbm + y_pred_proba_lr) / 2

    # 7. Calculate ROC AUC score for the ensemble
    roc_auc = roc_auc_score(y_test, y_pred_proba_ensemble)

    # 8. Print the final validation performance
    print(f'Final Validation Performance: {roc_auc}')

if __name__ == '__main__':
    run_bank_marketing_model()
