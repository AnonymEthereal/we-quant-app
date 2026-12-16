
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

    import os
    import requests
    import pandas as pd

    file_path = './input/bank-full.csv'
    # Public URL for the bank-full.csv dataset (example, may need update if source changes)
    download_url = 'https://raw.githubusercontent.com/madmash/Bank-Marketing-Campaign-Prediction/main/bank-full.csv'

    # 1. Load data
    try:
        # Check if the file exists locally
        if not os.path.exists(file_path):
            print(f"File '{file_path}' not found locally. Attempting to download from '{download_url}'...")
            try:
                # Ensure the target directory exists
                os.makedirs(os.path.dirname(file_path), exist_ok=True)

                # Download the file
                response = requests.get(download_url, stream=True)
                response.raise_for_status() # Raise an HTTPError for bad responses (4xx or 5xx)

                with open(file_path, 'wb') as f:
                    for chunk in response.iter_content(chunk_size=8192):
                        f.write(chunk)
                print(f"Successfully downloaded '{file_path}'.")
            except requests.exceptions.RequestException as e:
                print(f"Error downloading the dataset: {e}")
                print(f"Please ensure you have an internet connection or download 'bank-full.csv' manually and place it in '{file_path}'.")
                return # Exit if download fails
            except Exception as e:
                print(f"An unexpected error occurred during download: {e}")
                print(f"Please ensure 'bank-full.csv' is located in '{file_path}'.")
                return # Exit if download fails

        # The dataset uses a semicolon as a separator
        df = pd.read_csv(file_path, sep=';')

    except FileNotFoundError:
        # This block might still be hit if file permissions are an issue or
        # if the file is deleted immediately after being checked/downloaded.
        print(f"Error: The file '{file_path}' was not found or accessible even after attempted download.")
        print("Please ensure 'bank-full.csv' is located in the './input/' directory with proper permissions.")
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
