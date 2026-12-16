
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import lightgbm as lgb
from sklearn.metrics import roc_auc_score
import os

def run_bank_marketing_model():
    """
    Loads the bank marketing dataset, preprocesses it,
    trains a LightGBM classifier, and evaluates its performance
    using ROC AUC score.
    """
    file_path = './input/bank-full.csv'

    # 1. Load data
    try:
        # The dataset uses a semicolon as a separator
        df = pd.read_csv(file_path, sep=';')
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

    # 3. Preprocessing: Encode categorical features and the target variable
    # Encode target variable 'y'
    le_y = LabelEncoder()
    y = le_y.fit_transform(y) # 'no' becomes 0, 'yes' becomes 1

    # Identify categorical columns for feature encoding
    categorical_cols = X.select_dtypes(include=['object']).columns

    # Apply Label Encoding to categorical features in X
    for col in categorical_cols:
        le = LabelEncoder()
        X[col] = le.fit_transform(X[col])

    # 4. Split data into training and testing sets
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # 5. Initialize and train a LightGBM Classifier
    # LightGBM can handle categorical features directly if specified,
    # but since we already label encoded them, it treats them as numerical.
    # For better performance with native categorical handling, we could
    # convert them to 'category' dtype in pandas and pass `categorical_feature`
    # parameter to LGBMClassifier. However, label encoding is also a valid approach.
    lgbm = lgb.LGBMClassifier(objective='binary', random_state=42)
    lgbm.fit(X_train, y_train)

    # 6. Make predictions on the test set
    # Predict probabilities for the positive class (class 1, i.e., 'yes')
    y_pred_proba = lgbm.predict_proba(X_test)[:, 1]

    # 7. Calculate ROC AUC score
    roc_auc = roc_auc_score(y_test, y_pred_proba)

    # 8. Print the final validation performance
    print(f'Final Validation Performance: {roc_auc}')

if __name__ == '__main__':
    run_bank_marketing_model()

