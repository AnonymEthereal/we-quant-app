
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
import os

def run_bank_marketing_prediction():
    """
    Loads the Bank Marketing dataset, preprocesses it, trains a Logistic Regression model,
    and evaluates its performance.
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
    # Attributes listed: age, job, marital, education, default, balance, housing, loan,
    # contact, day, month, duration, campaign, pdays, previous, poutcome
    
    # Numerical features
    numerical_features = ['age', 'balance', 'day', 'duration', 'campaign', 'pdays', 'previous']
    
    # Categorical features
    categorical_features = ['job', 'marital', 'education', 'default', 'housing', 'loan', 'contact', 'month', 'poutcome']

    # Create preprocessing pipelines for numerical and categorical features
    numerical_transformer = StandardScaler()
    categorical_transformer = OneHotEncoder(handle_unknown='ignore') # handle_unknown='ignore' to prevent errors for unseen categories [3]

    # Create a column transformer to apply different transformations to different columns
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numerical_transformer, numerical_features),
            ('cat', categorical_transformer, categorical_features)
        ],
        remainder='passthrough' # Keep any other columns (shouldn't be any here)
    )

    # Create a machine learning pipeline
    # We use Logistic Regression as a simple, interpretable baseline model [13]
    model_pipeline = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('classifier', LogisticRegression(solver='liblinear', random_state=42, class_weight='balanced')) # 'liblinear' for small datasets, 'balanced' for imbalance
    ])

    # Split data into training and validation sets
    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    # Train the model
    model_pipeline.fit(X_train, y_train)

    # Make predictions on the validation set
    y_pred_proba = model_pipeline.predict_proba(X_val)[:, 1]

    # Evaluate the model using ROC AUC score
    final_validation_score = roc_auc_score(y_val, y_pred_proba)

    # Print the final validation performance as required
    print(f"Final Validation Performance: {final_validation_score}")

if __name__ == "__main__":
    run_bank_marketing_prediction()
