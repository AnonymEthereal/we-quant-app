
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
import os

# Define the path to the dataset
# Based on the problem description, the dataset has 45211 instances and 16+1 attributes.
# This corresponds to 'bank-full.csv' from the UCI Bank Marketing Dataset.
# The data is expected to be in the './input' directory.
DATA_PATH = './input/bank-full.csv'

def train_and_evaluate_model():
    """
    Loads the Bank Marketing dataset, preprocesses it, trains a Logistic Regression model,
    and evaluates its performance.
    """
    if not os.path.exists(DATA_PATH):
        print(f"Error: Dataset not found at {DATA_PATH}. Please ensure the 'bank-full.csv' file is in the './input/' directory.")
        return

    # Load the dataset
    # The dataset typically uses a semicolon as a separator.
    df = pd.read_csv(DATA_PATH, sep=';')

    # Separate target variable 'y' from features
    X = df.drop('y', axis=1)
    y = df['y']

    # Convert the target variable 'y' to numerical (0 for 'no', 1 for 'yes')
    y = y.map({'no': 0, 'yes': 1})

    # Identify categorical and numerical features
    categorical_features = X.select_dtypes(include=['object']).columns
    numerical_features = X.select_dtypes(include=['int64', 'float64']).columns

    # Create preprocessing pipelines for numerical and categorical features
    numerical_transformer = StandardScaler()
    categorical_transformer = OneHotEncoder(handle_unknown='ignore') # handle_unknown='ignore' prevents errors for unseen categories

    # Create a column transformer to apply different transformations to different columns
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numerical_transformer, numerical_features),
            ('cat', categorical_transformer, categorical_features)
        ])

    # Create a pipeline that first preprocesses the data and then trains a Logistic Regression model
    model_pipeline = Pipeline(steps=[('preprocessor', preprocessor),
                                     ('classifier', LogisticRegression(solver='liblinear', random_state=42))]) # solver='liblinear' is good for small datasets and binary classification

    # Split the data into training and validation sets
    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    # Train the model
    model_pipeline.fit(X_train, y_train)

    # Make predictions on the validation set
    y_pred = model_pipeline.predict(X_val)

    # Evaluate the model
    final_validation_score = accuracy_score(y_val, y_pred)

    # Print the final validation performance as required
    print(f'Final Validation Performance: {final_validation_score}')

if __name__ == "__main__":
    train_and_evaluate_model()

