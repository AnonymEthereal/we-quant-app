
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.base import BaseEstimator, TransformerMixin
import os

# Define file paths
TRAIN_FILE = "./input/train.csv"
TEST_FILE = "./input/test.csv"
SUBMISSION_FILE = "./final/submission.csv"

# Custom Transformer for Feature Engineering
class FeatureEngineer(BaseEstimator, TransformerMixin):
    """
    A custom transformer to create new features for the California Housing dataset.
    New features include: rooms_per_household, population_per_household, and optionally
    bedrooms_per_room.
    """
    def __init__(self, add_bedrooms_per_room=True):
        self.add_bedrooms_per_room = add_bedrooms_per_room

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X_copy = X.copy()
        
        # Create 'rooms_per_household'
        if 'total_rooms' in X_copy.columns and 'households' in X_copy.columns:
            # Avoid division by zero, result will be NaN which SimpleImputer can handle
            X_copy['rooms_per_household'] = X_copy['total_rooms'] / X_copy['households']
        
        # Create 'population_per_household'
        if 'population' in X_copy.columns and 'households' in X_copy.columns:
            X_copy['population_per_household'] = X_copy['population'] / X_copy['households']
        
        # Optionally create 'bedrooms_per_room'
        if self.add_bedrooms_per_room and 'total_bedrooms' in X_copy.columns and 'total_rooms' in X_copy.columns:
            # Avoid division by zero, result will be NaN which SimpleImputer can handle
            X_copy['bedrooms_per_room'] = X_copy['total_bedrooms'] / X_copy['total_rooms']
            
        return X_copy

# Load the datasets
try:
    train_df = pd.read_csv(TRAIN_FILE)
    test_df = pd.read_csv(TEST_FILE)
except FileNotFoundError as e:
    print(f"Error: Missing required data files. Please ensure '{TRAIN_FILE}' and '{TEST_FILE}' are in the './input/' directory. Details: {e}")
    raise # Re-raise the error to halt execution if files are not found

# Separate target variable
X = train_df.drop("median_house_value", axis=1)
y = train_df["median_house_value"]

# --- Pipeline Construction ---
# Step 1: Feature Engineering
# The FeatureEngineer transformer will add new numerical columns.

# Step 2: Preprocessing for numerical features
# Numerical pipeline: Impute missing values with the median, then scale
numerical_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler())
])

# To correctly apply the ColumnTransformer, we need the names of columns
# that will exist *after* the FeatureEngineer step.
# Temporarily apply FeatureEngineer to determine these column names.
temp_fe = FeatureEngineer(add_bedrooms_per_room=True)
X_temp_fe = temp_fe.fit_transform(X)

# Identify all numerical features after feature engineering.
# Assuming all initial features are numerical and engineered features are also numerical.
all_numerical_features_after_fe = X_temp_fe.select_dtypes(include=np.number).columns.tolist()

# Define the ColumnTransformer. It will apply numerical_transformer to all
# numerical columns identified after feature engineering.
preprocessor_combined = ColumnTransformer(
    transformers=[
        ('num', numerical_transformer, all_numerical_features_after_fe)
    ],
    remainder='drop' # Drop any columns not explicitly processed (e.g., if there were original categorical features not handled)
)

# Step 3: Model Training
# Using RandomForestRegressor for robust prediction.
# n_jobs=-1 utilizes all available CPU cores for faster training.
regressor_model = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)

# Create the final model pipeline
model = Pipeline(steps=[
    ('feature_engineer', FeatureEngineer(add_bedrooms_per_room=True)),
    ('preprocessor_combined', preprocessor_combined),
    ('regressor', regressor_model)
])

# --- Model Training and Validation ---
# Split training data for validation to calculate 'Final Validation Performance'
X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)

# Train the pipeline on the training split
model.fit(X_train, y_train)

# Make predictions on the validation set
y_pred_val = model.predict(X_val)

# Calculate Root Mean Squared Error on the validation set
# For scikit-learn versions < 1.4, use np.sqrt(mean_squared_error(y_val, y_pred_val)).
# For scikit-learn >= 1.4, root_mean_squared_error function is available.
# Using np.sqrt(mean_squared_error) for broader compatibility.
final_validation_score = np.sqrt(mean_squared_error(y_val, y_pred_val))
print(f"Final Validation Performance: {final_validation_score}")

# --- Final Prediction and Submission ---
# Retrain the model on the full training data (X, y) for final predictions
model.fit(X, y)

# Make predictions on the test data
test_predictions = model.predict(test_df)

# Ensure the 'final' directory exists for the submission file
os.makedirs(os.path.dirname(SUBMISSION_FILE), exist_ok=True)

# Create submission DataFrame
submission_df = pd.DataFrame({'median_house_value': test_predictions})

# Save to CSV in the specified format
submission_df.to_csv(SUBMISSION_FILE, index=False)

print(f"Submission file saved to {SUBMISSION_FILE}")
