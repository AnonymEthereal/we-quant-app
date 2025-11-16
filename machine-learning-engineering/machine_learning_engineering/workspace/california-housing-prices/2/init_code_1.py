
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error
import numpy as np
import os

# Define paths to the datasets
input_dir = "./input"
train_file = os.path.join(input_dir, "train.csv")
test_file = os.path.join(input_dir, "test.csv")

# Load the datasets
try:
    train_df = pd.read_csv(train_file)
    test_df = pd.read_csv(test_file)
except FileNotFoundError as e:
    print(f"Error loading data: {e}. Make sure 'train.csv' and 'test.csv' are in the './input' directory.")
    # In a real scenario, you might want to exit or raise the error again.
    # For this task, we'll assume files exist.
    raise

# Separate target variable
X = train_df.drop("median_house_value", axis=1)
y = train_df["median_house_value"]

# Handle missing values
# Calculate median of 'total_bedrooms' from the training data only to avoid data leakage
median_total_bedrooms = X['total_bedrooms'].median()

# Impute missing values in both training and test sets using the training median
X['total_bedrooms'].fillna(median_total_bedrooms, inplace=True)
test_df['total_bedrooms'].fillna(median_total_bedrooms, inplace=True)

# For validation, split the training data
X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)

# Initialize and train the RandomForestRegressor model
# Using n_estimators=100 as a reasonable default, n_jobs=-1 to use all available cores
model = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
model.fit(X_train, y_train)

# Make predictions on the validation set
y_pred_val = model.predict(X_val)

# Calculate Root Mean Squared Error (RMSE) for validation
rmse_val = np.sqrt(mean_squared_error(y_val, y_pred_val))
print(f'Final Validation Performance: {rmse_val}')

# Make predictions on the test set
test_predictions = model.predict(test_df)

# Create submission file
submission_df = pd.DataFrame({'median_house_value': test_predictions})

# Save the submission file
output_dir = "./"
submission_file_path = os.path.join(output_dir, "submission.csv")
submission_df.to_csv(submission_file_path, index=False, header=True)
