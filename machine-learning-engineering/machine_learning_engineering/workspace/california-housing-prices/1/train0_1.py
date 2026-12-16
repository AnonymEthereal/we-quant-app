
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_squared_error

# Load datasets
try:
    train_df = pd.read_csv('./input/train.csv')
    test_df = pd.read_csv('./input/test.csv')
except FileNotFoundError:
    print("Error: Ensure 'train.csv' and 'test.csv' are in the './input' directory.")
    # In a real environment, you might want to log this or exit more gracefully.
    # For this task, we assume the files will be present as per instructions.
    raise

# Feature Engineering
# Create new features that might provide more information to the model
for df in [train_df, test_df]:
    df['rooms_per_household'] = df['total_rooms'] / df['households']
    df['bedrooms_per_room'] = df['total_bedrooms'] / df['total_rooms']
    df['population_per_household'] = df['population'] / df['households']
    # Handle potential division by zero for new features leading to NaN or inf
    # Imputer will handle NaNs later, but inf might cause issues before scaling
    df.replace([np.inf, -np.inf], np.nan, inplace=True)


# Separate target variable from features
X = train_df.drop('median_house_value', axis=1)
y = train_df['median_house_value']
X_test = test_df.copy()

# Identify numerical features for preprocessing
# This captures all numerical columns including the newly engineered ones.
numerical_features = X.select_dtypes(include=np.number).columns.tolist()

# Create a preprocessing pipeline for numerical features
# It handles missing values (e.g., in 'total_bedrooms' or new features if denominators were zero)
# and scales the features to a standard range.
numerical_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler())
])

# Create a column transformer to apply the numerical preprocessing to all identified numerical features.
preprocessor = ColumnTransformer(
    transformers=[
        ('num', numerical_transformer, numerical_features)
    ])

# Create the full model pipeline
# The pipeline first preprocesses the data and then applies the regression model.
# HistGradientBoostingRegressor is chosen for its good performance, speed, and handling of various data types.
model = Pipeline(steps=[('preprocessor', preprocessor),
                        ('regressor', HistGradientBoostingRegressor(random_state=42))])

# Split the training data into training and validation sets
# This allows us to evaluate the model's performance on unseen data before making final predictions.
X_train_split, X_val_split, y_train_split, y_val_split = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train the model using the training split
model.fit(X_train_split, y_train_split)

# Make predictions on the validation set
val_predictions = model.predict(X_val_split)

# Calculate the Root Mean Squared Error (RMSE) on the validation set
# This metric is specified in the task description.
rmse_val = np.sqrt(mean_squared_error(y_val_split, val_predictions))

# Print the final validation performance as required.
print(f'Final Validation Performance: {rmse_val}')

# Make predictions on the actual test data
test_predictions = model.predict(X_test)

# Format the predictions for submission according to the specified format.
print("median_house_value")
for pred in test_predictions:
    print(f"{pred}")

