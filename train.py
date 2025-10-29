import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
import joblib
import numpy as np
import warnings

# Suppress warnings for cleaner output
from sklearn.exceptions import ConvergenceWarning
warnings.filterwarnings("ignore", category=ConvergenceWarning)
warnings.filterwarnings("ignore", category=UserWarning)


print("Starting model training script...")

# --- 1. Data Loading ---
try:
    orders = pd.read_csv('data/orders.csv')
    delivery = pd.read_csv('data/delivery_performance.csv')
    routes = pd.read_csv('data/routes_distance.csv')
    print("All CSV files loaded successfully.")
except FileNotFoundError:
    print("---")
    print("ERROR: Could not find the data files.")
    print("Please make sure you have a folder named 'data' with all 7 CSVs inside.")
    print("---")
    exit()

# --- 2. Data Merging and Prep ---
print("Merging datasets...")
merged_df = pd.merge(orders, delivery, on='Order_ID')
merged_df = pd.merge(merged_df, routes, on='Order_ID')
print(f"Initial merged shape (complete orders): {merged_df.shape}")

merged_df['Promised_Delivery_Days'] = pd.to_numeric(merged_df['Promised_Delivery_Days'], errors='coerce')
merged_df['Actual_Delivery_Days'] = pd.to_numeric(merged_df['Actual_Delivery_Days'], errors='coerce')

# --- 3. Feature Engineering ---
merged_df = merged_df.dropna(subset=['Promised_Delivery_Days', 'Actual_Delivery_Days'])
merged_df['is_delayed'] = (merged_df['Actual_Delivery_Days'] > merged_df['Promised_Delivery_Days']).astype(int)
print(f"Total delayed orders in training data: {merged_df['is_delayed'].sum()}")

# --- 4. Prep for ML ---
input_features = [
    'Customer_Segment', 'Priority', 'Product_Category', 
    'Origin', 'Destination', 'Carrier', 'Distance_KM', 
    'Traffic_Delay_Minutes', 'Weather_Impact'
]
target_variable = 'is_delayed'

merged_df['Weather_Impact'] = pd.to_numeric(merged_df['Weather_Impact'], errors='coerce')

X = merged_df[input_features]
y = merged_df[target_variable]

# --- 5. Building the ML Pipeline ---
categorical_cols = ['Customer_Segment', 'Priority', 'Product_Category', 'Origin', 'Destination', 'Carrier']
numerical_cols = ['Distance_KM', 'Traffic_Delay_Minutes', 'Weather_Impact']

numeric_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler())
])

categorical_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='constant', fill_value='missing')),
    ('onehot', OneHotEncoder(handle_unknown='ignore'))
])

data_preprocessor = ColumnTransformer(
    transformers=[
        ('num', numeric_transformer, numerical_cols),
        ('cat', categorical_transformer, categorical_cols)
    ])

# --- 6. Reverting to Simple, Stable RandomForest ---
# NO tuning, as it was overfitting our tiny dataset.
# We're creating a simple, general model.
model_pipeline = Pipeline(steps=[
    ('preprocessor', data_preprocessor),
    ('classifier', RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1))
])

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print("Starting model training (stable version)...")

# Fit the simple model
model_pipeline.fit(X_train, y_train)

# --- 7. Evaluate the Stable Model ---
print("Training complete.")
accuracy = model_pipeline.score(X_test, y_test)
print(f"Accuracy on *test set* with stable model: {accuracy * 100:.2f}%")

# --- 8. Save Files for the App ---
print("Saving feature names...")
try:
    # We get the feature names from this model's preprocessor
    feature_names = model_pipeline.named_steps['preprocessor'].get_feature_names_out()
    joblib.dump(feature_names, 'feature_names.pkl')
    print("Feature names saved to 'feature_names.pkl'.")
except Exception as e:
    print(f"Warning: Could not save feature names. {e}")

# Save the *best* model pipeline
joblib.dump(model_pipeline, 'delivery_model.pkl')
print("Best model saved as 'delivery_model.pkl'. Ready to run the app!")

