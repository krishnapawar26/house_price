import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

# --- 1. LOAD DATA ---
print("⏳ Loading data...")
df = pd.read_csv("Bengaluru_House_Data.csv")

# Keep only relevant columns for simplicity
df = df[['location', 'size', 'total_sqft', 'bath', 'price']]
print(f"Data shape: {df.shape}")

# --- 2. DATA CLEANING (The Hard Part!) ---

# A. Drop missing values
df = df.dropna()

# B. Clean 'size' column (Mix of "2 BHK" and "4 Bedroom")
# We want just the number (2, 4, etc.)
def clean_bhk(x):
    try:
        token = x.split(' ')[0] # Split "2 BHK" -> take "2"
        return int(token)
    except:
        return None

df['bhk'] = df['size'].apply(clean_bhk)

# C. Clean 'total_sqft' (Some values are ranges like "1133 - 1384")
def convert_sqft_to_num(x):
    tokens = x.split('-')
    if len(tokens) == 2:
        return (float(tokens[0]) + float(tokens[1])) / 2
    try:
        return float(x)
    except:
        return None

df['total_sqft'] = df['total_sqft'].apply(convert_sqft_to_num)
df = df.dropna() # Drop any that failed to convert

# D. Simplify Locations (Too many locations! We group rare ones as 'other')
df['location'] = df['location'].apply(lambda x: x.strip())
location_stats = df['location'].value_counts()
location_stats_less_than_10 = location_stats[location_stats <= 10]

df['location'] = df['location'].apply(lambda x: 'other' if x in location_stats_less_than_10 else x)

print("✅ Data Cleaned!")
print(df.head())

# --- 3. PREPARE FOR AI ---
# Convert 'location' text to numbers using One Hot Encoding (Dummies)
dummies = pd.get_dummies(df.location)
df_final = pd.concat([df, dummies.drop('other', axis='columns')], axis='columns')

# X = Inputs (Square ft, Bathrooms, BHK, Location columns)
# y = Output (Price)
X = df_final.drop(['price', 'location', 'size'], axis='columns')
y = df_final.price

# --- 4. TRAIN MODEL ---
print("🚀 Training Model...")
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=10)

model = LinearRegression()
model.fit(X_train, y_train)

score = model.score(X_test, y_test)
print(f"🎉 Model Accuracy: {score*100:.2f}%")

# --- 5. PREDICTION FUNCTION ---
def predict_price(location, sqft, bath, bhk):
    # Find the column index for the location
    loc_index = -1
    if location in X.columns:
        loc_index = np.where(X.columns == location)[0][0]

    # Create an input array with zeros
    x = np.zeros(len(X.columns))
    x[0] = sqft
    x[1] = bath
    x[2] = bhk
    
    # Set the location column to 1
    if loc_index >= 0:
        x[loc_index] = 1

    return model.predict([x])[0]

# --- TEST IT OUT ---
print("\n--- ESTIMATED PRICES ---")
# format: predict_price(Location, Sqft, Bath, BHK)
print(f"1st Phase JP Nagar (1000 sqft, 2 BHK): ₹ {predict_price('1st Phase JP Nagar', 1000, 2, 2):.2f} Lakhs")
print(f"Indira Nagar (1000 sqft, 2 BHK):       ₹ {predict_price('Indira Nagar', 1000, 2, 2):.2f} Lakhs")
print(f"Whitefield (1500 sqft, 3 BHK):         ₹ {predict_price('Whitefield', 1500, 3, 3):.2f} Lakhs")