# this file is called preprocessing.py
import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.feature_selection import SelectKBest, f_classif  # Added missing imports


# 1. LOAD DATA
# ============================================================
def load_data(train_path, test_path):
    train = pd.read_csv(train_path)
    test = pd.read_csv(test_path)

    print(f"Loaded: train ({train.shape}) | test ({test.shape})")
    print(f"Columns: {list(train.columns)}")

    if 'price' in train.columns:
        print("Target column: price")
        print(f"Distribution: {dict(train['price'].value_counts())}")

    missing = train.isnull().sum()[train.isnull().sum() > 0]
    if len(missing) > 0:
        print("Missing values:")
        print(missing)
    else:
        print("No missing values found")

    return train, test


# 2. REMOVE DUPLICATES
# ============================================================
def remove_duplicates(train):
    train_clean = train.drop_duplicates()
    print(f"After removing duplicates: {train_clean.shape}")
    return train_clean


# 3. ENCODE FEATURES
# ============================================================
def encode_features(X_train, X_test, Y_train):
    categorical_cols = X_train.select_dtypes(include=['object']).columns
    numerical_cols = X_train.select_dtypes(include=[np.number]).columns

    print(f"\nCategorical features: {list(categorical_cols)}")
    print(f"Numerical features: {list(numerical_cols)}")

    print("\nENCODING CATEGORICAL VARIABLES...")
    label_encoders = {}

    for col in categorical_cols:
        le = LabelEncoder()
        all_values = pd.concat([X_train[col], X_test[col]]).astype(str).unique()
        le.fit(all_values)

        X_train[col] = le.transform(X_train[col].astype(str))
        X_test[col] = le.transform(X_test[col].astype(str))

        label_encoders[col] = le
        print(f"   Encoded {col} - {len(le.classes_)} classes")

    print("\nENCODING TARGET VARIABLE...")
    target_encoder = LabelEncoder()
    Y_train_encoded = target_encoder.fit_transform(Y_train)

    print("   Mapping:", dict(zip(target_encoder.classes_, target_encoder.transform(target_encoder.classes_))))

    return X_train, X_test, Y_train_encoded, numerical_cols


# 4. OUTLIER REMOVAL
# ============================================================
def remove_impossible_outliers(X_train, Y_train, numerical_cols):
    print("\nSMART OUTLIER REMOVAL")
    print("=" * 50)

    original_size = len(X_train)

    realistic_ranges = {
        'rating': (0, 100),
        'Core_Count': (1, 16),
        'Clock_Speed_GHz': (0.5, 4.0),
        'RAM Size GB': (4, 24),
        'Storage Size GB': (16, 1024),
        'battery_capacity': (1000, 8000),
        'fast_charging_power': (0, 200),
        'Screen_Size': (4.0, 8.5),
        'Resolution_Width': (480, 3840),
        'Resolution_Height': (800, 3840),
        'Refresh_Rate': (30, 240),
        'primary_rear_camera_mp': (5, 200),
        'num_rear_cameras': (1, 5),
        'primary_front_camera_mp': (5, 60),
        'num_front_cameras': (0, 3),
    }

    valid_mask = pd.Series(True, index=X_train.index)
    removed_count = 0

    for col in numerical_cols:
        if col in realistic_ranges:
            min_val, max_val = realistic_ranges[col]
            mask = (X_train[col] < min_val) | (X_train[col] > max_val)

            if mask.sum() > 0:
                print(f"   {col}: removed {mask.sum()} impossible values")
                valid_mask &= ~mask
                removed_count += mask.sum()

    X_clean = X_train[valid_mask].copy()
    Y_clean = Y_train[valid_mask]

    print(f"\nTotal removed: {removed_count}")
    print(f"Remaining rows: {len(X_clean)}/{original_size}")

    return X_clean, Y_clean


# 5. SCALING
# ============================================================
def scale_data(X_train, X_test, numerical_cols):
    print("\nScaling numerical features...")
    scaler = StandardScaler()

    X_train[numerical_cols] = scaler.fit_transform(X_train[numerical_cols])
    X_test[numerical_cols] = scaler.transform(X_test[numerical_cols])

    return X_train, X_test


# 6. FEATURE SELECTION
# ============================================================
def select_features(X_train, Y_train, X_test, k=20):
    print("\nSelecting top features...")

    # Ensure k doesn't exceed number of features
    k = min(k, X_train.shape[1])

    selector = SelectKBest(score_func=f_classif, k=k)
    X_train_selected = selector.fit_transform(X_train, Y_train)
    X_test_selected = selector.transform(X_test)

    selected_cols = X_train.columns[selector.get_support()]
    print(f"Selected features ({len(selected_cols)}): {list(selected_cols)}")

    # Convert back to DataFrames for consistency with save_processed
    X_train_selected = pd.DataFrame(X_train_selected, columns=selected_cols, index=X_train.index)
    X_test_selected = pd.DataFrame(X_test_selected, columns=selected_cols, index=X_test.index)

    return X_train_selected, X_test_selected, selected_cols


# 7. SAVE OUTPUT
# ============================================================
def save_processed(X_train, X_test, Y_train):
    print("\nSaving cleaned datasets...")
    X_train.to_csv('X_train_cleaned.csv', index=False)
    X_test.to_csv('X_test_cleaned.csv', index=False)
    pd.DataFrame({'price': Y_train}).to_csv('Y_train_cleaned.csv', index=False)
    print("Saved successfully!")


def full_preprocessing_pipeline():
    train, test = load_data('train.csv', 'test.csv')
    train_clean = remove_duplicates(train)
    X_train = train_clean.drop(columns=['price', 'rating'])
    Y_train = train_clean['price']
    X_test = test.drop(columns=['price', 'rating'])
    X_train, X_test, Y_train_encoded, numerical_cols = encode_features(X_train, X_test, Y_train)
    X_train_clean, Y_train_clean = remove_impossible_outliers(X_train, Y_train_encoded, numerical_cols)
    X_train_clean, X_test = scale_data(X_train_clean, X_test, numerical_cols)
    X_train_final, X_test_final, selected_cols = select_features(X_train_clean, Y_train_clean, X_test, k=20)
    save_processed(X_train_final, X_test_final, Y_train_clean)
    return X_train_final, X_test_final, Y_train_clean
