# eda.py - EXPLORATORY DATA ANALYSIS (FUNCTIONAL VERSION)
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

def load_datasets():
    """Load processed and original datasets for EDA."""
    print("=" * 60)
    print("EXPLORATORY DATA ANALYSIS (EDA)")
    print("=" * 60)

    # Check if processed data exists
    if not os.path.exists('X_train_cleaned.csv'):
        print(" Processed data not found! Run preprocessing first.")
        return None, None, None, None

    print("LOADING PROCESSED DATASETS...")

    # Load the cleaned datasets
    X_train_clean = pd.read_csv('X_train_cleaned.csv')
    Y_train_clean = pd.read_csv('Y_train_cleaned.csv')['price']
    X_test = pd.read_csv('X_test_cleaned.csv')

    # Load original data for comparison
    train_original = pd.read_csv('train.csv')

    print(f" Datasets loaded:")
    print(f"   X_train: {X_train_clean.shape}")
    print(f"   Y_train: {Y_train_clean.shape}")
    print(f"   X_test:  {X_test.shape}")

    return X_train_clean, Y_train_clean, X_test, train_original

def setup_plot_style():
    """Set up matplotlib and seaborn styles for plots."""
    try:
        plt.style.use('seaborn-v0_8')
    except:
        plt.style.use('seaborn')  # Fallback for older seaborn versions
    sns.set_palette("husl")

def analyze_target_distribution(Y_train_clean, train_original, save_plots=False):
    """Analyze and visualize target distribution before and after cleaning."""
    print("\n1. TARGET DISTRIBUTION ANALYSIS")
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # Before cleaning
    price_counts_original = train_original['price'].value_counts()
    axes[0].pie(price_counts_original.values, labels=price_counts_original.index,
                autopct='%1.1f%%', startangle=90, colors=['lightcoral', 'lightblue'])
    axes[0].set_title('Original Target Distribution')

    # After cleaning (map encoded values back to labels for readability)
    label_mapping = {0: 'expensive', 1: 'non-expensive'}
    Y_train_labels = Y_train_clean.map(label_mapping)
    price_counts_clean = Y_train_labels.value_counts()
    axes[1].pie(price_counts_clean.values, labels=price_counts_clean.index,
                autopct='%1.1f%%', startangle=90, colors=['lightcoral', 'lightblue'])
    axes[1].set_title('Cleaned Target Distribution')

    plt.tight_layout()
    if save_plots:
        plt.savefig('target_distribution.png', dpi=300, bbox_inches='tight')
    plt.show()

    print(f" Original: {dict(price_counts_original)}")
    print(f" Cleaned:  {dict(price_counts_clean)}")
    print(f" Class ratio: {price_counts_clean.get('expensive', 0) / price_counts_clean.get('non-expensive', 1):.2f}:1")

def plot_numerical_distributions(X_train_clean, key_features=None, save_plots=False):
    """Plot distributions of key numerical features."""
    print("\n2. NUMERICAL FEATURES DISTRIBUTION")
    if key_features is None:
        key_features = ['rating', 'RAM Size GB', 'Storage Size GB', 'battery_capacity', 'Screen_Size', 'primary_rear_camera_mp']

    numerical_cols = X_train_clean.select_dtypes(include=[np.number]).columns
    available_features = [col for col in key_features if col in X_train_clean.columns]

    if not available_features:
        print(" No key numerical features available for plotting.")
        return

    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    axes = axes.ravel()

    for i, col in enumerate(available_features):
        axes[i].hist(X_train_clean[col], bins=20, alpha=0.7, color='skyblue', edgecolor='black')
        axes[i].set_title(f'Distribution of {col}')
        axes[i].set_xlabel(col)
        axes[i].set_ylabel('Frequency')

        mean_val = X_train_clean[col].mean()
        axes[i].axvline(mean_val, color='red', linestyle='--', label=f'Mean: {mean_val:.2f}')
        axes[i].legend()

    # Remove empty subplots
    for i in range(len(available_features), len(axes)):
        fig.delaxes(axes[i])

    plt.tight_layout()
    if save_plots:
        plt.savefig('numerical_distributions.png', dpi=300, bbox_inches='tight')
    plt.show()

def plot_correlation_heatmap(X_train_clean, save_plots=False):
    """Plot correlation heatmap for numerical features."""
    print("\n3. FEATURE CORRELATION HEATMAP")
    numerical_cols = X_train_clean.select_dtypes(include=[np.number]).columns

    if len(numerical_cols) == 0:
        print(" No numerical features available for correlation heatmap.")
        return

    plt.figure(figsize=(14, 12))

    correlation_matrix = X_train_clean[numerical_cols].corr()
    mask = np.triu(np.ones_like(correlation_matrix, dtype=bool))

    sns.heatmap(correlation_matrix, mask=mask, annot=True, cmap='coolwarm', center=0,
                square=True, linewidths=0.5, fmt='.2f', cbar_kws={"shrink": .8})
    plt.title('Numerical Features Correlation Heatmap', fontsize=16)
    plt.tight_layout()
    if save_plots:
        plt.savefig('correlation_heatmap.png', dpi=300, bbox_inches='tight')
    plt.show()

def plot_feature_vs_target(X_train_clean, Y_train_clean, features_to_plot=None, save_plots=False):
    """Plot relationships between features and target variable."""
    print("\n4. FEATURE vs TARGET RELATIONSHIPS")
    if features_to_plot is None:
        features_to_plot = ['RAM Size GB', 'Storage Size GB', 'battery_capacity', 'Screen_Size']

    available_plot_features = [col for col in features_to_plot if col in X_train_clean.columns]

    if not available_plot_features:
        print(" No specified features available for target comparison.")
        return

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    axes = axes.ravel()

    for i, col in enumerate(available_plot_features):
        expensive_data = X_train_clean[Y_train_clean == 0][col]
        non_expensive_data = X_train_clean[Y_train_clean == 1][col]

        axes[i].hist(expensive_data, alpha=0.7, label='Expensive', bins=15, color='red')
        axes[i].hist(non_expensive_data, alpha=0.7, label='Non-Expensive', bins=15, color='blue')

        axes[i].set_title(f'{col} vs Price Category')
        axes[i].set_xlabel(col)
        axes[i].set_ylabel('Frequency')
        axes[i].legend()

        # Add mean lines
        if len(expensive_data) > 0:
            axes[i].axvline(expensive_data.mean(), color='darkred', linestyle='--', alpha=0.8)
        if len(non_expensive_data) > 0:
            axes[i].axvline(non_expensive_data.mean(), color='darkblue', linestyle='--', alpha=0.8)

    # Remove empty subplots
    for i in range(len(available_plot_features), len(axes)):
        fig.delaxes(axes[i])

    plt.tight_layout()
    if save_plots:
        plt.savefig('feature_vs_target.png', dpi=300, bbox_inches='tight')
    plt.show()

def print_statistical_insights(X_train_clean, Y_train_clean, features_to_plot=None):
    """Print statistical comparisons between classes."""
    print("\n5. KEY INSIGHTS - STATISTICAL COMPARISON")
    print("=" * 50)

    if features_to_plot is None:
        features_to_plot = ['RAM Size GB', 'Storage Size GB', 'battery_capacity', 'Screen_Size']

    for feature in features_to_plot:
        if feature in X_train_clean.columns:
            expensive_mean = X_train_clean[Y_train_clean == 0][feature].mean()
            non_expensive_mean = X_train_clean[Y_train_clean == 1][feature].mean()
            difference = expensive_mean - non_expensive_mean
            difference_pct = (difference / non_expensive_mean) * 100 if non_expensive_mean != 0 else 0

            print(f"\n {feature}:")
            print(f"   Expensive phones:    {expensive_mean:.2f}")
            print(f"   Non-expensive phones: {non_expensive_mean:.2f}")
            print(f"   Difference:           {difference:+.2f} ({difference_pct:+.1f}%)")

def print_data_quality_summary(X_train_clean, train_original):
    """Print summary of data quality after preprocessing."""
    print("\n6. DATA QUALITY SUMMARY")
    print("=" * 40)
    print(f"Original samples: {len(train_original)}")
    print(f"Cleaned samples:  {len(X_train_clean)}")
    print(f"Samples removed:  {len(train_original) - len(X_train_clean)}")
    print(f"Data retention:   {(len(X_train_clean) / len(train_original)) * 100:.1f}%")
    print(f"Total features:   {X_train_clean.shape[1]}")
    print(f"Missing values:   {X_train_clean.isnull().sum().sum()}")

def run_eda(save_plots=False):
    """Main function to run the full EDA pipeline."""
    # Load data
    X_train_clean, Y_train_clean, X_test, train_original = load_datasets()
    if X_train_clean is None:
        return

    # Setup plots
    setup_plot_style()

    # Run analyses
    analyze_target_distribution(Y_train_clean, train_original, save_plots)
    plot_numerical_distributions(X_train_clean, save_plots=save_plots)
    plot_correlation_heatmap(X_train_clean, save_plots)
    plot_feature_vs_target(X_train_clean, Y_train_clean, save_plots=save_plots)
    print_statistical_insights(X_train_clean, Y_train_clean)
    print_data_quality_summary(X_train_clean, train_original)

    print(f"\n EDA COMPLETED!")
    print("Key patterns and relationships identified")
    print("Ready for model training!")

if __name__ == "__main__":
    run_eda(save_plots=True)  # This runs when you do 'python eda.py'