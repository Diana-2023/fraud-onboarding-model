"""
Data sanity check and exploratory analysis for fraud modeling dataset.
"""

import pandas as pd
import numpy as np

# Configuration
DATA_PATH = "data/processed/onboarding_synth_clean.csv"


def print_section(title):
    """Print a formatted section header."""
    print("\n" + "=" * 80)
    print(f"  {title}")
    print("=" * 80)


def load_and_basic_info(df):
    """Print basic dataset information."""
    print_section("BASIC DATASET INFORMATION")
    
    print(f"\nDataset Shape: {df.shape[0]:,} rows × {df.shape[1]} columns")
    print(f"\nColumn Names ({len(df.columns)} total):")
    for i, col in enumerate(df.columns, 1):
        print(f"  {i:2d}. {col}")
    
    print(f"\nData Types:")
    dtype_counts = df.dtypes.value_counts()
    for dtype, count in dtype_counts.items():
        print(f"  {dtype}: {count} columns")
    
    print(f"\nDetailed Column Types:")
    for col in df.columns:
        dtype = df[col].dtype
        null_count = df[col].isna().sum()
        null_pct = (null_count / len(df)) * 100
        print(f"  {col:35s} | {str(dtype):15s} | Missing: {null_count:5d} ({null_pct:5.2f}%)")


def fraud_rate_overview(df):
    """Calculate and display overall fraud rate."""
    print_section("FRAUD RATE OVERVIEW")
    
    total = len(df)
    fraud_count = df['fraud_label'].sum()
    legitimate_count = total - fraud_count
    fraud_rate = (fraud_count / total) * 100
    
    print(f"\nTotal Applications: {total:,}")
    print(f"Fraud Cases:        {fraud_count:,} ({fraud_rate:.2f}%)")
    print(f"Legitimate Cases:   {legitimate_count:,} ({100 - fraud_rate:.2f}%)")


def fraud_rate_by_feature(df, feature, feature_name=None):
    """Calculate fraud rate by a categorical feature."""
    if feature_name is None:
        feature_name = feature
    
    print(f"\n{feature_name}:")
    print("-" * 60)
    
    grouped = df.groupby(feature, observed=False).agg({
        'fraud_label': ['count', 'sum', 'mean']
    }).round(4)
    
    grouped.columns = ['total', 'fraud_count', 'fraud_rate']
    grouped['fraud_rate_pct'] = (grouped['fraud_rate'] * 100).round(2)
    grouped['legitimate_count'] = grouped['total'] - grouped['fraud_count']
    grouped = grouped.sort_values('fraud_rate', ascending=False)
    
    print(f"{'Value':<30s} | {'Total':>8s} | {'Fraud':>8s} | {'Legit':>8s} | {'Fraud %':>10s}")
    print("-" * 60)
    
    for idx, row in grouped.iterrows():
        print(f"{str(idx):<30s} | {int(row['total']):>8,} | {int(row['fraud_count']):>8,} | "
              f"{int(row['legitimate_count']):>8,} | {row['fraud_rate_pct']:>9.2f}%")


def fraud_rate_by_risk_features(df):
    """Analyze fraud rates by key risk features."""
    print_section("FRAUD RATE BY KEY RISK FEATURES")
    
    if 'is_disposable_email' in df.columns:
        fraud_rate_by_feature(df, 'is_disposable_email', 'Disposable Email')
    
    if 'is_vpn' in df.columns:
        fraud_rate_by_feature(df, 'is_vpn', 'VPN/Proxy Usage')
    
    if 'device_type' in df.columns:
        fraud_rate_by_feature(df, 'device_type', 'Device Type')
    
    if 'country' in df.columns:
        fraud_rate_by_feature(df, 'country', 'Country')
    
    print("\n\nHigh Velocity Features:")
    print("-" * 60)
    
    if 'applications_per_device_24h' in df.columns:
        print("\nApplications per Device (24h):")
        df['device_velocity_bin'] = pd.cut(
            df['applications_per_device_24h'],
            bins=[-1, 0, 1, 2, 5, 10, float('inf')],
            labels=['0', '1', '2', '3-5', '6-10', '10+']
        )
        fraud_rate_by_feature(df, 'device_velocity_bin', '  Device Velocity')
        df = df.drop('device_velocity_bin', axis=1)
    
    if 'applications_per_ip_24h' in df.columns:
        print("\nApplications per IP (24h):")
        df['ip_velocity_bin'] = pd.cut(
            df['applications_per_ip_24h'],
            bins=[-1, 0, 1, 2, 5, 10, float('inf')],
            labels=['0', '1', '2', '3-5', '6-10', '10+']
        )
        fraud_rate_by_feature(df, 'ip_velocity_bin', '  IP Velocity')
        df = df.drop('ip_velocity_bin', axis=1)
    
    return df


def compare_numeric_distributions(df):
    """Compare distributions of key numeric features for fraud vs non-fraud."""
    print_section("NUMERIC FEATURE DISTRIBUTIONS: FRAUD vs NON-FRAUD")
    
    numeric_features = df.select_dtypes(include=[np.number]).columns.tolist()
    exclude_cols = ['fraud_label', 'event_index']
    numeric_features = [col for col in numeric_features if col not in exclude_cols]
    
    print(f"\nAnalyzing {len(numeric_features)} numeric features...")
    
    for feature in numeric_features:
        print(f"\n{feature}:")
        print("-" * 60)
        
        fraud_stats = df[df['fraud_label'] == 1][feature].describe()
        legit_stats = df[df['fraud_label'] == 0][feature].describe()
        
        print(f"{'Statistic':<15s} | {'Fraud':>15s} | {'Legitimate':>15s} | {'Difference':>15s}")
        print("-" * 60)
        
        for stat in ['count', 'mean', 'std', 'min', '25%', '50%', '75%', 'max']:
            fraud_val = fraud_stats[stat]
            legit_val = legit_stats[stat]
            
            if stat == 'count':
                diff = fraud_val - legit_val
                print(f"{stat:<15s} | {fraud_val:>15,.0f} | {legit_val:>15,.0f} | {diff:>15,.0f}")
            else:
                diff = fraud_val - legit_val
                diff_pct = (diff / legit_val * 100) if legit_val != 0 else 0
                print(f"{stat:<15s} | {fraud_val:>15.2f} | {legit_val:>15.2f} | {diff:>15.2f} ({diff_pct:+.1f}%)")


def check_data_quality(df):
    """Check for missing values and data quality issues."""
    print_section("DATA QUALITY CHECKS")
    
    print("\nMissing Values:")
    print("-" * 60)
    missing = df.isnull().sum()
    missing_pct = (missing / len(df)) * 100
    
    if missing.sum() == 0:
        print("  ✓ No missing values found")
    else:
        print(f"{'Column':<35s} | {'Missing Count':>15s} | {'Missing %':>12s}")
        print("-" * 60)
        for col in df.columns:
            if missing[col] > 0:
                print(f"{col:<35s} | {missing[col]:>15,} | {missing_pct[col]:>11.2f}%")
    
    print("\n\nDuplicate Checks:")
    print("-" * 60)
    duplicate_rows = df.duplicated().sum()
    if duplicate_rows == 0:
        print("  ✓ No duplicate rows found")
    else:
        print(f"  ⚠ Found {duplicate_rows} duplicate rows")
    
    print("\n\nFraud Label Validation:")
    print("-" * 60)
    invalid_labels = df[~df['fraud_label'].isin([0, 1])]
    if len(invalid_labels) == 0:
        print("  ✓ All fraud labels are valid (0 or 1)")
    else:
        print(f"  ⚠ Found {len(invalid_labels)} invalid fraud labels")
    
    print("\n\nRealism Checks:")
    print("-" * 60)
    
    fraud_df = df[df['fraud_label'] == 1]
    legit_df = df[df['fraud_label'] == 0]
    
    if 'applications_per_device_24h' in df.columns:
        high_vel = df['applications_per_device_24h'] >= 3
        fraud_high_vel_rate = (fraud_df['applications_per_device_24h'] >= 3).mean() * 100
        legit_high_vel_rate = (legit_df['applications_per_device_24h'] >= 3).mean() * 100
        overall_high_vel_fraud_rate = df[high_vel]['fraud_label'].mean() * 100
        
        print(f"\nVelocity Realism (device_24h >= 3):")
        print(f"  Fraud with high velocity: {fraud_high_vel_rate:.1f}%")
        print(f"  Legit with high velocity: {legit_high_vel_rate:.1f}%")
        print(f"  High velocity fraud rate: {overall_high_vel_fraud_rate:.1f}% (should be <80% for realism)")
    
    # Stealth fraud (fraud with no major red flags)
    fraud_no_red_flags = fraud_df[
        (fraud_df['is_vpn'] == 0) &
        (fraud_df['is_disposable_email'] == 0) &
        (fraud_df['applications_per_device_24h'] == 0) &
        (fraud_df['applications_per_ip_24h'] <= 1) &
        (fraud_df['distance_km_ip_vs_address'] < 200)
    ]
    stealth_fraud_pct = (len(fraud_no_red_flags) / len(fraud_df)) * 100 if len(fraud_df) > 0 else 0
    print(f"\nStealth Fraud (no major red flags):")
    print(f"  Fraud cases with no red flags: {len(fraud_no_red_flags)} ({stealth_fraud_pct:.1f}%)")
    print(f"  (No VPN, no disposable, velocity=0, distance<200km)")
    
    # Legit with red flags
    legit_red_flags = legit_df[
        (legit_df['is_vpn'] == 1) |
        (legit_df['is_disposable_email'] == 1) |
        (legit_df['distance_km_ip_vs_address'] > 500) |
        (legit_df['applications_per_device_24h'] >= 2) |
        (legit_df['applications_per_ip_24h'] >= 2)
    ]
    legit_red_flags_pct = (len(legit_red_flags) / len(legit_df)) * 100 if len(legit_df) > 0 else 0
    print(f"\nLegitimate with Red Flags (potential false positives):")
    print(f"  Legit cases with ≥1 red flag: {len(legit_red_flags)} ({legit_red_flags_pct:.1f}%)")
    print(f"  (VPN OR disposable OR distance>500km OR velocity>=2)")


def main():
    """Main function to run all analyses."""
    print("\n" + "=" * 80)
    print("  FRAUD MODELING DATASET - EXPLORATORY DATA ANALYSIS")
    print("=" * 80)
    
    print(f"\nLoading data from: {DATA_PATH}")
    try:
        df = pd.read_csv(DATA_PATH)
        print(f"✓ Successfully loaded {len(df):,} rows")
    except FileNotFoundError:
        print(f"✗ Error: File not found at {DATA_PATH}")
        print("  Please run src/clean_dataset.py first")
        return
    except Exception as e:
        print(f"✗ Error loading data: {e}")
        return
    
    # Run analyses
    load_and_basic_info(df)
    fraud_rate_overview(df)
    df = fraud_rate_by_risk_features(df)
    compare_numeric_distributions(df)
    check_data_quality(df)
    
    print("\n" + "=" * 80)
    print("  ANALYSIS COMPLETE")
    print("=" * 80 + "\n")


if __name__ == "__main__":
    main()
