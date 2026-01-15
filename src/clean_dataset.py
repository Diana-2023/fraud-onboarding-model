"""
Clean onboarding fraud dataset for real-world model training.

This script removes direct PII (Personally Identifiable Information) columns
and prepares the dataset with ML-ready features while preserving all fraud
signals and patterns.
"""

import pandas as pd
import numpy as np
from datetime import datetime
import os

# Configuration
INPUT_FILE = "data/raw/onboarding_synth_raw.csv"
OUTPUT_FILE = "data/processed/onboarding_synth_clean.csv"

# Email domain categorization
FREE_PROVIDERS = ['gmail.com', 'yahoo.com', 'outlook.com', 'hotmail.com', 
                  'icloud.com', 'aol.com', 'protonmail.com', 'live.com']
DISPOSABLE_DOMAINS = [
    'tempmail.com', 'guerrillamail.com', 'mailinator.com', 
    '10minutemail.com', 'throwaway.email', 'temp-mail.org',
    'fakemail.com', 'trashmail.com'
]
TOP_N_CITIES = 20


def categorize_email_domain(domain):
    """Categorize email domain into low-cardinality types."""
    if pd.isna(domain):
        return 'other'
    domain_lower = str(domain).lower()
    if domain_lower in DISPOSABLE_DOMAINS:
        return 'disposable'
    elif domain_lower in FREE_PROVIDERS:
        return 'free_provider'
    else:
        return 'custom_domain'


def extract_tld(domain):
    """Extract top-level domain from email domain."""
    if pd.isna(domain):
        return 'other'
    parts = str(domain).lower().split('.')
    if len(parts) >= 2:
        tld = parts[-1]
        if tld in ['com', 'net', 'org', 'biz', 'io', 'co', 'uk']:
            return tld
        else:
            return 'other'
    return 'other'


def main():
    """Main function to clean the dataset."""
    print("\n" + "="*80)
    print("  CLEANING ONBOARDING FRAUD DATASET")
    print("="*80)
    
    # Load data
    print(f"\nLoading dataset from: {INPUT_FILE}")
    try:
        df = pd.read_csv(INPUT_FILE)
        print(f"✓ Loaded {len(df):,} rows, {len(df.columns)} columns")
    except FileNotFoundError:
        print(f"✗ Error: File not found at {INPUT_FILE}")
        print("  Please run src/generate_synthetic_data.py first")
        return
    except Exception as e:
        print(f"✗ Error loading data: {e}")
        return
    
    original_shape = df.shape
    original_fraud_rate = df['fraud_label'].mean() * 100
    original_columns = df.columns.tolist()
    
    print(f"\nOriginal dataset shape: {original_shape}")
    print(f"Original fraud rate: {original_fraud_rate:.2f}%")
    
    # Step 1: Remove direct PII columns
    pii_columns_to_remove = [
        'application_id', 'first_name', 'last_name', 'email',
        'ip_address', 'address', 'device_id'
    ]
    
    print(f"\nStep 1: Removing PII columns...")
    for col in pii_columns_to_remove:
        if col in df.columns:
            df = df.drop(columns=[col])
            print(f"  ✓ Removed: {col}")
        else:
            print(f"  ⚠ Column not found: {col}")
    
    # Step 2: Engineer email features
    print(f"\nStep 2: Engineering email features...")
    if 'email_domain' not in df.columns:
        raise ValueError("email_domain column not found")
    
    df['email_domain_type'] = df['email_domain'].apply(categorize_email_domain)
    print(f"  ✓ Created: email_domain_type (free_provider, custom_domain, disposable)")
    
    df['email_tld'] = df['email_domain'].apply(extract_tld)
    print(f"  ✓ Created: email_tld (com, net, org, biz, other)")
    
    df = df.drop(columns=['email_domain'])
    print(f"  ✓ Removed: email_domain (replaced with low-cardinality features)")
    
    # Step 2b: Group city
    print(f"\nStep 2b: Grouping city features...")
    if 'city' in df.columns:
        city_counts = df['city'].value_counts()
        top_cities = city_counts.head(TOP_N_CITIES).index.tolist()
        df['city_grouped'] = df['city'].apply(
            lambda x: x if x in top_cities else 'other'
        )
        print(f"  ✓ Created: city_grouped (top {TOP_N_CITIES} cities + 'other')")
        print(f"    Top cities: {', '.join(top_cities[:5])}...")
        df = df.drop(columns=['city'])
        print(f"  ✓ Removed: city (replaced with city_grouped)")
    else:
        df['city_grouped'] = 'other'
        print(f"  ⚠ City column not found, created dummy city_grouped")
    
    # Step 3: Process event_time
    print(f"\nStep 3: Processing event_time...")
    if 'event_time' not in df.columns:
        raise ValueError("event_time column not found")
    
    df['event_time'] = pd.to_datetime(df['event_time'])
    df = df.sort_values('event_time').reset_index(drop=True)
    
    # Add event_index for time-based splitting
    df['event_index'] = range(len(df))
    
    # Derive temporal features
    df['hour_of_day'] = df['event_time'].dt.hour
    df['day_of_week'] = df['event_time'].dt.dayofweek
    df['is_night_time'] = ((df['hour_of_day'] >= 0) & (df['hour_of_day'] < 6)).astype(int)
    
    print(f"  ✓ Derived: event_index (monotonic for time-based splitting)")
    print(f"  ✓ Derived: hour_of_day (0-23)")
    print(f"  ✓ Derived: day_of_week (0=Monday, 6=Sunday)")
    print(f"  ✓ Derived: is_night_time (1 if 00:00-05:59, else 0)")
    
    df = df.drop(columns=['event_time'])
    print(f"  ✓ Removed: event_time (original timestamp)")
    
    # Step 4: Final validation
    print(f"\nStep 4: Final validation...")
    remaining_pii = [col for col in pii_columns_to_remove if col in df.columns]
    if remaining_pii:
        raise ValueError(f"PII columns still present: {remaining_pii}")
    print(f"  ✓ No PII columns remain")
    
    if df.shape[0] != original_shape[0]:
        raise ValueError(f"Row count changed: {original_shape[0]} -> {df.shape[0]}")
    print(f"  ✓ Row count preserved: {df.shape[0]:,}")
    
    new_fraud_rate = df['fraud_label'].mean() * 100
    if abs(new_fraud_rate - original_fraud_rate) > 0.01:
        raise ValueError(f"Fraud rate changed: {original_fraud_rate:.2f}% -> {new_fraud_rate:.2f}%")
    print(f"  ✓ Fraud rate preserved: {new_fraud_rate:.2f}%")
    
    # Step 5: Save cleaned dataset
    os.makedirs(os.path.dirname(OUTPUT_FILE), exist_ok=True)
    df.to_csv(OUTPUT_FILE, index=False)
    
    # Step 6: Confirmation output
    print(f"\n{'='*80}")
    print("CLEANING COMPLETE - CONFIRMATION")
    print(f"{'='*80}")
    
    print(f"\nFinal column list ({len(df.columns)} columns):")
    for i, col in enumerate(df.columns, 1):
        dtype = df[col].dtype
        print(f"  {i:2d}. {col:35s} ({dtype})")
    
    print(f"\nDataset shape: {df.shape[0]:,} rows × {df.shape[1]} columns")
    print(f"Fraud rate: {new_fraud_rate:.2f}%")
    print(f"Fraud cases: {df['fraud_label'].sum():,}")
    print(f"Legitimate cases: {(df['fraud_label'] == 0).sum():,}")
    
    print(f"\nSummary of changes:")
    print(f"  • Removed {len(pii_columns_to_remove)} PII columns")
    print(f"  • Added event_index for time-based splitting")
    print(f"  • Added 3 temporal features (hour_of_day, day_of_week, is_night_time)")
    print(f"  • Removed 1 timestamp column (event_time)")
    print(f"  • Net change: {len(df.columns) - len(original_columns)} columns")
    
    print(f"\n{'='*80}")
    print("Dataset is now ready for fraud model training!")
    print(f"{'='*80}\n")
    
    print(f"Output saved to: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
