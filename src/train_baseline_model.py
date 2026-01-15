"""
Baseline onboarding fraud model training script.

Trains a Logistic Regression model for fraud detection with:
- Time-based data splitting
- Feature engineering (email domain type, city grouping)
- Hyperparameter tuning (elasticnet regularization)
- Probability calibration
- Threshold tuning for APPROVE/REVIEW/DECLINE decisions
"""

import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.isotonic import IsotonicRegression
from sklearn.model_selection import ParameterGrid
from sklearn.metrics import (
    roc_auc_score, average_precision_score, precision_score, recall_score,
    confusion_matrix
)
import joblib
import os
import warnings
warnings.filterwarnings('ignore')

# Configuration
DATA_PATH = "data/processed/onboarding_synth_clean.csv"
ARTIFACTS_DIR = "artifacts"
RANDOM_STATE = 42
TEST_SIZE = 0.15
VAL_SIZE = 0.15 / (1 - 0.15)  # 15% of total, after test split

# Feature lists (after cleaning/engineering)
CATEGORICAL_FEATURES = [
    'email_domain_type', 'email_tld', 'country', 
    'city_grouped', 'device_type', 'browser'
]

NUMERIC_FEATURES = [
    'is_disposable_email', 'asn', 'is_vpn',
    'applications_per_device_24h', 'applications_per_ip_24h',
    'distance_km_ip_vs_address', 'hour_of_day', 'day_of_week', 
    'is_night_time'
]


class CalibratedModelWrapper:
    """Wrapper that applies calibration to an already-fitted model."""
    def __init__(self, base_model, X_cal, y_cal, method='sigmoid'):
        self.base_model = base_model
        self.method = method
        y_pred = base_model.predict_proba(X_cal)[:, 1]
        if method == 'sigmoid':
            self.calibrator = LogisticRegression()
            self.calibrator.fit(y_pred.reshape(-1, 1), y_cal)
        else:  # isotonic
            self.calibrator = IsotonicRegression(out_of_bounds='clip')
            self.calibrator.fit(y_pred, y_cal)
    
    def predict_proba(self, X):
        base_proba = self.base_model.predict_proba(X)[:, 1]
        if self.method == 'sigmoid':
            calibrated = self.calibrator.predict_proba(base_proba.reshape(-1, 1))[:, 1]
        else:
            calibrated = self.calibrator.predict(base_proba)
        calibrated = np.clip(calibrated, 0, 1)
        return np.column_stack([1 - calibrated, calibrated])


def time_based_split(df, test_size=0.15, val_size=0.15, random_state=42):
    """Perform time-based data split to prevent data leakage."""
    print("\n" + "="*80)
    print("TIME-BASED DATA SPLITTING")
    print("="*80)
    
    if 'event_index' in df.columns:
        df = df.sort_values('event_index').reset_index(drop=True)
        print("  Using event_index for chronological ordering")
    else:
        print("  Using row order (event_index not found)")
    
    n_total = len(df)
    split_idx = int(n_total * (1 - test_size))
    df_train_val = df.iloc[:split_idx].copy()
    df_test = df.iloc[split_idx:].copy()
    
    val_size_adjusted = val_size / (1 - test_size)
    val_split_idx = int(len(df_train_val) * (1 - val_size_adjusted))
    df_train = df_train_val.iloc[:val_split_idx].copy()
    df_val = df_train_val.iloc[val_split_idx:].copy()
    
    print(f"\nSplit sizes:")
    print(f"  Training set:   {len(df_train):,} rows ({len(df_train)/n_total*100:.1f}%)")
    print(f"  Validation set: {len(df_val):,} rows ({len(df_val)/n_total*100:.1f}%)")
    print(f"  Test set:       {len(df_test):,} rows ({len(df_test)/n_total*100:.1f}%)")
    
    train_fraud_rate = df_train['fraud_label'].mean() * 100
    val_fraud_rate = df_val['fraud_label'].mean() * 100
    test_fraud_rate = df_test['fraud_label'].mean() * 100
    print(f"\nFraud rates:")
    print(f"  Training:   {train_fraud_rate:.2f}% ({df_train['fraud_label'].sum()} fraud cases)")
    print(f"  Validation: {val_fraud_rate:.2f}% ({df_val['fraud_label'].sum()} fraud cases)")
    print(f"  Test:       {test_fraud_rate:.2f}% ({df_test['fraud_label'].sum()} fraud cases)")
    
    return df_train, df_val, df_test


def prepare_features(df_train, df_val, df_test, categorical_features, numeric_features):
    """Prepare features using sklearn Pipeline with preprocessing."""
    print("\n" + "="*80)
    print("FEATURE PREPARATION")
    print("="*80)
    
    print(f"\nNumeric features ({len(numeric_features)}): {numeric_features}")
    print(f"Categorical features ({len(categorical_features)}): {categorical_features}")
    print("\nNote: Using min_frequency=20 in OneHotEncoder to bucket rare categories")
    
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', StandardScaler(), numeric_features),
            ('cat', OneHotEncoder(
                drop='first', 
                sparse_output=False, 
                handle_unknown='ignore',
                min_frequency=20
            ), categorical_features)
        ],
        remainder='drop'
    )
    
    X_train = preprocessor.fit_transform(df_train[numeric_features + categorical_features])
    X_val = preprocessor.transform(df_val[numeric_features + categorical_features])
    X_test = preprocessor.transform(df_test[numeric_features + categorical_features])
    
    num_feature_names = numeric_features
    cat_encoder = preprocessor.named_transformers_['cat']
    cat_feature_names = cat_encoder.get_feature_names_out(categorical_features)
    all_feature_names = list(num_feature_names) + list(cat_feature_names)
    
    print(f"\n  Numeric features (scaled): {len(numeric_features)}")
    print(f"  Categorical features (one-hot encoded): {len(cat_feature_names)}")
    print(f"  Total features after encoding: {len(all_feature_names)}")
    
    return X_train, X_val, X_test, preprocessor, all_feature_names


def tune_hyperparameters(X_train, y_train, X_val, y_val, random_state=42):
    """Tune hyperparameters for Logistic Regression with elasticnet regularization."""
    print("\n" + "="*80)
    print("HYPERPARAMETER TUNING")
    print("="*80)
    
    param_grid = {
        'C': [0.01, 0.1, 1.0, 10.0],
        'l1_ratio': [0.3, 0.5, 0.7]
    }
    
    print("\nSearching hyperparameters...")
    print(f"  C values: {param_grid['C']}")
    print(f"  l1_ratio values: {param_grid['l1_ratio']}")
    print("  Scoring metric: PR-AUC (average_precision)")
    
    best_score = -1
    best_params = None
    best_model = None
    
    for params in ParameterGrid(param_grid):
        model = LogisticRegression(
            penalty='elasticnet',
            solver='saga',
            C=params['C'],
            l1_ratio=params['l1_ratio'],
            class_weight='balanced',
            random_state=random_state,
            max_iter=1000,
            n_jobs=-1
        )
        model.fit(X_train, y_train)
        y_val_proba = model.predict_proba(X_val)[:, 1]
        score = average_precision_score(y_val, y_val_proba)
        
        if score > best_score:
            best_score = score
            best_params = params
            best_model = model
    
    print(f"\n✓ Best hyperparameters found:")
    print(f"  C: {best_params['C']}")
    print(f"  l1_ratio: {best_params['l1_ratio']}")
    print(f"  Validation PR-AUC: {best_score:.4f}")
    
    return best_model


def compare_calibration_methods(model, X_val, y_val):
    """Compare sigmoid vs isotonic calibration methods."""
    print("\n" + "="*80)
    print("COMPARING CALIBRATION METHODS")
    print("="*80)
    
    methods = ['sigmoid', 'isotonic']
    best_method = None
    best_model = None
    best_score = -1
    
    for method in methods:
        print(f"\n--- Testing {method} calibration ---")
        y_uncalibrated = model.predict_proba(X_val)[:, 1]
        pr_auc_uncal = average_precision_score(y_val, y_uncalibrated)
        
        calibrated_model = CalibratedModelWrapper(model, X_val, y_val, method=method)
        y_calibrated = calibrated_model.predict_proba(X_val)[:, 1]
        pr_auc_cal = average_precision_score(y_val, y_calibrated)
        
        print(f"  Uncalibrated PR-AUC: {pr_auc_uncal:.4f}")
        print(f"  Calibrated PR-AUC:   {pr_auc_cal:.4f}")
        print(f"  Improvement: {pr_auc_cal - pr_auc_uncal:+.4f}")
        
        if pr_auc_cal > best_score:
            best_score = pr_auc_cal
            best_method = method
            best_model = calibrated_model
    
    print(f"\n{'='*80}")
    print(f"✓ Best calibration method: {best_method} (PR-AUC: {best_score:.4f})")
    print(f"{'='*80}")
    
    return best_model


def evaluate_model(model, X, y, dataset_name="Dataset", threshold=0.5):
    """Evaluate model performance with multiple metrics."""
    y_pred_proba = model.predict_proba(X)[:, 1]
    y_pred = (y_pred_proba >= threshold).astype(int)
    
    roc_auc = roc_auc_score(y, y_pred_proba)
    pr_auc = average_precision_score(y, y_pred_proba)
    precision = precision_score(y, y_pred, zero_division=0)
    recall = recall_score(y, y_pred, zero_division=0)
    cm = confusion_matrix(y, y_pred)
    
    print(f"\n{dataset_name} Set Metrics (threshold = {threshold}):")
    print("-" * 60)
    print(f"  ROC-AUC:   {roc_auc:.4f}")
    print(f"  PR-AUC:    {pr_auc:.4f}")
    print(f"  Precision: {precision:.4f}")
    print(f"  Recall:    {recall:.4f}")
    
    tn, fp, fn, tp = cm.ravel()
    print(f"\n  Confusion Matrix:")
    print(f"                  Predicted")
    print(f"                 Legit  Fraud")
    print(f"  Actual Legit   {tn:5d}  {fp:5d}")
    print(f"         Fraud   {fn:5d}  {tp:5d}")
    
    return {
        'roc_auc': roc_auc,
        'pr_auc': pr_auc,
        'precision': precision,
        'recall': recall,
        'confusion_matrix': cm,
        'y_pred_proba': y_pred_proba,
        'y_pred': y_pred
    }


def tune_thresholds(y_true, y_pred_proba, target_review_rate_range=(0.05, 0.15), baseline_fraud_rate=None):
    """Tune thresholds to achieve realistic operational decision buckets."""
    print("\n" + "="*80)
    print("THRESHOLD TUNING")
    print("="*80)
    
    if baseline_fraud_rate is None:
        baseline_fraud_rate = y_true.mean()
    
    low_thresholds = np.arange(0.10, 0.35, 0.05)
    high_thresholds = np.arange(0.55, 0.85, 0.05)
    
    results = []
    total_fraud = y_true.sum()
    
    print(f"\nBaseline fraud rate: {baseline_fraud_rate*100:.2f}%")
    print(f"Target review rate: {target_review_rate_range[0]*100:.1f}% - {target_review_rate_range[1]*100:.1f}%")
    
    for t_low in low_thresholds:
        for t_high in high_thresholds:
            if t_low >= t_high:
                continue
            
            approve_mask = y_pred_proba < t_low
            review_mask = (y_pred_proba >= t_low) & (y_pred_proba < t_high)
            decline_mask = y_pred_proba >= t_high
            
            review_rate = review_mask.sum() / len(y_true)
            approve_fraud = y_true[approve_mask].sum()
            review_fraud = y_true[review_mask].sum()
            decline_fraud = y_true[decline_mask].sum()
            
            approve_fraud_rate = approve_fraud / approve_mask.sum() if approve_mask.sum() > 0 else 0
            combined_fraud_capture = (review_fraud + decline_fraud) / total_fraud if total_fraud > 0 else 0
            approve_constraint_met = approve_fraud_rate <= (2 * baseline_fraud_rate)
            
            results.append({
                't_low': t_low,
                't_high': t_high,
                'review_rate': review_rate,
                'approve_fraud_rate': approve_fraud_rate,
                'combined_fraud_capture': combined_fraud_capture,
                'approve_constraint_met': approve_constraint_met
            })
    
    valid_results = [
        r for r in results 
        if (target_review_rate_range[0] <= r['review_rate'] <= target_review_rate_range[1] 
            and r['approve_constraint_met'])
    ]
    
    if valid_results:
        valid_results.sort(
            key=lambda x: (-x['combined_fraud_capture'], abs(x['review_rate'] - 0.10))
        )
        best = valid_results[0]
    else:
        results.sort(
            key=lambda x: (-x['combined_fraud_capture'], abs(x['review_rate'] - 0.10))
        )
        best = results[0]
    
    print(f"\n✓ Best thresholds found:")
    print(f"  THRESHOLD_LOW:  {best['t_low']:.2f}")
    print(f"  THRESHOLD_HIGH: {best['t_high']:.2f}")
    print(f"  Review rate: {best['review_rate']*100:.1f}%")
    print(f"  Combined fraud capture: {best['combined_fraud_capture']*100:.1f}%")
    
    return best['t_low'], best['t_high']


def analyze_decision_thresholds(y_true, y_pred_proba, threshold_low=0.2, threshold_high=0.7):
    """Analyze fraud decision thresholds for APPROVE/REVIEW/DECLINE logic."""
    print("\n" + "="*80)
    print("DECISION THRESHOLD ANALYSIS")
    print("="*80)
    
    decisions = []
    for score in y_pred_proba:
        if score < threshold_low:
            decisions.append('APPROVE')
        elif score < threshold_high:
            decisions.append('REVIEW')
        else:
            decisions.append('DECLINE')
    
    decisions = np.array(decisions)
    
    print(f"\nDecision Thresholds:")
    print(f"  APPROVE: score < {threshold_low}")
    print(f"  REVIEW:  {threshold_low} ≤ score < {threshold_high}")
    print(f"  DECLINE: score ≥ {threshold_high}")
    
    print(f"\n{'Decision':<10s} | {'Count':>8s} | {'Fraud':>8s} | {'Legit':>8s} | {'Fraud %':>10s} | {'Rate %':>10s}")
    print("-" * 70)
    
    for decision in ['APPROVE', 'REVIEW', 'DECLINE']:
        mask = decisions == decision
        n_total = mask.sum()
        n_fraud = y_true[mask].sum()
        n_legit = n_total - n_fraud
        fraud_rate = (n_fraud / n_total) * 100 if n_total > 0 else 0
        approval_rate = (n_total / len(y_true)) * 100
        print(f"{decision:<10s} | {n_total:>8,} | {n_fraud:>8,} | {n_legit:>8,} | {fraud_rate:>9.2f}% | {approval_rate:>9.2f}%")


def main():
    """Main function to run the entire training pipeline."""
    print("\n" + "="*80)
    print("  BASELINE FRAUD MODEL TRAINING")
    print("="*80)
    
    # Load data
    print(f"\nLoading data from: {DATA_PATH}")
    try:
        df = pd.read_csv(DATA_PATH)
        print(f"✓ Loaded {len(df):,} rows, {len(df.columns)} columns")
    except FileNotFoundError:
        print(f"✗ Error: File not found at {DATA_PATH}")
        print("  Please run src/clean_dataset.py first")
        return
    except Exception as e:
        print(f"✗ Error loading data: {e}")
        return
    
    # Remove metadata columns
    metadata_cols = ['fraud_archetype', 'label_confidence']
    for col in metadata_cols:
        if col in df.columns:
            df = df.drop(columns=[col])
    
    # Time-based split
    df_train, df_val, df_test = time_based_split(df, TEST_SIZE, VAL_SIZE, RANDOM_STATE)
    
    # Remove event_index from features
    if 'event_index' in df_train.columns:
        df_train = df_train.drop(columns=['event_index'])
        df_val = df_val.drop(columns=['event_index'])
        df_test = df_test.drop(columns=['event_index'])
    
    # Extract target
    y_train = df_train['fraud_label'].values
    y_val = df_val['fraud_label'].values
    y_test = df_test['fraud_label'].values
    
    # Prepare features
    X_train, X_val, X_test, preprocessor, feature_names = prepare_features(
        df_train, df_val, df_test, CATEGORICAL_FEATURES, NUMERIC_FEATURES
    )
    
    # Tune hyperparameters
    base_model = tune_hyperparameters(X_train, y_train, X_val, y_val, RANDOM_STATE)
    
    # Compare calibration methods
    calibrated_model = compare_calibration_methods(base_model, X_val, y_val)
    
    # Evaluate on validation set
    print("\n" + "="*80)
    print("VALIDATION SET EVALUATION (After Calibration)")
    print("="*80)
    val_metrics = evaluate_model(calibrated_model, X_val, y_val, "Validation", threshold=0.5)
    
    # Tune thresholds
    baseline_fraud_rate = y_train.mean()
    threshold_low, threshold_high = tune_thresholds(
        y_val, val_metrics['y_pred_proba'],
        target_review_rate_range=(0.05, 0.15),
        baseline_fraud_rate=baseline_fraud_rate
    )
    
    # Evaluate on test set
    print("\n" + "="*80)
    print("TEST SET EVALUATION")
    print("="*80)
    test_metrics = evaluate_model(calibrated_model, X_test, y_test, "Test", threshold=0.5)
    
    # Decision threshold analysis on test set
    analyze_decision_thresholds(
        y_test, test_metrics['y_pred_proba'],
        threshold_low, threshold_high
    )
    
    # Summary
    print("\n" + "="*80)
    print("TRAINING COMPLETE - SUMMARY")
    print("="*80)
    print(f"\nFinal model performance (Test Set):")
    print(f"  ROC-AUC:   {test_metrics['roc_auc']:.4f}")
    print(f"  PR-AUC:    {test_metrics['pr_auc']:.4f}")
    print(f"  Precision: {test_metrics['precision']:.4f}")
    print(f"  Recall:    {test_metrics['recall']:.4f}")
    
    # Save artifacts
    print("\n" + "="*80)
    print("SAVING ARTIFACTS")
    print("="*80)
    
    os.makedirs(ARTIFACTS_DIR, exist_ok=True)
    
    # Create full pipeline
    full_pipeline = Pipeline([
        ('preprocessor', preprocessor),
        ('model', calibrated_model)
    ])
    
    # Save model pipeline
    model_path = os.path.join(ARTIFACTS_DIR, 'model.joblib')
    joblib.dump(full_pipeline, model_path)
    print(f"✓ Saved model pipeline to: {model_path}")
    
    # Save feature importance
    if hasattr(calibrated_model, 'base_model'):
        base_estimator = calibrated_model.base_model
    else:
        base_estimator = calibrated_model
    
    coefficients = base_estimator.coef_[0]
    feature_importance_df = pd.DataFrame({
        'feature': feature_names,
        'coefficient': coefficients,
        'abs_coefficient': np.abs(coefficients)
    }).sort_values('abs_coefficient', ascending=False)
    
    top_features_path = os.path.join(ARTIFACTS_DIR, 'top_features.csv')
    feature_importance_df.to_csv(top_features_path, index=False)
    print(f"✓ Saved feature importance to: {top_features_path}")
    
    print(f"\nTop 10 features by |coefficient|:")
    for i, row in feature_importance_df.head(10).iterrows():
        print(f"  {row['feature']:<50} {row['coefficient']:>10.4f}")
    
    print("\n" + "="*80)
    print("TRAINING COMPLETE")
    print("="*80 + "\n")


if __name__ == "__main__":
    main()
