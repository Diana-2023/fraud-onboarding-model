# Fraud Onboarding Model

A synthetic fraud detection model for onboarding applications. This project generates realistic synthetic data, cleans it for privacy compliance, and trains a Logistic Regression model to score fraud risk.

## Quick Start

1. **Set up environment:**
   ```bash
   python -m venv .venv
   source .venv/bin/activate  # On Windows: .venv\Scripts\activate
   pip install -r requirements.txt
   ```

2. **Generate synthetic data:**
   ```bash
   python src/generate_synthetic_data.py
   ```
   Output: `data/raw/onboarding_synth_raw.csv`

3. **Clean and engineer features:**
   ```bash
   python src/clean_dataset.py
   ```
   Output: `data/processed/onboarding_synth_clean.csv`

4. **Explore the data (optional):**
   ```bash
   python src/explore_data.py
   ```

5. **Train the model:**
   ```bash
   python src/train_baseline_model.py
   ```
   Output: `artifacts/model.joblib` and `artifacts/top_features.csv`

## Decision Buckets

The model outputs risk scores (0-1) that are mapped to three decision buckets:

- **APPROVE** (score < threshold_low): Low risk, auto-approved
- **REVIEW** (threshold_low ≤ score < threshold_high): Medium risk, manual review
- **DECLINE** (score ≥ threshold_high): High risk, auto-declined

Thresholds are tuned during training to achieve:
- Review rate: 5-15% (realistic manual review band)
- Maximize fraud capture in REVIEW+DECLINE combined
- Approve bucket fraud rate ≤ 2x baseline fraud rate

## Feature Importance

The model uses engineered features to avoid overfitting:
- **Email features**: `email_domain_type` (free_provider/custom_domain/disposable), `email_tld`
- **City grouping**: Top 20 cities + "other" (reduces high-cardinality)
- **Velocity signals**: Applications per device/IP in 24h
- **Geo signals**: Distance between IP and address location
- **Temporal features**: Hour of day, day of week, night time indicator
- **Technical signals**: VPN usage, ASN, device type, browser

Top features are saved to `artifacts/top_features.csv` after training.

## Data & Artifacts

- `data/raw/` and `data/processed/` are ignored (generated locally)
- `artifacts/` is ignored (generated locally)
- All scripts generate data/artifacts when run

## Project Structure

```
.
├── src/
│   ├── generate_synthetic_data.py  # Generate raw dataset
│   ├── clean_dataset.py            # Remove PII, engineer features
│   ├── explore_data.py             # Exploratory data analysis
│   └── train_baseline_model.py    # Train fraud detection model
├── data/
│   ├── raw/          # Raw synthetic data (ignored)
│   └── processed/    # Cleaned data (ignored)
├── artifacts/         # Trained models (ignored)
├── requirements.txt
├── .gitignore
└── README.md
```
