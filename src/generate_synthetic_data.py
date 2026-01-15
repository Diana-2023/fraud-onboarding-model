"""
Generate realistic synthetic onboarding dataset for fraud modeling.
Improved version with realistic fraud patterns and multi-signal risk.
"""

import pandas as pd
import numpy as np
from faker import Faker
import random
from datetime import datetime, timedelta
import os
from math import radians, sin, cos, sqrt, atan2

# Configuration
RANDOM_SEED = 42
N_APPLICATIONS = 10000
FRAUD_RATE_TARGET = 0.05  # 5% fraud rate
LABEL_NOISE_RATE = 0.02  # 2% of labels flipped for noise
OUTPUT_FILE = "data/raw/onboarding_synth_raw.csv"

# Set random seeds for reproducibility
np.random.seed(RANDOM_SEED)
random.seed(RANDOM_SEED)
Faker.seed(RANDOM_SEED)

# Initialize Faker
fake = Faker()

# Disposable email domains
DISPOSABLE_EMAIL_DOMAINS = [
    "tempmail.com", "guerrillamail.com", "mailinator.com",
    "10minutemail.com", "throwaway.email", "temp-mail.org",
    "fakemail.com", "trashmail.com"
]

# Common legitimate email domains
LEGITIMATE_EMAIL_DOMAINS = [
    "gmail.com", "yahoo.com", "outlook.com", "hotmail.com",
    "icloud.com", "aol.com", "protonmail.com"
]

# Device types
DEVICE_TYPES = ["desktop", "mobile", "tablet"]
BROWSERS = ["Chrome", "Firefox", "Safari", "Edge", "Opera"]

# Countries and cities
COUNTRIES = ["US", "UK", "CA", "DE", "FR", "AU", "BR", "MX", "IN", "CN"]
CITIES_BY_COUNTRY = {
    "US": ["New York", "Los Angeles", "Chicago", "Houston", "Phoenix"],
    "UK": ["London", "Manchester", "Birmingham", "Liverpool", "Leeds"],
    "CA": ["Toronto", "Vancouver", "Montreal", "Calgary", "Ottawa"],
    "DE": ["Berlin", "Munich", "Hamburg", "Frankfurt", "Cologne"],
    "FR": ["Paris", "Lyon", "Marseille", "Toulouse", "Nice"],
    "AU": ["Sydney", "Melbourne", "Brisbane", "Perth", "Adelaide"],
    "BR": ["São Paulo", "Rio de Janeiro", "Brasília", "Salvador", "Fortaleza"],
    "MX": ["Mexico City", "Guadalajara", "Monterrey", "Puebla", "Tijuana"],
    "IN": ["Mumbai", "Delhi", "Bangalore", "Hyderabad", "Chennai"],
    "CN": ["Beijing", "Shanghai", "Guangzhou", "Shenzhen", "Chengdu"]
}

# ASN ranges
ASN_RANGES = {
    "US": (1000, 5000), "UK": (5000, 6000), "CA": (6000, 7000),
    "DE": (7000, 8000), "FR": (8000, 9000), "AU": (9000, 10000),
    "BR": (10000, 11000), "MX": (11000, 12000), "IN": (12000, 13000),
    "CN": (13000, 14000)
}

VPN_ASN_INDICATORS = [2000, 3000, 4000, 15000, 16000, 17000]


def calculate_distance_km(lat1, lon1, lat2, lon2):
    """Calculate distance between two coordinates in km (Haversine formula)."""
    R = 6371  # Earth radius in km
    lat1, lon1, lat2, lon2 = map(radians, [lat1, lon1, lat2, lon2])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = sin(dlat/2)**2 + cos(lat1) * cos(lat2) * sin(dlon/2)**2
    c = 2 * atan2(sqrt(a), sqrt(1-a))
    return R * c


def generate_ip_address(country=None):
    """Generate a realistic IP address."""
    return f"{random.randint(1, 255)}.{random.randint(1, 255)}.{random.randint(1, 255)}.{random.randint(1, 255)}"


def generate_asn(country, is_vpn=False):
    """Generate ASN based on country, or VPN ASN if flagged."""
    if is_vpn:
        return random.choice(VPN_ASN_INDICATORS)
    if country in ASN_RANGES:
        return random.randint(*ASN_RANGES[country])
    return random.randint(1000, 20000)


def assign_fraud_archetype(app, event_time, day_of_month):
    """
    Assign fraud label based on multiple fraud archetypes with reduced determinism.
    Returns: (is_fraud, archetype_name, label_confidence)
    """
    device_vel = app.get('applications_per_device_24h', 0)
    ip_vel = app.get('applications_per_ip_24h', 0)
    is_disposable = app.get('is_disposable_email', 0)
    is_vpn = app.get('is_vpn', 0)
    distance = app.get('distance_km_ip_vs_address', 0)
    hour = event_time.hour if hasattr(event_time, 'hour') else 12
    
    time_drift_factor = 1.0 + (day_of_month / 30.0) * 0.3
    
    # 1. FRAUD RING / HIGH VELOCITY
    if device_vel >= 3 or ip_vel >= 3:
        base_prob = 0.35 + min(device_vel, ip_vel) * 0.08
        base_prob = min(base_prob * time_drift_factor, 0.85)
        if random.random() < base_prob:
            confidence = 'high' if (device_vel >= 5 or ip_vel >= 5) else 'medium'
            return True, 'fraud_ring', confidence
    
    # 2. LOW-AND-SLOW FRAUD
    if device_vel <= 1 and ip_vel <= 1:
        risk_score = 0.0
        if is_vpn: risk_score += 0.08
        if distance > 1000: risk_score += 0.12
        elif distance > 500: risk_score += 0.06
        if is_disposable: risk_score += 0.08
        signal_count = sum([is_vpn, distance > 500, is_disposable])
        if signal_count >= 2: risk_score += 0.10
        risk_score *= time_drift_factor
        if risk_score > 0 and random.random() < min(risk_score, 0.25):
            return True, 'low_and_slow', 'medium'
    
    # 3. ACCOUNT FARMING
    if is_disposable:
        risk_score = 0.10
        odd_hours = (hour < 6 or hour > 22) or (hour >= 14 and hour <= 16)
        if odd_hours: risk_score += 0.06
        if is_vpn: risk_score += 0.08
        risk_score *= time_drift_factor
        if random.random() < min(risk_score, 0.25):
            return True, 'account_farming', 'medium'
    
    # 4. GEO-BASED FRAUD
    if distance > 2000 and device_vel <= 2 and ip_vel <= 2:
        geo_risk = 0.03 + (distance / 15000) * 0.04
        geo_risk *= time_drift_factor
        if random.random() < min(geo_risk, 0.08):
            return True, 'geo_fraud', 'low'
    
    return False, 'legitimate', 'high'


def add_label_noise(fraud_labels, noise_rate=0.02):
    """Add controlled label noise by flipping a small percentage of labels."""
    n_noise = int(len(fraud_labels) * noise_rate)
    noise_indices = random.sample(range(len(fraud_labels)), n_noise)
    for idx in noise_indices:
        fraud_labels[idx] = 1 - fraud_labels[idx]
    return fraud_labels


def generate_application_data(n_applications, fraud_rate):
    """Generate synthetic onboarding application data with realistic fraud patterns."""
    # Track device/IP usage for velocity calculations
    device_applications = {}
    ip_applications = {}
    
    # Pre-create fraud ring devices/IPs
    n_fraud_rings = max(10, int(n_applications * fraud_rate * 0.15))
    fraud_ring_devices = [f"FRAUD_DEV_{i:04d}" for i in range(n_fraud_rings)]
    fraud_ring_ips = [f"FRAUD_IP_{i:04d}" for i in range(n_fraud_rings)]
    
    # Plan fraud ring activity
    fraud_ring_schedule = {}
    start_time = datetime(2024, 1, 1)
    
    for device_id in fraud_ring_devices:
        n_windows = random.randint(1, 2)
        for _ in range(n_windows):
            window_start = start_time + timedelta(
                days=random.randint(0, 29),
                hours=random.randint(0, 23)
            )
            n_apps_in_window = random.randint(3, 10)
            window_times = []
            for j in range(n_apps_in_window):
                app_time = window_start + timedelta(
                    hours=random.randint(0, 23),
                    minutes=random.randint(0, 59),
                    seconds=random.randint(0, 59)
                )
                window_times.append(app_time)
            window_times.sort()
            if device_id not in fraud_ring_schedule:
                fraud_ring_schedule[device_id] = []
            fraud_ring_schedule[device_id].extend(window_times)
    
    # Same for IPs
    fraud_ring_ip_schedule = {}
    for idx, ip_address in enumerate(fraud_ring_ips):
        if idx < len(fraud_ring_devices):
            device_id = fraud_ring_devices[idx]
            if device_id in fraud_ring_schedule:
                fraud_ring_ip_schedule[ip_address] = fraud_ring_schedule[device_id].copy()
                continue
        n_windows = random.randint(1, 2)
        for _ in range(n_windows):
            window_start = start_time + timedelta(
                days=random.randint(0, 29),
                hours=random.randint(0, 23)
            )
            n_apps_in_window = random.randint(3, 8)
            window_times = []
            for j in range(n_apps_in_window):
                app_time = window_start + timedelta(
                    hours=random.randint(0, 23),
                    minutes=random.randint(0, 59),
                    seconds=random.randint(0, 59)
                )
                window_times.append(app_time)
            window_times.sort()
            if ip_address not in fraud_ring_ip_schedule:
                fraud_ring_ip_schedule[ip_address] = []
            fraud_ring_ip_schedule[ip_address].extend(window_times)
    
    # Generate event times
    event_times = []
    for i in range(n_applications):
        event_time = start_time + timedelta(
            days=random.randint(0, 30),
            hours=random.randint(0, 23),
            minutes=random.randint(0, 59),
            seconds=random.randint(0, 59)
        )
        event_times.append(event_time)
    
    # Add fraud ring scheduled times
    all_fraud_ring_times = []
    for times in fraud_ring_schedule.values():
        all_fraud_ring_times.extend(times)
    for times in fraud_ring_ip_schedule.values():
        all_fraud_ring_times.extend(times)
    
    n_replace = min(len(all_fraud_ring_times), int(n_applications * 0.1))
    replace_indices = random.sample(range(n_applications), n_replace)
    for idx, fraud_time in zip(replace_indices[:len(all_fraud_ring_times)], all_fraud_ring_times[:n_replace]):
        event_times[idx] = fraud_time
    
    event_times.sort()
    
    remaining_fraud_times = {device: times.copy() for device, times in fraud_ring_schedule.items()}
    remaining_ip_times = {ip: times.copy() for ip, times in fraud_ring_ip_schedule.items()}
    
    applications = []
    
    # Generate applications in time order
    for i in range(n_applications):
        application_id = f"APP_{i+1:06d}"
        event_time = event_times[i]
        
        is_fraud_ring_time = False
        assigned_device = None
        assigned_ip = None
        
        # Check device schedules
        for device_id, times in remaining_fraud_times.items():
            if times and abs((times[0] - event_time).total_seconds()) < 300:
                assigned_device = device_id
                times.pop(0)
                is_fraud_ring_time = True
                device_idx = fraud_ring_devices.index(device_id)
                if device_idx < len(fraud_ring_ips):
                    matched_ip = fraud_ring_ips[device_idx]
                    if matched_ip in remaining_ip_times and remaining_ip_times[matched_ip]:
                        if abs((remaining_ip_times[matched_ip][0] - event_time).total_seconds()) < 600:
                            assigned_ip = matched_ip
                            remaining_ip_times[matched_ip].pop(0)
                break
        
        if assigned_ip is None:
            for ip_address, times in remaining_ip_times.items():
                if times and abs((times[0] - event_time).total_seconds()) < 300:
                    assigned_ip = ip_address
                    times.pop(0)
                    break
        
        first_name = fake.first_name()
        last_name = fake.last_name()
        is_fraud_ring_candidate = is_fraud_ring_time or (assigned_device is not None)
        
        # Email domain selection
        day_of_month = (event_time - start_time).days
        time_factor = 1.0 + min(day_of_month / 30.0, 1.0) * 0.2
        disposable_prob = 0.04 * time_factor if is_fraud_ring_candidate else 0.03 * time_factor
        use_disposable = random.random() < disposable_prob
        
        if use_disposable:
            email_domain = random.choice(DISPOSABLE_EMAIL_DOMAINS)
            is_disposable_email = 1
        else:
            if random.random() < 0.4:
                email_domain = random.choice(LEGITIMATE_EMAIL_DOMAINS)
            else:
                email_domain = fake.domain_name()
            is_disposable_email = 0
        
        email = f"{first_name.lower()}.{last_name.lower()}@{email_domain}"
        
        # Country and location
        ip_country = random.choice(COUNTRIES)
        address_country = ip_country
        geo_mismatch_prob = 0.05 if not is_fraud_ring_candidate else 0.25
        if random.random() < geo_mismatch_prob:
            address_country = random.choice([c for c in COUNTRIES if c != ip_country])
        
        city = random.choice(CITIES_BY_COUNTRY.get(address_country, ["Unknown"]))
        address = fake.address().replace('\n', ', ')
        
        # VPN usage
        time_factor = 1.0 + min(day_of_month / 30.0, 1.0) * 0.3
        vpn_prob_legit = 0.10 * time_factor
        vpn_prob_fraud = 0.30 * time_factor
        is_vpn = random.random() < (vpn_prob_fraud if is_fraud_ring_candidate else vpn_prob_legit)
        
        ip_address = generate_ip_address(ip_country)
        asn = generate_asn(ip_country, is_vpn)
        
        device_type = random.choice(DEVICE_TYPES)
        browser = random.choice(BROWSERS)
        
        # Device assignment
        if assigned_device is not None:
            device_id = assigned_device
            if assigned_ip is not None:
                ip_address = assigned_ip
            else:
                device_idx = fraud_ring_devices.index(assigned_device)
                if device_idx < len(fraud_ring_ips):
                    ip_address = fraud_ring_ips[device_idx]
                else:
                    ip_address = random.choice(fraud_ring_ips)
        elif is_fraud_ring_candidate and random.random() < 0.3:
            device_id = random.choice(fraud_ring_devices)
            device_idx = fraud_ring_devices.index(device_id)
            if device_idx < len(fraud_ring_ips) and random.random() < 0.7:
                ip_address = fraud_ring_ips[device_idx]
            else:
                ip_address = random.choice(fraud_ring_ips)
        else:
            if device_applications and random.random() < 0.10:
                device_id = random.choice(list(device_applications.keys()))
            else:
                device_id = f"DEV_{fake.uuid4()}"
            if ip_applications and random.random() < 0.12:
                ip_address = random.choice(list(ip_applications.keys()))
        
        if device_id not in device_applications:
            device_applications[device_id] = []
        device_applications[device_id].append((event_time, application_id))
        
        if ip_address not in ip_applications:
            ip_applications[ip_address] = []
        ip_applications[ip_address].append((event_time, application_id))
        
        # Calculate velocity
        cutoff_time = event_time - timedelta(hours=24)
        device_recent = [app for app in device_applications[device_id]
                        if app[0] >= cutoff_time and app[0] < event_time]
        applications_per_device_24h = len(device_recent)
        
        ip_recent = [app for app in ip_applications[ip_address]
                    if app[0] >= cutoff_time and app[0] < event_time]
        applications_per_ip_24h = len(ip_recent)
        
        # Distance calculation
        if address_country == ip_country:
            base_lat = float(fake.latitude())
            base_lon = float(fake.longitude())
            address_lat = base_lat + random.uniform(-2, 2)
            address_lon = base_lon + random.uniform(-2, 2)
            ip_lat = base_lat + random.uniform(-1, 1)
            ip_lon = base_lon + random.uniform(-1, 1)
        else:
            address_lat = float(fake.latitude())
            address_lon = float(fake.longitude())
            ip_lat = float(fake.latitude())
            ip_lon = float(fake.longitude())
        
        distance_km_ip_vs_address = calculate_distance_km(ip_lat, ip_lon, address_lat, address_lon)
        
        applications.append({
            "application_id": application_id,
            "event_time": event_time,
            "first_name": first_name,
            "last_name": last_name,
            "email": email,
            "email_domain": email_domain,
            "is_disposable_email": is_disposable_email,
            "ip_address": ip_address,
            "asn": asn,
            "is_vpn": 1 if is_vpn else 0,
            "country": address_country,
            "city": city,
            "address": address,
            "device_id": device_id,
            "device_type": device_type,
            "browser": browser,
            "applications_per_device_24h": applications_per_device_24h,
            "applications_per_ip_24h": applications_per_ip_24h,
            "distance_km_ip_vs_address": distance_km_ip_vs_address,
            "is_fraud_ring_candidate": is_fraud_ring_candidate
        })
    
    # Assign fraud labels
    fraud_labels = []
    archetypes = []
    label_confidences = []
    
    for i, app in enumerate(applications):
        event_time_obj = app['event_time']
        if isinstance(event_time_obj, str):
            event_time_obj = datetime.strptime(event_time_obj, "%Y-%m-%d %H:%M:%S")
        day_of_month = event_time_obj.day
        
        is_fraud, archetype, confidence = assign_fraud_archetype(
            app, event_time_obj, day_of_month
        )
        
        fraud_labels.append(1 if is_fraud else 0)
        archetypes.append(archetype)
        label_confidences.append(confidence)
    
    # Adjust fraud rate if needed
    current_fraud_rate = sum(fraud_labels) / len(fraud_labels)
    target_fraud = int(n_applications * fraud_rate)
    current_fraud = sum(fraud_labels)
    
    if current_fraud < target_fraud:
        legit_indices = [i for i, label in enumerate(fraud_labels) if label == 0]
        n_add = target_fraud - current_fraud
        flip_indices = random.sample(legit_indices, min(n_add, len(legit_indices)))
        for idx in flip_indices:
            fraud_labels[idx] = 1
            fraud_arch_types = ['low_and_slow', 'account_farming', 'geo_fraud']
            archetypes[idx] = random.choice(fraud_arch_types)
            label_confidences[idx] = 'low'
    elif current_fraud > target_fraud:
        fraud_indices = [i for i, label in enumerate(fraud_labels) if label == 1]
        n_remove = current_fraud - target_fraud
        fraud_with_confidence = [(i, conf) for i, conf in zip(fraud_indices, [label_confidences[i] for i in fraud_indices])]
        fraud_with_confidence.sort(key=lambda x: 0 if x[1] == 'high' else (1 if x[1] == 'medium' else 2))
        flip_indices = [i for i, _ in fraud_with_confidence[:min(n_remove, len(fraud_with_confidence))]]
        for idx in flip_indices:
            fraud_labels[idx] = 0
            archetypes[idx] = 'legitimate'
            label_confidences[idx] = 'high'
    
    # Add label noise
    fraud_labels = add_label_noise(fraud_labels, LABEL_NOISE_RATE)
    
    # Assign to applications
    for i, app in enumerate(applications):
        app['fraud_label'] = fraud_labels[i]
        app['fraud_archetype'] = archetypes[i]
        app['label_confidence'] = label_confidences[i]
        
        if isinstance(app['event_time'], datetime):
            app['event_time'] = app['event_time'].strftime("%Y-%m-%d %H:%M:%S")
        
        app['distance_km_ip_vs_address'] = round(app['distance_km_ip_vs_address'], 2)
        
        if 'is_fraud_ring_candidate' in app:
            del app['is_fraud_ring_candidate']
    
    return pd.DataFrame(applications)


def main():
    """Main function to generate and save the dataset."""
    print(f"Generating {N_APPLICATIONS} synthetic onboarding applications...")
    print(f"Target fraud rate: {FRAUD_RATE_TARGET*100:.1f}%")
    print("Using multi-signal fraud risk scoring with realistic patterns...")
    
    # Generate data
    df = generate_application_data(N_APPLICATIONS, FRAUD_RATE_TARGET)
    
    # Create output directory if it doesn't exist
    os.makedirs(os.path.dirname(OUTPUT_FILE), exist_ok=True)
    
    # Save to CSV
    df.to_csv(OUTPUT_FILE, index=False)
    
    # Print summary statistics
    print(f"\nDataset generated successfully!")
    print(f"Output: {OUTPUT_FILE}")
    print(f"\nDataset shape: {df.shape}")
    print(f"\nFraud rate: {df['fraud_label'].mean()*100:.2f}%")
    print(f"Fraud cases: {df['fraud_label'].sum()}")
    print(f"Legitimate cases: {(df['fraud_label'] == 0).sum()}")
    
    print(f"\nFraud pattern statistics:")
    print(f"  Disposable emails (fraud): {df[df['fraud_label']==1]['is_disposable_email'].mean()*100:.1f}%")
    print(f"  Disposable emails (legit): {df[df['fraud_label']==0]['is_disposable_email'].mean()*100:.1f}%")
    disposable_fraud_rate = df[df['is_disposable_email']==1]['fraud_label'].mean()*100 if (df['is_disposable_email']==1).sum() > 0 else 0
    print(f"  Disposable email fraud rate: {disposable_fraud_rate:.1f}% (target: 10-30%)")
    print(f"  VPN usage (fraud): {df[df['fraud_label']==1]['is_vpn'].mean()*100:.1f}% (target: 20-40%)")
    print(f"  VPN usage (legit): {df[df['fraud_label']==0]['is_vpn'].mean()*100:.1f}% (target: 5-15%)")
    
    fraud_df = df[df['fraud_label']==1]
    legit_df = df[df['fraud_label']==0]
    
    print(f"\nVelocity patterns:")
    print(f"  High velocity device (fraud, >=3): {(fraud_df['applications_per_device_24h'] >= 3).mean()*100:.1f}%")
    print(f"  High velocity device (fraud, >=5): {(fraud_df['applications_per_device_24h'] >= 5).mean()*100:.1f}%")
    print(f"  High velocity device (legit, >=3): {(legit_df['applications_per_device_24h'] >= 3).mean()*100:.1f}%")
    print(f"  High velocity IP (fraud, >=3): {(fraud_df['applications_per_ip_24h'] >= 3).mean()*100:.1f}%")
    print(f"  High velocity IP (fraud, >=5): {(fraud_df['applications_per_ip_24h'] >= 5).mean()*100:.1f}%")
    print(f"  High velocity IP (legit, >=3): {(legit_df['applications_per_ip_24h'] >= 3).mean()*100:.1f}%")
    
    print(f"\nFraud archetypes:")
    if 'fraud_archetype' in df.columns:
        archetype_counts = df[df['fraud_label']==1]['fraud_archetype'].value_counts()
        for arch, count in archetype_counts.items():
            pct = (count / fraud_df.shape[0]) * 100
            print(f"  {arch}: {count} ({pct:.1f}%)")
    
    print(f"\nLabel confidence distribution:")
    if 'label_confidence' in df.columns:
        conf_counts = df['label_confidence'].value_counts()
        for conf, count in conf_counts.items():
            pct = (count / len(df)) * 100
            print(f"  {conf}: {count} ({pct:.1f}%)")
    
    print(f"\nFirst few rows:")
    print(df.head())


if __name__ == "__main__":
    main()
