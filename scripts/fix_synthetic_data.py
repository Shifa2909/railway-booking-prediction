"""
Fix synthetic data to have realistic patterns for Railway booking predictions
"""
import pandas as pd
import numpy as np
from datetime import datetime, timedelta

print("Loading original data...")
df = pd.read_csv('Railway Ticket Confirmation.csv.csv')

# Set random seed for reproducibility
np.random.seed(42)

print("Generating realistic booking patterns...")

# Create realistic date ranges
base_journey_date = datetime(2024, 1, 15)
journey_dates = []
booking_dates = []

for i in range(len(df)):
    # Journey date: spread over 365 days
    days_offset = np.random.randint(0, 365)
    journey_date = base_journey_date + timedelta(days=days_offset)
    
    # Lead time: realistic distribution
    # 10% last minute (0-2 days)
    # 30% short notice (3-14 days)
    # 40% moderate advance (15-60 days)
    # 15% long advance (61-90 days)
    # 5% very early (91-120 days)
    
    rand = np.random.random()
    if rand < 0.10:
        lead_days = np.random.randint(0, 3)
    elif rand < 0.40:
        lead_days = np.random.randint(3, 15)
    elif rand < 0.80:
        lead_days = np.random.randint(15, 61)
    elif rand < 0.95:
        lead_days = np.random.randint(61, 91)
    else:
        lead_days = np.random.randint(91, 121)
    
    booking_date = journey_date - timedelta(days=lead_days)
    
    journey_dates.append(journey_date.strftime('%Y-%m-%d'))
    booking_dates.append(booking_date.strftime('%Y-%m-%d'))

# Update dates
df['Date of Journey'] = journey_dates
df['Booking Date'] = booking_dates

# Add more realistic variations to other columns
# Vary seat availability more realistically
df['Seat Availability'] = np.random.choice(
    [5, 10, 20, 30, 50, 75, 100, 150, 200],
    size=len(df),
    p=[0.05, 0.10, 0.15, 0.20, 0.25, 0.15, 0.05, 0.03, 0.02]
)

# Vary waitlist positions more realistically
# 70% confirmed (no waitlist), 30% waitlisted
waitlist_mask = np.random.random(len(df)) < 0.30
df['Waitlist Position'] = 0
df.loc[waitlist_mask, 'Waitlist Position'] = np.random.choice(
    [1, 2, 3, 5, 10, 15, 20, 30, 50],
    size=waitlist_mask.sum(),
    p=[0.20, 0.20, 0.15, 0.15, 0.12, 0.08, 0.05, 0.03, 0.02]
)

# Vary number of passengers more realistically
# Most bookings are 1-4 passengers
df['Number of Passengers'] = np.random.choice(
    [1, 2, 3, 4, 5, 6],
    size=len(df),
    p=[0.20, 0.35, 0.25, 0.12, 0.05, 0.03]
)

# Vary travel distance to be more realistic (50-3000 km)
# Most common: 200-800 km range
distance_samples = np.concatenate([
    np.random.randint(50, 200, int(len(df) * 0.15)),      # Short: 15%
    np.random.randint(200, 500, int(len(df) * 0.35)),     # Medium: 35%
    np.random.randint(500, 1000, int(len(df) * 0.30)),    # Long: 30%
    np.random.randint(1000, 2000, int(len(df) * 0.15)),   # Very long: 15%
    np.random.randint(2000, 3000, len(df) - int(len(df) * 0.95))  # Ultra long: 5%
])
np.random.shuffle(distance_samples)
df['Travel Distance'] = distance_samples[:len(df)]

# Travel time should correlate with distance (roughly 50-80 km/hour for trains)
# Convert to minutes
df['Travel Time'] = (df['Travel Distance'] / np.random.uniform(50, 80, len(df)) * 60).astype(int)

# Number of stations should correlate with distance
df['Number of Stations'] = (df['Travel Distance'] / np.random.uniform(80, 150, len(df))).astype(int).clip(2, 50)

# Make confirmation status more realistic based on waitlist
df['Current Status'] = 'CNF'
df.loc[df['Waitlist Position'] > 0, 'Current Status'] = 'WL'
# Some RAC bookings (5% of total)
rac_mask = np.random.random(len(df)) < 0.05
df.loc[rac_mask, 'Current Status'] = 'RAC'
# Very few cancellations (2% of total)
can_mask = np.random.random(len(df)) < 0.02
df.loc[can_mask, 'Current Status'] = 'CAN'

# Update confirmation status to match
df['Confirmation Status'] = df['Current Status'].map({
    'CNF': 'Confirmed',
    'WL': 'Waitlisted',
    'RAC': 'RAC',
    'CAN': 'Cancelled'
})

# Make holiday/peak season more realistic (about 30% of bookings)
df['Holiday or Peak Season'] = np.random.choice(
    ['Yes', 'No'],
    size=len(df),
    p=[0.30, 0.70]
)

print("Saving improved data...")
df.to_csv('Railway Ticket Confirmation.csv.csv', index=False)

print("\n✅ Data fixed successfully!")
print("\nNew data statistics:")
print(f"Date range: {df['Date of Journey'].min()} to {df['Date of Journey'].max()}")

# Calculate and show lead time distribution
df['Booking Date'] = pd.to_datetime(df['Booking Date'])
df['Date of Journey'] = pd.to_datetime(df['Date of Journey'])
df['Lead Time'] = (df['Date of Journey'] - df['Booking Date']).dt.days

print(f"\nLead Time Distribution:")
print(f"  Mean: {df['Lead Time'].mean():.1f} days")
print(f"  Median: {df['Lead Time'].median():.0f} days")
print(f"  Min: {df['Lead Time'].min():.0f} days")
print(f"  Max: {df['Lead Time'].max():.0f} days")
print(f"  Std Dev: {df['Lead Time'].std():.1f} days")

print(f"\nLead Time Categories:")
print(f"  Last minute (0-2 days): {(df['Lead Time'] <= 2).sum()} ({(df['Lead Time'] <= 2).sum()/len(df)*100:.1f}%)")
print(f"  Short (3-14 days): {((df['Lead Time'] > 2) & (df['Lead Time'] <= 14)).sum()} ({((df['Lead Time'] > 2) & (df['Lead Time'] <= 14)).sum()/len(df)*100:.1f}%)")
print(f"  Moderate (15-60 days): {((df['Lead Time'] > 14) & (df['Lead Time'] <= 60)).sum()} ({((df['Lead Time'] > 14) & (df['Lead Time'] <= 60)).sum()/len(df)*100:.1f}%)")
print(f"  Advance (61-120 days): {(df['Lead Time'] > 60).sum()} ({(df['Lead Time'] > 60).sum()/len(df)*100:.1f}%)")

print(f"\nStatus Distribution:")
print(df['Current Status'].value_counts())
print(f"\nSeat Availability range: {df['Seat Availability'].min()}-{df['Seat Availability'].max()}")
print(f"Passenger count range: {df['Number of Passengers'].min()}-{df['Number of Passengers'].max()}")
print(f"Distance range: {df['Travel Distance'].min()}-{df['Travel Distance'].max()} km")
