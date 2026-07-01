# ============================================================
# Human Behavior Analysis Using Machine Learning
# Author: Mounika Gudapati
# Tools: Python, Pandas, NumPy, Faker, Scikit-learn, Matplotlib
# ============================================================

# ── STEP 1: IMPORT LIBRARIES & FIX SEED ─────────────────────
import pandas as pd
import numpy as np
from faker import Faker
import random
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
import matplotlib.pyplot as plt

# Fix random seed for consistent results every run
random.seed(42)
np.random.seed(42)
Faker.seed(42)

# ── STEP 2: GENERATE SYNTHETIC DATASET ──────────────────────
fake = Faker()

num_records = 1000
user_ids = [fake.uuid4() for _ in range(100)]  # 100 unique users
activity_types = ['login', 'purchase', 'click', 'view']

data = []
for _ in range(num_records):
    user_id = random.choice(user_ids)
    activity_type = random.choice(activity_types)
    timestamp = fake.date_time_this_year()
    duration = round(random.uniform(0.1, 30.0), 2)  # Duration in minutes
    location = fake.city()
    device_type = random.choice(['mobile', 'desktop', 'tablet'])
    data.append([user_id, activity_type, timestamp, duration, location, device_type])

columns = ['User_ID', 'Activity_Type', 'Timestamp', 'Duration', 'Location', 'Device_Type']
df = pd.DataFrame(data, columns=columns)

print("=" * 60)
print("STEP 1: SYNTHETIC DATASET GENERATED")
print("=" * 60)
print(df.head())
print(f"\nTotal Records : {len(df)}")
print(f"Unique Users  : {df['User_ID'].nunique()}")

# Save to CSV
df.to_csv('synthetic_user_activity.csv', index=False)
print("\nDataset saved to synthetic_user_activity.csv")

# ── STEP 3: DATA PREPROCESSING ──────────────────────────────
df = pd.read_csv('synthetic_user_activity.csv')

# Convert Timestamp to datetime
df['Timestamp'] = pd.to_datetime(df['Timestamp'])

# Normalize Duration
df['Duration'] = (df['Duration'] - df['Duration'].min()) / \
                 (df['Duration'].max() - df['Duration'].min())

# Encode categorical variables
df['Activity_Type'] = df['Activity_Type'].astype('category').cat.codes
df['Location'] = df['Location'].astype('category').cat.codes
df['Device_Type'] = df['Device_Type'].astype('category').cat.codes

print("\n" + "=" * 60)
print("STEP 2: DATA PREPROCESSING COMPLETE")
print("=" * 60)
print(df.head())

# ── STEP 4: ASSIGN BEHAVIOR LABELS ──────────────────────────
def assign_behavior(activity_type, duration):
    if activity_type == 1 and duration > 0.5:
        return 'Positive'
    elif activity_type == 2 and duration < 0.3:
        return 'Negative'
    else:
        return 'Neutral'

df['Behavior'] = df.apply(
    lambda row: assign_behavior(row['Activity_Type'], row['Duration']),
    axis=1
)

print("\n" + "=" * 60)
print("STEP 3: BEHAVIOR LABELS ASSIGNED")
print("=" * 60)
print(df['Behavior'].value_counts())
print(f"\nPositive Users : {len(df[df['Behavior'] == 'Positive'])}")
print(f"Negative Users : {len(df[df['Behavior'] == 'Negative'])}")
print(f"Neutral Users  : {len(df[df['Behavior'] == 'Neutral'])}")

# Encode behavior labels
df['Behavior'] = df['Behavior'].astype('category').cat.codes

# ── STEP 5: FEATURE EXTRACTION ──────────────────────────────
X = df[['Activity_Type', 'Duration', 'Location', 'Device_Type']]
y = df['Behavior']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)

print("\n" + "=" * 60)
print("STEP 4: FEATURE EXTRACTION & DATA SPLIT")
print("=" * 60)
print(f"Training Samples : {len(X_train)}")
print(f"Testing Samples  : {len(X_test)}")

# ── STEP 6: MODEL TRAINING ──────────────────────────────────
clf = RandomForestClassifier(n_estimators=100, random_state=42)
clf.fit(X_train, y_train)

print("\n" + "=" * 60)
print("STEP 5: MODEL TRAINING COMPLETE")
print("=" * 60)
print("Random Forest Classifier trained successfully!")

# ── STEP 7: MODEL EVALUATION ────────────────────────────────
y_pred = clf.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)

print("\n" + "=" * 60)
print("STEP 6: MODEL EVALUATION")
print("=" * 60)
print(f"Accuracy: {accuracy}")
print("\nClassification Report:")
print(classification_report(y_test, y_pred,
      target_names=['Negative', 'Neutral', 'Positive']))

# ── STEP 8: USER BEHAVIOR PREDICTIONS TABLE ─────────────────
behavior_map = {0: 'Negative', 1: 'Neutral', 2: 'Positive'}

user_behavior_df = pd.DataFrame({
    'User_ID': y_test.index,
    'Actual_Behavior': y_test.map(behavior_map),
    'Predicted_Behavior': [behavior_map.get(p, 'Unknown') for p in y_pred]
})

print("\n" + "=" * 60)
print("STEP 7: USER BEHAVIOR PREDICTIONS TABLE")
print("=" * 60)
print(user_behavior_df.to_string(index=False))
print(f"\nTotal Predictions : {len(user_behavior_df)}")
print("\nPredicted Behavior Summary:")
print(user_behavior_df['Predicted_Behavior'].value_counts())

# ── STEP 9: VISUALIZATIONS ──────────────────────────────────

# Chart 1 - Behavior Distribution
plt.figure(figsize=(8, 6))
plt.hist(
    user_behavior_df['Predicted_Behavior'],
    bins=np.arange(4) - 0.5,
    edgecolor='black',
    rwidth=0.8,
    color='#2E75B6'
)
plt.xticks([0, 1, 2], ['Negative', 'Neutral', 'Positive'])
plt.xlabel('Behavior')
plt.ylabel('Number of Users')
plt.title('Predicted User Behavior Distribution (Full Test Set)')
plt.tight_layout()
plt.savefig('behavior_distribution.png', dpi=150)
plt.show()
print("Chart 1: Behavior Distribution saved!")

# Chart 2 - Feature Importance
feature_importances = pd.Series(clf.feature_importances_, index=X.columns)
plt.figure(figsize=(8, 5))
feature_importances.nlargest(4).plot(kind='barh', color='#2E75B6')
plt.title('Feature Importance - Random Forest')
plt.xlabel('Importance Score')
plt.tight_layout()
plt.savefig('feature_importance.png', dpi=150)
plt.show()
print("Chart 2: Feature Importance saved!")

# ── FINAL SUMMARY ────────────────────────────────────────────
print("\n" + "=" * 60)
print("PROJECT COMPLETE - FINAL SUMMARY")
print("=" * 60)
print(f"Total Records  : {len(df)}")
print(f"Unique Users   : 100")
print(f"Model          : Random Forest (100 Trees)")
print(f"Final Accuracy : {accuracy * 100:.2f}%")
print("=" * 60)
