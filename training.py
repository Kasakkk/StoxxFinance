import pandas as pd
import numpy as np
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
import joblib

# 1. Load & Clean Data chronologically
df = pd.read_csv('stocks.csv')
df['date'] = pd.to_datetime(df['date'], format='%d-%m-%Y')
df = df.sort_values('date').reset_index(drop=True)

# 2. Advanced Feature Engineering (No 3-row rolling calculations!)
df['return_1d'] = df['close'].pct_change(1)
df['return_2d'] = df['close'].pct_change(2)
df['return_3d'] = df['close'].pct_change(3)

df['ma_5'] = df['close'].rolling(5).mean()
df['ma_10'] = df['close'].rolling(10).mean()
df['std_5'] = df['close'].rolling(5).std()
df['std_10'] = df['close'].rolling(10).std()

df['volume_ma5'] = df['volume'].rolling(5).mean()
df['volume_ratio'] = df['volume'] / (df['volume_ma5'] + 1e-8)

# Constructing chronological features
for i in range(1, 4):
    df[f'close_lag_{i}'] = df['close'].shift(i)
    df[f'volume_lag_{i}'] = df['volume'].shift(i)

# Define Target: Will the close price go UP tomorrow?
df['target'] = (df['close'].shift(-1) > df['close']).astype(int)
df_clean = df.dropna().copy()

# List of precise features to match backend 
features = [
    'open', 'high', 'low', 'close', 'volume',
    'return_1d', 'return_2d', 'return_3d',
    'ma_5', 'ma_10', 'std_5', 'std_10', 'volume_ratio',
    'close_lag_1', 'close_lag_2', 'close_lag_3',
    'volume_lag_1', 'volume_lag_2', 'volume_lag_3'
]

X = df_clean[features]
y = df_clean['target']

# 3. TimeSeries Cross-Validation Setup
tscv = TimeSeriesSplit(n_splits=5)
for train_idx, test_idx in tscv.split(X):
    X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
    y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

# 4. Scale and Train
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)

clf = RandomForestClassifier(n_estimators=150, max_depth=7, random_state=42)
clf.fit(X_train_scaled, y_train)

# Save pipeline components
joblib.dump(clf, 'model.pkl')
joblib.dump(scaler, 'scaler.pkl')
print("🔥 Upgraded pipeline objects exported successfully!")