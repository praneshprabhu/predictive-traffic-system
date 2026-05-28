import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping
import matplotlib.pyplot as plt
import os
import joblib

print("=" * 50)
print("TRAFFIC LSTM TRAINING")
print("=" * 50)

# Load data
if not os.path.exists('traffic_data.csv'):
    print("❌ No data file found! Run 'python monitor.py' first.")
    exit()

df = pd.read_csv('traffic_data.csv')
print(f"✅ Loaded {len(df)} records")

# Find total column
total_col = None
for col in df.columns:
    if 'total' in col.lower():
        total_col = col
        break

if total_col is None:
    print("❌ No 'total' column found!")
    exit()

print(f"📊 Using column: '{total_col}'")

# Extract data
data = df[total_col].values.reshape(-1, 1)

if len(data) < 15:
    print(f"❌ Need at least 15 records. Only have {len(data)}.")
    print("Run 'python monitor.py' for 15+ minutes to collect more data.")
    exit()

# Normalize
scaler = MinMaxScaler()
data_scaled = scaler.fit_transform(data)

# Create sequences
def create_sequences(data, seq_length=10):
    X, y = [], []
    for i in range(len(data) - seq_length - 1):
        X.append(data[i:i+seq_length])
        y.append(data[i+seq_length])
    return np.array(X), np.array(y)

SEQ_LENGTH = min(10, len(data) // 3)
X, y = create_sequences(data_scaled, SEQ_LENGTH)

print(f"✅ Created {len(X)} training sequences")

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Build model
model = Sequential([
    LSTM(50, return_sequences=True, input_shape=(SEQ_LENGTH, 1)),
    Dropout(0.2),
    LSTM(25, return_sequences=False),
    Dropout(0.2),
    Dense(1)
])

model.compile(optimizer='adam', loss='mse', metrics=['mae'])
print("✅ Model built")

# Train
early_stop = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)

print("\n🚀 Training model...")
history = model.fit(
    X_train, y_train,
    epochs=50,
    batch_size=16,
    validation_data=(X_test, y_test),
    callbacks=[early_stop],
    verbose=1
)

# Save model (NO KERAS ERROR - using .keras format)
model.save('traffic_lstm_model.keras')
joblib.dump(scaler, 'scaler.pkl')
print("\n✅ Model saved as 'traffic_lstm_model.keras'")
print("✅ Scaler saved as 'scaler.pkl'")

# Evaluate
loss, mae = model.evaluate(X_test, y_test, verbose=0)
print(f"\n📊 Model Performance:")
print(f"   Loss: {loss:.4f}")
print(f"   MAE: {mae:.4f}")

# Plot
plt.figure(figsize=(10, 4))
plt.plot(history.history['loss'], label='Training Loss')
plt.plot(history.history['val_loss'], label='Validation Loss')
plt.title('Model Training History')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()
plt.savefig('training_history.png')
print("📊 Training plot saved as 'training_history.png'")

print("\n" + "=" * 50)
print("✅ TRAINING COMPLETE!")
print("=" * 50)