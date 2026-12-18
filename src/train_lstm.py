"""Train the existing LSTM demand model from the larger sample daily dataset."""
from pathlib import Path
import numpy as np
import pandas as pd
import tensorflow as tf
import joblib
from sklearn.preprocessing import MinMaxScaler
from src.data_utils import load_operations

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data/sample_daily_operations.csv"
MODELS_DIR = ROOT / "models"
MODELS_DIR.mkdir(exist_ok=True)

# Set seeds for reproducibility
np.random.seed(42)
tf.random.set_seed(42)
tf.keras.utils.set_random_seed(42)

df = load_operations(DATA_PATH).sort_values(["food_item", "date"])
foods = sorted(df.food_item.unique())
Xs = []
ys = []
scalers = {}

for food in foods:
    g = df[df.food_item == food].sort_values("date")
    vals = g[["sold_qty", "customers", "day_of_week", "is_weekend"]].to_numpy("float32")
    sc = MinMaxScaler().fit(vals)
    scalers[food] = sc
    a = sc.transform(vals)
    for i in range(21, len(a)):
        Xs.append(a[i-21:i])
        ys.append(a[i, 0])

X = np.array(Xs, dtype="float32")
y = np.array(ys, dtype="float32")

cut = int(0.8 * len(X))
m = tf.keras.Sequential([
    tf.keras.layers.Input((21, 4)),
    tf.keras.layers.LSTM(48),
    tf.keras.layers.Dropout(0.2),
    tf.keras.layers.Dense(24, activation="relu"),
    tf.keras.layers.Dense(1)
])
m.compile(optimizer="adam", loss="mse", metrics=["mae"])
m.fit(X[:cut], y[:cut], validation_data=(X[cut:], y[cut:]), epochs=18, batch_size=32,
      callbacks=[tf.keras.callbacks.EarlyStopping(patience=4, restore_best_weights=True)])

m.save(MODELS_DIR / "demand_lstm.keras")
joblib.dump(scalers, MODELS_DIR / "lstm_scalers.joblib")
print("LSTM saved. Sequence count:", len(X))
