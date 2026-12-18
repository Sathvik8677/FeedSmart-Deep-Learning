"""Train ANN from the supplied 150-row food-wise dataset.
Run: python -m src.train_ann
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import tensorflow as tf
import joblib
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from src.data_utils import load_operations

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/FeedSmart_AI_150_Demo_Records.csv"
MODELS = ROOT / "models"
OUT = ROOT / "outputs"
MODELS.mkdir(exist_ok=True)
OUT.mkdir(exist_ok=True)

# Set seeds for reproducibility
np.random.seed(42)
tf.random.set_seed(42)
tf.keras.utils.set_random_seed(42)

df = load_operations(DATA)

# Explicitly encode food identity so the network can learn food-specific patterns.
food_categories=sorted(df["food_item"].astype(str).unique())
food_to_idx={name:i for i,name in enumerate(food_categories)}
food_idx=df["food_item"].astype(str).map(food_to_idx).to_numpy()
food_onehot=np.eye(len(food_categories),dtype=np.float32)[food_idx]
numeric_cols=["customers","prepared_qty","sold_qty","day_of_week","is_weekend"]
numeric=df[numeric_cols].to_numpy(dtype=np.float32)
target=df["leftover_qty"].to_numpy(dtype=np.float32).reshape(-1,1)

x_scaler=StandardScaler()
y_scaler=StandardScaler()
numeric_scaled=x_scaler.fit_transform(numeric).astype(np.float32)
y_scaled=y_scaler.fit_transform(target).astype(np.float32)
X=np.concatenate([numeric_scaled,food_onehot],axis=1).astype(np.float32)

indices=np.arange(len(df))
train_idx,test_idx=train_test_split(indices,test_size=0.2,random_state=42)
tf.keras.utils.set_random_seed(42)
model=tf.keras.Sequential([
    tf.keras.layers.Input(shape=(X.shape[1],)),
    tf.keras.layers.Dense(64,activation="relu"),
    tf.keras.layers.BatchNormalization(),
    tf.keras.layers.Dropout(0.20),
    tf.keras.layers.Dense(32,activation="relu",kernel_regularizer=tf.keras.regularizers.l2(1e-4)),
    tf.keras.layers.Dense(16,activation="relu"),
    tf.keras.layers.Dense(1)
])
model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),loss="mse",metrics=["mae"])
history=model.fit(X[train_idx],y_scaled[train_idx],validation_split=0.2,epochs=100,batch_size=16,verbose=1,
    callbacks=[tf.keras.callbacks.EarlyStopping(monitor="val_loss",patience=12,restore_best_weights=True)])
pred_scaled=model.predict(X[test_idx],verbose=0)
pred=y_scaler.inverse_transform(pred_scaled).ravel()
actual=target[test_idx].ravel()
pred=np.maximum(pred,0)
metrics={
 "rows_total":int(len(df)),"rows_train":int(len(train_idx)),"rows_test":int(len(test_idx)),
 "food_categories":food_categories,
 "MAE":float(mean_absolute_error(actual,pred)),
 "RMSE":float(np.sqrt(mean_squared_error(actual,pred))),
 "R2":float(r2_score(actual,pred)),
 "data_note":"150 synthetic demo records. Metrics are demonstration-only, not real-world performance."
}
model.save(MODELS/"waste_ann_150.keras")
joblib.dump({"numeric_scaler":x_scaler,"target_scaler":y_scaler,
             "numeric_columns":numeric_cols,"food_categories":food_categories},
            MODELS/"ann_150_preprocessing.joblib")
(OUT/"ann_150_metrics.json").write_text(json.dumps(metrics,indent=2))
pd.DataFrame({"actual_leftover":actual,"predicted_leftover":pred}).to_csv(OUT/"ann_150_holdout_predictions.csv",index=False)
print("ANN trained using supplied 150-row dataset.")
print(json.dumps(metrics,indent=2))
