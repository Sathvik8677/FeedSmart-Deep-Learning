from pathlib import Path
import numpy as np, joblib, tensorflow as tf
ROOT=Path(__file__).resolve().parents[1]
def predict_leftover(food_item, customers, prepared_qty, sold_qty, day_of_week):
    model=tf.keras.models.load_model(ROOT/"models/waste_ann_150.keras")
    meta=joblib.load(ROOT/"models/ann_150_preprocessing.joblib")
    categories=meta["food_categories"]
    if food_item not in categories:
        raise ValueError(f"Unknown food item. Model knows: {', '.join(categories)}")
    is_weekend=int(day_of_week>=4)
    row=np.array([[customers,prepared_qty,sold_qty,day_of_week,is_weekend]],dtype=np.float32)
    scaled=meta["numeric_scaler"].transform(row).astype(np.float32)
    onehot=np.zeros((1,len(categories)),dtype=np.float32)
    onehot[0,categories.index(food_item)]=1
    X=np.concatenate([scaled,onehot],axis=1)
    y=float(meta["target_scaler"].inverse_transform(model.predict(X,verbose=0))[0,0])
    y=max(0.0,min(float(prepared_qty),y))
    pct=100*y/prepared_qty if prepared_qty else 0.0
    return {"predicted_leftover":round(y,2),"waste_percentage":round(pct,2)}
