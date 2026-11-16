"""Compare SGD, Adam, RMSprop and Adagrad using the same 150-row ANN dataset."""
from pathlib import Path
import numpy as np, pandas as pd, tensorflow as tf
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error
from src.data_utils import load_operations
ROOT=Path(__file__).resolve().parents[1]
df=load_operations(ROOT/"data/FeedSmart_AI_150_Demo_Records.csv")
cats=sorted(df.food_item.unique())
onehot=np.eye(len(cats),dtype=np.float32)[pd.Categorical(df.food_item,categories=cats).codes]
num=StandardScaler().fit_transform(df[["customers","prepared_qty","sold_qty","day_of_week","is_weekend"]]).astype("float32")
X=np.concatenate([num,onehot],axis=1)
y=df.leftover_qty.to_numpy("float32")
tr,te=train_test_split(np.arange(len(df)),test_size=.2,random_state=42)
results=[]
for name,opt in [("SGD",tf.keras.optimizers.SGD(.01)),("Adam",tf.keras.optimizers.Adam(.001)),
                 ("RMSprop",tf.keras.optimizers.RMSprop(.001)),("Adagrad",tf.keras.optimizers.Adagrad(.01))]:
    tf.keras.utils.set_random_seed(42)
    m=tf.keras.Sequential([tf.keras.layers.Input((X.shape[1],)),tf.keras.layers.Dense(32,activation="relu"),tf.keras.layers.Dense(16,activation="relu"),tf.keras.layers.Dense(1)])
    m.compile(optimizer=opt,loss="mse")
    m.fit(X[tr],y[tr],epochs=60,batch_size=16,verbose=0)
    p=np.maximum(0,m.predict(X[te],verbose=0).ravel())
    results.append({"optimizer":name,"MAE":mean_absolute_error(y[te],p),"RMSE":np.sqrt(mean_squared_error(y[te],p))})
out=pd.DataFrame(results).sort_values("RMSE")
out.to_csv(ROOT/"outputs/ann_optimizer_comparison_150.csv",index=False)
print(out.to_string(index=False))
