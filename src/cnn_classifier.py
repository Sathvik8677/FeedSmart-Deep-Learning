"""Generic pretrained MobileNetV2 image classification demo.
Fine-tune on a labelled food dataset before claiming food-specific performance.
"""
import numpy as np, tensorflow as tf
from PIL import Image
_model=None
def classify_image(image, top_k=5):
    global _model
    if _model is None: _model=tf.keras.applications.MobileNetV2(weights="imagenet")
    im=image.convert("RGB") if isinstance(image,Image.Image) else Image.open(image).convert("RGB")
    arr=np.asarray(im.resize((224,224)),dtype=np.float32)
    arr=tf.keras.applications.mobilenet_v2.preprocess_input(arr)
    pred=_model.predict(arr[None,...],verbose=0)
    return [{"label":label.replace("_"," "),"confidence":float(score)}
            for _,label,score in tf.keras.applications.mobilenet_v2.decode_predictions(pred,top=top_k)[0]]
