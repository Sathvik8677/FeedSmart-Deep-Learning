from pathlib import Path
import pandas as pd
import numpy as np
import streamlit as st
from src.data_utils import load_operations

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
MODELS = ROOT / "models"
DB = DATA / "business_records.csv"

st.set_page_config(page_title="FeedSmart AI", page_icon="🍽️", layout="wide")
st.title("🍽️ FeedSmart AI")
st.caption("Deep Learning-Based Food Demand Forecasting and Waste Reduction System")
st.info("Demo training data is synthetic. Use real business records for meaningful operational predictions.")


def get_records():
    if DB.exists():
        try:
            return pd.read_csv(DB)
        except Exception as e:
            st.error(f"Failed to load records: {e}")
            return pd.DataFrame(columns=["date", "business_id", "business_type", "food_item", "customers", "prepared_qty", "sold_qty", "leftover_qty"])
    return pd.DataFrame(columns=["date", "business_id", "business_type", "food_item", "customers", "prepared_qty", "sold_qty", "leftover_qty"])


def save(df):
    try:
        df.to_csv(DB, index=False)
    except Exception as e:
        st.error(f"Failed to save records: {e}")
        raise

records = get_records()
page=st.sidebar.radio("Navigation",["Dashboard","Daily Data Entry","Image Analysis (CNN)","Demand Forecast (LSTM)","Waste Prediction (ANN)","Manage Records","Reports"])
if page=="Dashboard":
    st.subheader("Business dashboard")
    if records.empty: st.warning("No business records yet. Upload the supplied CSV in Daily Data Entry.")
    else:
        c1,c2,c3=st.columns(3)
        c1.metric("Prepared",int(pd.to_numeric(records.prepared_qty).sum()))
        c2.metric("Sold",int(pd.to_numeric(records.sold_qty).sum()))
        c3.metric("Leftover",int(pd.to_numeric(records.leftover_qty).sum()))
        st.dataframe(records.tail(20),use_container_width=True)
elif page=="Daily Data Entry":
    st.subheader("Daily operations entry")
    with st.form("entry",clear_on_submit=True):
        date=st.date_input("Date")
        business=st.text_input("Business ID","MY_BUSINESS")
        typ=st.selectbox("Business type",["Restaurant","Cafe","Cloud Kitchen","Hotel","Catering","Institutional Cafeteria","Other"])
        food=st.text_input("Food item","Biryani")
        a,b,c,d=st.columns(4)
        customers=a.number_input("Customers",0,100000,100)
        prepared=b.number_input("Prepared",0,100000,100)
        sold=c.number_input("Sold",0,100000,75)
        leftover=d.number_input("Leftover",0,100000,25)
        submit=st.form_submit_button("Save record")
    if submit:
        if sold>prepared or leftover>prepared: st.error("Sold and leftover quantities cannot exceed prepared.")
        else:
            row={"date":str(date),"business_id":business,"business_type":typ,"food_item":food,"customers":customers,"prepared_qty":prepared,"sold_qty":sold,"leftover_qty":leftover}
            save(pd.concat([records,pd.DataFrame([row])],ignore_index=True)); st.success("Saved.")
    up=st.file_uploader("Upload daily records CSV",type=["csv"])
    if up:
        try:
            incoming=load_operations(up)
            if "business_id" not in incoming: incoming["business_id"]="MY_BUSINESS"
            if "business_type" not in incoming: incoming["business_type"]="Restaurant"
            st.dataframe(incoming.head())
            if st.button("Append uploaded records"):
                save(pd.concat([records,incoming],ignore_index=True)); st.success(f"Added {len(incoming)} records.")
        except Exception as e: st.error(str(e))
elif page == "Waste Prediction (ANN)":
    st.subheader("ANN – food-wise leftover prediction")
    st.write("This ANN is trained from the supplied 150-row CSV. Food category is included as a one-hot encoded feature.")
    model_file = MODELS / "waste_ann_150.keras"
    meta_file = MODELS / "ann_150_preprocessing.joblib"
    if not model_file.exists() or not meta_file.exists():
        st.warning("Train the ANN first: python -m src.train_ann")
    else:
        import joblib
        from src.predict_ann import predict_leftover
        try:
            meta = joblib.load(meta_file)
            cats = meta["food_categories"]
        except Exception as e:
            st.error(f"Failed to load model metadata: {e}")
            cats = []
        
        if cats:
            with st.form("annform"):
                food = st.selectbox("Food item", cats)
                customers = st.number_input("Expected customers", 0, 100000, 150)
                prepared = st.number_input("Prepared quantity", 0, 100000, 100)
                sold = st.number_input("Expected sold quantity", 0, 100000, 80)
                day = st.selectbox("Day", ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"])
                go = st.form_submit_button("Predict leftover using ANN")
            if go:
                if sold > prepared:
                    st.error("Expected sold cannot exceed prepared.")
                else:
                    try:
                        day_idx = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"].index(day)
                        r = predict_leftover(food, customers, prepared, sold, day_idx)
                        st.metric("ANN predicted leftover", f"{r['predicted_leftover']} portions")
                        st.metric("Derived waste percentage", f"{r['waste_percentage']}%")
                    except Exception as e:
                        st.error(f"Prediction failed: {e}")
elif page == "Image Analysis (CNN)":
    st.subheader("CNN image classification")
    st.warning("Generic ImageNet MobileNetV2 demo; it is not yet a custom Indian-food waste classifier.")
    up = st.file_uploader("Upload food image", type=["jpg", "jpeg", "png"])
    if up:
        from PIL import Image
        try:
            im = Image.open(up).convert("RGB")
            st.image(im, width=400)
            if st.button("Analyze image with CNN"):
                from src.cnn_classifier import classify_image
                with st.spinner("Loading/running CNN; first run downloads pretrained weights."):
                    try:
                        res = classify_image(im)
                        df_res = pd.DataFrame(res)
                        df_res["confidence"] = (100 * df_res["confidence"]).round(2).astype(str) + "%"
                        st.dataframe(df_res)
                    except Exception as e:
                        st.error(f"Classification failed: {e}")
        except Exception as e:
            st.error(f"Failed to load image: {e}")
elif page == "Demand Forecast (LSTM)":
    st.subheader("7-day demand forecast")
    model_path = MODELS / "demand_lstm.keras"
    scalers_path = MODELS / "lstm_scalers.joblib"
    
    if not model_path.exists() or not scalers_path.exists():
        st.warning("Train LSTM first: python -m src.train_lstm")
    elif records.empty:
        st.warning("Upload records or enter data first.")
    else:
        food_items = sorted(records.food_item.dropna().unique())
        if not food_items:
            st.warning("No food items found in records.")
        else:
            food = st.selectbox("Food item", food_items)
            hist = records[records.food_item == food].copy()
            hist["date"] = pd.to_datetime(hist["date"], format="mixed", errors="coerce")
            hist = hist.dropna(subset=["date"]).sort_values("date")
            
            if len(hist) < 21:
                st.warning(f"Need at least 21 records for '{food}'; currently {len(hist)}.")
            else:
                try:
                    import joblib
                    import tensorflow as tf
                    
                    model = tf.keras.models.load_model(model_path)
                    scalers = joblib.load(scalers_path)
                    
                    if food not in scalers:
                        st.error(f"No scaler found for food item: {food}")
                    else:
                        vals = hist[["sold_qty", "customers"]].copy()
                        vals["day_of_week"] = hist.date.dt.dayofweek
                        vals["is_weekend"] = (vals.day_of_week >= 4).astype(int)
                        
                        sc = scalers[food]
                        feature_cols = ["sold_qty", "customers", "day_of_week", "is_weekend"]
                        seq = sc.transform(vals[feature_cols].tail(21).to_numpy("float32"))
                        
                        preds = []
                        median_customers = float(np.median(vals.customers))
                        
                        for i in range(7):
                            p = float(model.predict(seq[None, ...], verbose=0)[0, 0])
                            next_day = (hist.date.max().dayofweek + i + 1) % 7
                            nxt = sc.inverse_transform([[p, median_customers, next_day, int(next_day >= 4)]])[0, 0]
                            nxt = max(0, nxt)
                            preds.append(round(nxt))
                            new = sc.transform([[nxt, median_customers, next_day, int(next_day >= 4)]])[0]
                            seq = np.vstack([seq[1:], new])
                        
                        future = pd.date_range(hist.date.max() + pd.Timedelta(days=1), periods=7)
                        result = pd.DataFrame({"date": future.date, "predicted_demand": preds})
                        st.dataframe(result)
                        st.line_chart(result.set_index("date"))
                except Exception as e:
                    st.error(f"Forecast failed: {e}")
elif page=="Manage Records":
    st.subheader("Manage records – edit or delete")
    if records.empty: st.info("No records.")
    else:
        st.dataframe(records,use_container_width=True)
        idx=st.number_input("Row index",0,len(records)-1,0)
        row=records.iloc[int(idx)]
        with st.form("edit"):
            food=st.text_input("Food item",str(row.food_item))
            customers=st.number_input("Customers",0,100000,int(row.customers))
            prepared=st.number_input("Prepared",0,100000,int(row.prepared_qty))
            sold=st.number_input("Sold",0,100000,int(row.sold_qty))
            left=st.number_input("Leftover",0,100000,int(row.leftover_qty))
            update=st.form_submit_button("Update")
        if update and sold<=prepared and left<=prepared:
            records.loc[int(idx),["food_item","customers","prepared_qty","sold_qty","leftover_qty"]]=[food,customers,prepared,sold,left]
            save(records); st.success("Updated.")
        if st.button("Delete selected row"):
            save(records.drop(records.index[int(idx)]).reset_index(drop=True)); st.success("Deleted.")
elif page=="Reports":
    st.subheader("Training and optimizer reports")
    for f in [ROOT/"outputs/ann_150_metrics.json",ROOT/"outputs/ann_optimizer_comparison_150.csv"]:
        if f.exists():
            st.write(f.name)
            st.write(pd.read_json(f) if f.suffix==".json" else pd.read_csv(f))
    if not records.empty: st.download_button("Download business records",records.to_csv(index=False),file_name="feedsmart_records.csv")
