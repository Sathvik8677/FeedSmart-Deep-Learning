# FeedSmart — Deep Learning Project

FeedSmart is a small food-operations demo for restaurants and institutional kitchens. It brings daily meal records into one place and explores how machine learning can support demand planning and leftover tracking.

The project includes a Streamlit interface and three model demonstrations: an LSTM for demand forecasting, an ANN for leftover prediction, and an image-classification example using MobileNetV2.

## What is included

- `app.py` — Streamlit application.
- `src/train_lstm.py` — trains the LSTM demand model.
- `src/train_ann.py` — trains the ANN using the 150-row demo dataset.
- `src/predict_ann.py` — loads the trained ANN and predicts leftover quantity.
- `src/cnn_classifier.py` — runs image classification with pretrained MobileNetV2.
- `src/optimizer_comparison_ann.py` — compares four optimizers for the ANN.
- `src/data_utils.py` — checks and prepares operational records.
- `data/` — sample CSV files and four food/leftover photos for trying the interface.

## Run it locally

Use Python 3.10–3.12 in a terminal. From the project folder:

```bash
python -m venv .venv
```

On Windows:

```powershell
.venv\Scripts\activate
```

On macOS/Linux:

```bash
source .venv/bin/activate
```

Install the packages:

```bash
pip install -r requirements.txt
```

Train the models:

```bash
python -m src.train_ann
python -m src.train_lstm
```

Start the application:

```bash
streamlit run app.py
```

Then open the local address shown in the terminal by Streamlit.

The first CNN image analysis may need an internet connection to download MobileNetV2's pretrained weights.

## A note about the data and models

The included CSV files are demonstration data, not records collected from a live restaurant or institution.

- `FeedSmart_AI_150_Demo_Records.csv` contains 150 sample records and is used by the ANN training script.
- `sample_daily_operations.csv` contains 1,825 sample food-item/day records and is used by the LSTM training script.
- The ANN estimates leftover quantity from the entered operational values. Its results should be treated as a demonstration until it is tested with real kitchen data.
- The CNN currently uses ImageNet-pretrained MobileNetV2. It is a general image-classification demo, not a model trained specifically to identify Indian dishes or measure food waste. The four photos in `data/images/leftover_samples/` are examples to upload in the app; they are not a labelled training set.

For a real deployment, collect reliable records from the kitchen, label food images consistently, and evaluate the models on data that was not used during training.

## CSV fields

The operational CSV files use fields such as `date`, `food_item`, `customers`, `prepared_qty`, `sold_qty`, and `leftover_qty`. Quantities are recorded as counts/portions in the supplied examples.

## Project author

**Bheemarapu Sathvik**  
23STUCHH010733 · Section B

---

This repository is an academic project demonstration. Predictions are estimates and should not be used as the sole basis for kitchen purchasing or food-safety decisions.
