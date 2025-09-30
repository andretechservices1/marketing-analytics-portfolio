import streamlit as st
import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

st.set_page_config(page_title="Marketing Analytics Portfolio", layout="wide")

st.title("📊 Marketing Analytics Portfolio Project")
st.write(
    "This demo showcases SQL-style analysis, A/B testing simulation, and model building."
)

# File uploader
uploaded_file = st.file_uploader("Upload a marketing dataset (CSV)", type="csv")

# Fallback sample dataset if nothing uploaded
if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)
else:
    # Small built-in dataset to avoid size issues
    sample_data = {
        "user_id": [1, 2, 3, 4, 5, 6],
        "age": [25, 32, 41, 29, 36, 30],
        "group": ["A", "B", "A", "B", "A", "B"],
        "converted": [0, 1, 0, 1, 1, 0],
    }
    df = pd.DataFrame(sample_data)
    st.info("Using built-in demo dataset (upload a CSV to use your own data).")

# Display the dataset preview
st.subheader("📄 Dataset Preview")
st.write(df.head())

# Simple group analysis
st.subheader("📊 Conversion Rate by Group")
conv_rate = df.groupby("group")["converted"].mean().reset_index()
st.bar_chart(conv_rate.set_index("group"))

# Logistic Regression model
st.subheader("🤖 Logistic Regression Model")
if "converted" in df.columns:
    X = pd.get_dummies(df.drop("converted", axis=1), drop_first=True)
    y = df["converted"]

    if len(y.unique()) > 1:
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
        model = LogisticRegression()
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        acc = accuracy_score(y_test, preds)

        st.write(f"Model Accuracy: **{acc:.2f}**")
    else:
        st.warning("Not enough variation in target column to train a model.")
else:
    st.error("Dataset must include a `converted` column.")


