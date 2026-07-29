import streamlit as st
import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_absolute_error
import matplotlib.pyplot as plt

st.set_page_config(page_title="Albion Regression App", page_icon="📈", layout="wide")

st.title("📈 Albion Regression App")
st.write("Upload a CSV, choose features + target, and run a linear regression model.")

uploaded_file = st.file_uploader("Upload CSV", type=["csv"])

if uploaded_file is not None:
    try:
        df = pd.read_csv(uploaded_file)
    except Exception as e:
        st.error(f"Could not read CSV: {e}")
        st.stop()

    st.subheader("Data preview")
    st.dataframe(df.head(20), use_container_width=True)

    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()

    if len(numeric_cols) < 2:
        st.warning("Need at least 2 numeric columns (features + target).")
        st.stop()

    st.subheader("Model setup")
    target_col = st.selectbox("Select target column (y)", numeric_cols)
    feature_options = [c for c in numeric_cols if c != target_col]
    feature_cols = st.multiselect(
        "Select feature columns (X)",
        feature_options,
        default=feature_options[: min(3, len(feature_options))],
    )

    if not feature_cols:
        st.info("Select at least one feature column.")
        st.stop()

    model_df = df[feature_cols + [target_col]].dropna()
    if len(model_df) < 3:
        st.warning("Not enough non-null rows after dropping missing values.")
        st.stop()

    X = model_df[feature_cols]
    y = model_df[target_col]

    model = LinearRegression()
    model.fit(X, y)
    y_pred = model.predict(X)

    r2 = r2_score(y, y_pred)
    mae = mean_absolute_error(y, y_pred)

    st.subheader("Results")
    c1, c2 = st.columns(2)
    c1.metric("R²", f"{r2:.4f}")
    c2.metric("MAE", f"{mae:.4f}")

    with st.expander("Coefficients"):
        coef_df = pd.DataFrame(
            {"feature": feature_cols, "coefficient": model.coef_}
        ).sort_values("coefficient", key=np.abs, ascending=False)
        st.dataframe(coef_df, use_container_width=True)
        st.write(f"Intercept: `{model.intercept_:.6f}`")

    st.subheader("Actual vs Predicted")
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.scatter(y, y_pred, alpha=0.7)
    min_v = min(y.min(), y_pred.min())
    max_v = max(y.max(), y_pred.max())
    ax.plot([min_v, max_v], [min_v, max_v], linestyle="--")
    ax.set_xlabel("Actual")
    ax.set_ylabel("Predicted")
    ax.set_title("Actual vs Predicted")
    st.pyplot(fig)

else:
    st.info("Upload a CSV file to begin.")
