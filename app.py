import streamlit as st
import pandas as pd
import altair as alt
import matplotlib.pyplot as plt
import re
import requests

# 讓頁面變寬（最大寬度 layout="wide"）
# -------------------------------------------------
st.set_page_config(
    page_title="Spam Classifier Dashboard",
    layout="wide"
)

# -------------------------------------------------
# 自訂 CSS：增加中央內容區最大寬度
# -------------------------------------------------
st.markdown(
    """
    <style>
        /* 調整主內容區域的最大寬度 */
        .main .block-container {
            max-width: 1600px;   /* 越大越寬，你可以改成 1800 或 2000 */
            padding-left: 3rem;
            padding-right: 3rem;
        }
    </style>
    """,
    unsafe_allow_html=True
)

# Sidebar
with st.sidebar:
    st.header("Inputs")

    # Step 1: 讓使用者選擇 CSV
    dataset_path = st.selectbox(
        "Dataset CSV",
        ["data/sms_spam_no_header.csv"],
        index=0
    )

    # Step 2: 嘗試讀取 CSV
    df = None
    try:
        df = pd.read_csv(dataset_path)
        st.success(f"Loaded dataset: {dataset_path}")
    except Exception as e:
        st.error(f"Failed to load dataset: {e}")

    # Step 3: 如果資料讀取成功，取欄位名稱
    if df is not None:
        cols = df.columns.tolist()
    else:
        cols = []

    # Step 4: 動態選項 — 自動列出所有欄位
    label_col = st.selectbox(
        "Label column",
        cols,
        index=0 if len(cols) > 0 else None,
        key="label_col"
    )

    text_col = st.selectbox(
        "Text column",
        cols,
        index=1 if len(cols) > 1 else None,
        key="text_col"
    )

    # 其他參數保持不變
    model_dir = st.text_input("Models dir", value="models")

    test_size = st.slider("Test size", 0.1, 0.5, 0.35)

    seed = st.number_input("Seed", value=44, step=1)

    threshold = st.slider("Decision threshold", 0.0, 1.0, 0.5)

API_URL = "http://localhost:8000/predict"

st.title("Spam/Ham Classifier — Phase 4 Visualizations")
st.write("Interactive dashboard for data distribution, token patterns, and model performance")
# ⬇ Data Overview Section
st.header("Data Overview")

if df is not None:

    col1, col2 = st.columns([2, 1])

    # =============================
    # 1️⃣ CLASS DISTRIBUTION CHART
    # =============================
    with col1:
        st.subheader("Class distribution")

        if label_col in df.columns:
            class_counts = df[label_col].value_counts().reset_index()
            class_counts.columns = ["label", "count"]

            chart = (
                alt.Chart(class_counts)
                .mark_bar()
                .encode(
                    x="label:N",
                    y="count:Q",
                    tooltip=["label", "count"]
                )
                .properties(height=300)
            )
            st.altair_chart(chart, use_container_width=True)
        else:
            st.warning("Label column not found in dataset.")

    # =============================
    # 2️⃣ TOKEN REPLACEMENT COUNTS
    # =============================
    with col2:
        st.subheader("Token replacements in cleaned text (approximate)")

        if text_col in df.columns:
            text_series = df[text_col].astype(str)

            token_patterns = {
                "<URL>": r"<URL>",
                "<EMAIL>": r"<EMAIL>",
                "<PHONE>": r"<PHONE>",
                "<NUM>": r"<NUM>"
            }

            token_counts = {
                token: text_series.str.contains(pattern, regex=True).sum()
                for token, pattern in token_patterns.items()
            }

            token_df = pd.DataFrame(
                {"token": list(token_counts.keys()),
                 "count": list(token_counts.values())}
            )

            st.table(token_df)
        else:
            st.warning("Text column not found in dataset.")

# ==========================================================
# 📌 Top Tokens by Class (auto-update and stable)
# ==========================================================
st.subheader("Top Tokens by Class")
st.caption("Automatically updates when Label column or Text column changes.")

top_n = st.slider("Top-N tokens", 5, 30, 20)

# 確保欄位存在
if label_col in df.columns and text_col in df.columns:

    # 重新清理 df，避免殘留舊欄位
    df = df.copy()

    # 保護：確保所有資料轉成字串，不會故障
    df["_clean_text"] = df[text_col].astype(str).fillna("")

    # Tokenize（不會因非字串或空值而崩潰）
    df["_tokens"] = df["_clean_text"].apply(lambda x: x.lower().split())

    # 取得所有分類（不限定 ham/spam）
    unique_labels = sorted(df[label_col].unique())

    # 動態決定欄位數
    cols = st.columns(len(unique_labels))

    for idx, lbl in enumerate(unique_labels):
        with cols[idx]:
            st.write(f"### Class: {lbl}")
            subset = df[df[label_col] == lbl]

            # 若某個分類沒有資料，避免報錯
            if subset.empty:
                st.write("⚠ No samples for this class.")
                continue

            # 收集 tokens
            all_tokens = [tok for row in subset["_tokens"] for tok in row]

            if len(all_tokens) == 0:
                st.write("⚠ No tokens found for this class.")
                continue

            freq = pd.Series(all_tokens).value_counts().head(top_n)

            # Plot chart
            fig, ax = plt.subplots(figsize=(8, 5))
            freq.sort_values().plot(kind="barh", ax=ax)
            ax.set_xlabel("frequency")
            ax.set_ylabel("token")
            st.pyplot(fig)

else:
    st.warning("❗ Selected Label or Text column does not exist in the dataset.")


st.title("📧 Email Spam Classifier")
st.write("輸入一段訊息，並透過 API 分析是否為垃圾郵件。")

text = st.text_area("輸入訊息內容：")

if st.button("Predict"):
    if text.strip():
        response = requests.post(API_URL, json={"text": text})
        if response.status_code == 200:
            label = response.json()["label"]
            if label == "spam":
                st.error("🚫 這是一封垃圾郵件！")
            else:
                st.success("✅ 這是一封正常郵件。")
        else:
            st.warning(f"API 錯誤: {response.status_code}")
