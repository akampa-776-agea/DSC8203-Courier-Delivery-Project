
import streamlit as st
import joblib
import pandas as pd
import re
from pathlib import Path

from nltk.corpus import stopwords
from nltk.stem import RSLPStemmer

import nltk
import os

# Set a writable directory for NLTK resources
nltk_data_path = "/tmp/nltk_data"
os.makedirs(nltk_data_path, exist_ok=True)

nltk.data.path.append(nltk_data_path)

# Download Portuguese stopwords if missing
try:
    nltk.data.find("corpora/stopwords")
except LookupError:
    nltk.download(
        "stopwords",
        download_dir=nltk_data_path,
        quiet=True
    )

# 1. PAGE CONFIGURATION

st.set_page_config(
    page_title="Courier Delivery and Customer Experience",
    page_icon="📦",
    layout="wide"
)

st.title("📦 Courier Delivery and Customer Experience")
st.caption("Experimental data science decision-support application")


# 2. LOAD SAVED MODELS

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = BASE_DIR / "models"


@st.cache_resource
def load_models():

    ml_models = joblib.load(
        MODEL_DIR / "B38625_B38634_ML_model.pkl"
    )

    sentiment_artifact = joblib.load(
        MODEL_DIR / "sentiment_analysis_model.pkl"
    )

    return ml_models, sentiment_artifact


try:
    ml_models, sentiment_artifact = load_models()

    delivery_model = ml_models["gradient_boosting"]
    sentiment_model = sentiment_artifact["model"]
    vectorizer = sentiment_artifact["vectorizer"]

except Exception as error:
    st.error(f"Unable to load model files: {error}")
    st.stop()


# 3. PORTUGUESE TEXT PREPROCESSING

@st.cache_resource
def load_nlp_resources():

    portuguese_stopwords = set(
        stopwords.words("portuguese")
    )

    # Preserve negation words because they affect sentiment.
    negation_words = {
        "não", "nao", "nunca", "jamais", "nem"
    }

    portuguese_stopwords -= negation_words

    stemmer = RSLPStemmer()

    return portuguese_stopwords, stemmer


def clean_portuguese_text(text):

    stop_words, stemmer = load_nlp_resources()

    text = str(text).lower()

    text = re.sub(r"<.*?>", " ", text)
    text = re.sub(r"http\S+|www\S+", " ", text)

    text = re.sub(
        r"[^a-záàâãéêíóôõúüç\s]",
        " ",
        text
    )

    text = re.sub(r"\s+", " ", text).strip()

    tokens = text.split()

    tokens = [
        word for word in tokens
        if word not in stop_words and len(word) > 1
    ]

    tokens = [
        stemmer.stem(word) for word in tokens
    ]

    return " ".join(tokens)


# 4. APPLICATION TABS

delivery_tab, sentiment_tab = st.tabs([
    "🚚 Delivery Delay Assessment",
    "💬 Customer Sentiment Analysis"
])


# 5. DELIVERY DELAY ASSESSMENT

with delivery_tab:

    st.subheader("Delivery Delay Assessment")

    st.warning(
        "Experimental prediction only: final holdout testing "
        "showed weak predictive performance. Do not use this "
        "prediction as the sole basis for operational decisions."
    )

    st.write(
        "Enter order characteristics to obtain an experimental "
        "delivery-delay assessment."
    )

    with st.form("delivery_form"):

        col1, col2 = st.columns(2)

        with col1:

            purchase_year = st.selectbox(
                "Purchase year",
                [2016, 2017, 2018],
                index=2
            )

            purchase_month = st.selectbox(
                "Purchase month",
                list(range(1, 13)),
                index=0
            )

            item_count = st.number_input(
                "Number of items",
                min_value=1,
                max_value=100,
                value=1
            )

            total_price = st.number_input(
                "Total order price (BRL)",
                min_value=0.0,
                value=100.0
            )

        with col2:

            total_freight = st.number_input(
                "Total freight charge (BRL)",
                min_value=0.0,
                value=20.0
            )

            unique_products = st.number_input(
                "Number of unique products",
                min_value=1,
                max_value=100,
                value=1
            )

            unique_sellers = st.number_input(
                "Number of unique sellers",
                min_value=1,
                max_value=100,
                value=1
            )

        submitted = st.form_submit_button(
            "Assess Delivery Delay",
            use_container_width=True
        )

    if submitted:

        input_data = pd.DataFrame([{
            "purchase_year": purchase_year,
            "purchase_month": purchase_month,
            "item_count": item_count,
            "total_price": total_price,
            "total_freight": total_freight,
            "unique_products": unique_products,
            "unique_sellers": unique_sellers
        }])

        try:

            probability = delivery_model.predict_proba(
                input_data
            )[0, 1]

            threshold = 0.55

            prediction = int(probability >= threshold)

            st.subheader("Assessment Result")

            st.metric(
                "Estimated delay probability",
                f"{probability:.1%}"
            )

            # ------------------------------------------------
            # OPERATIONAL RECOMMENDATION PANEL
            # ------------------------------------------------

            st.subheader("Operational Recommendation")

            if prediction == 1:

                st.error(
                    "Experimental assessment: "
                    "Potential delivery delay"
                )

                st.markdown("""
                **Recommended actions for the Operations Manager:**

                1. Verify the order's fulfilment and dispatch status.
                2. Contact the responsible seller or courier partner.
                3. Monitor shipment progress and investigate any delays.
                4. Consider proactive customer communication where necessary.
                """)

            else:

                st.success(
                    "Experimental assessment: Delay not flagged"
                )

                st.markdown("""
                **Recommended actions for the Operations Manager:**

                1. Continue routine order and shipment monitoring.
                2. Confirm that fulfilment and dispatch are progressing normally.
                3. Monitor carrier updates until delivery is completed.
                4. Maintain normal customer communication.
                """)

            st.info(
                "**Important model limitation:** This is an experimental "
                "prediction based on Brazilian e-commerce data. Final "
                "holdout testing showed weak predictive performance. "
                "Operational decisions should rely on verified shipment "
                "information and human judgement, not this prediction alone."
            )

        except Exception as error:

            st.error(
                f"Unable to generate delivery assessment: {error}"
            )



# 6. CUSTOMER SENTIMENT ANALYSIS

with sentiment_tab:

    st.subheader("Customer Sentiment Analysis")

    st.write(
        "Enter a customer review in Portuguese to estimate "
        "its sentiment."
    )

    review_text = st.text_area(
        "Customer review",
        placeholder="Enter your review in Portuguese..."
    )

    st.caption(
        "ⓘ Language note: Please enter your review in Portuguese. "
        "This model was trained on Brazilian e-commerce reviews "
        "and does not currently support English or Ugandan local languages."
    )

    if st.button(
        "Analyse Customer Sentiment",
        use_container_width=True
    ):

        if not review_text.strip():

            st.warning("Please enter a customer review.")

        else:

            try:

                cleaned_review = clean_portuguese_text(
                    review_text
                )

                if not cleaned_review:

                    st.warning(
                        "The review contains no usable text after cleaning."
                    )

                else:

                    review_vector = vectorizer.transform(
                        [cleaned_review]
                    )

                    prediction = sentiment_model.predict(
                        review_vector
                    )[0]

                    probabilities = sentiment_model.predict_proba(
                        review_vector
                    )[0]

                    st.subheader("Sentiment Result")

                    if prediction == "Positive":

                        st.success(
                            f"Predicted sentiment: {prediction}"
                        )

                    elif prediction == "Negative":

                        st.error(
                            f"Predicted sentiment: {prediction}"
                        )

                    else:

                        st.info(
                            f"Predicted sentiment: {prediction}"
                        )

                    probability_table = pd.DataFrame({
                        "Sentiment": sentiment_model.classes_,
                        "Probability": probabilities
                    })

                    st.write("Sentiment probabilities")

                    st.dataframe(
                        probability_table.style.format({
                            "Probability": "{:.2%}"
                        }),
                        use_container_width=True,
                        hide_index=True
                    )

                    st.caption(
                        "Sentiment predictions are estimates from a model "
                        "trained on Portuguese Brazilian e-commerce reviews."
                    )

            except Exception as error:

                st.error(
                    f"Unable to analyse customer sentiment: {error}"
                )



# 7. FOOTER

st.divider()

st.caption(
    "DSC8203 Data Science Lifecycle | Advent 2026 | "
    "Experimental academic project"
)
