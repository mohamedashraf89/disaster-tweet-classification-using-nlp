import streamlit as st
import pickle
import re
import pandas as pd

st.set_page_config(
    page_title="Disaster Tweet Classifier", page_icon="🚨", layout="wide"
)


# Define the exact text cleaning function used during training
def clean_text(text):
    text = text.lower()  # lowercase
    text = re.sub(r"http\S+|www\S+|https\S+", "", text)  # remove URLs
    text = re.sub(r"@\w+", "", text)  # remove mentions
    text = re.sub(r"#", "", text)  # remove hashtag symbol
    text = re.sub(r"[^a-zA-Z\s]", "", text)  # remove punctuation & numbers
    text = re.sub(r"\s+", " ", text).strip()  # remove extra spaces
    return text


# Load the saved model and vectorizer
@st.cache_resource
def load_models():
    with open("improved_model.pkl", "rb") as f:
        model = pickle.load(f)
    with open("improved_vectorizer.pkl", "rb") as f:
        vectorizer = pickle.load(f)
    return model, vectorizer


try:
    model, vectorizer = load_models()
except FileNotFoundError:
    st.error(
        "Model files not found! Please run the Jupyter notebook fully to generate `improved_model.pkl` and `improved_vectorizer.pkl`."
    )
    st.stop()

# --- UI Layout ---

# Sidebar
st.sidebar.header("⚙️ Options")
st.sidebar.write("Customize your analysis output:")
show_cleaned = st.sidebar.checkbox("Show Cleaned Text", value=True)
show_probs = st.sidebar.checkbox("Show Prediction Probabilities", value=True)
show_stats = st.sidebar.checkbox("Show Tweet Statistics", value=True)

st.sidebar.markdown("---")
st.sidebar.info(
    "This model uses **Logistic Regression** and **TF-IDF with N-grams** to classify disaster tweets."
)

# Main Area
st.title("🚨 Disaster Tweet Classifier")
st.markdown(
    "Enter a tweet below to predict whether it is about a **real disaster** or not."
)

# Pre-defined examples
examples = [
    "",
    "Just witnessed a huge earthquake in the city center. Buildings are collapsing! #earthquake #disaster",
    "I love the new action movie, the explosions and special effects were the bomb! 💣",
    "Forest fire spreading rapidly near the hills. Evacuation orders are in place. Stay safe everyone.",
    "Had a great time at the beach today, the sunset was literally on fire! 🔥",
]

selected_example = st.selectbox("Or choose an example tweet:", examples)

# Use selected example or blank for text area
user_input = st.text_area(
    "Enter a tweet to classify:", value=selected_example, height=120
)

if st.button("Classify Tweet", type="primary"):
    if not user_input.strip():
        st.warning("Please enter some text to analyze.")
    else:
        with st.spinner("Analyzing tweet..."):
            # Preprocess and prepare for inference
            cleaned_text = clean_text(user_input)
            vectorized_text = vectorizer.transform([cleaned_text])

            # Predict class and probabilities
            prediction = model.predict(vectorized_text)[0]
            probabilities = model.predict_proba(vectorized_text)[0]

            st.markdown("---")

            # Output Results in Columns
            col1, col2 = st.columns([1, 1])

            with col1:
                st.subheader("Classification Result")
                if prediction == 1:
                    st.error("⚠️ **Prediction: REAL DISASTER**")
                else:
                    st.success("✅ **Prediction: NON-DISASTER**")

                if show_probs:
                    st.write("### Confidence Score")
                    # Create a dataframe for the bar chart
                    prob_df = pd.DataFrame(
                        {
                            "Class": ["Non-Disaster", "Disaster"],
                            "Probability": [probabilities[0], probabilities[1]],
                        }
                    )
                    prob_df.set_index("Class", inplace=True)
                    st.bar_chart(prob_df, height=200)

            with col2:
                st.subheader("Text Analysis")
                if show_cleaned:
                    st.info(f"**Cleaned Text:**\n\n{cleaned_text}")

                if show_stats:
                    word_count = len(user_input.split())
                    char_count = len(user_input)
                    col_a, col_b = st.columns(2)
                    col_a.metric("Word Count", word_count)
                    col_b.metric("Character Count", char_count)
