import streamlit as st
import pickle
import os
import sys

# Add the src directory to path so we can import preprocess
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from src.preprocess import clean_text
from config import MODEL_SAVE_DIR

# Set up the page config
st.set_page_config(
    page_title="Sentiment Analysis App",
    page_icon="🎭",
    layout="centered"
)

# Load the model and vectorizer only once and cache it
@st.cache_resource
def load_models():
    model_path = os.path.join(MODEL_SAVE_DIR, "sentiment_model.pkl")
    vec_path = os.path.join(MODEL_SAVE_DIR, "tfidf_vectorizer.pkl")
    
    with open(model_path, 'rb') as f:
        model = pickle.load(f)
        
    with open(vec_path, 'rb') as f:
        vectorizer = pickle.load(f)
        
    return model, vectorizer

def main():
    st.title("🎭 Sentiment Analysis Pipeline App")
    st.markdown("Analyze the sentiment of any text (like a tweet). The model was trained on the **Sentiment140** dataset using **Logistic Regression**.")
    
    # Load models
    try:
        model, vectorizer = load_models()
    except Exception as e:
        st.error(f"Error loading models. Have you trained the pipeline yet? \n\n {str(e)}")
        return
        
    # User Input
    user_input = st.text_area("Enter text to analyze:", placeholder="I absolutely love this new machine learning model! It's so fast.", height=150)
    
    if st.button("Analyze Sentiment"):
        if user_input.strip() == "":
            st.warning("Please enter some text to analyze.")
        else:
            with st.spinner("Analyzing..."):
                # 1. Clean the text
                cleaned_input = clean_text(user_input)
                
                # 2. Vectorize
                vec_input = vectorizer.transform([cleaned_input])
                
                # 3. Predict
                prediction = model.predict(vec_input)[0]
                
                # Get probabilities if the model supports it
                if hasattr(model, "predict_proba"):
                    probs = model.predict_proba(vec_input)[0]
                    confidence = probs[prediction] * 100
                else:
                    confidence = 100.0
                
                st.markdown("---")
                st.subheader("Result")
                
                # Display result
                if prediction == 1:
                    st.success(f"**Positive Sentiment** 😄 (Confidence: {confidence:.2f}%)")
                else:
                    st.error(f"**Negative Sentiment** 😞 (Confidence: {confidence:.2f}%)")
                    
                with st.expander("Show preprocessed text"):
                    st.write(f"`{cleaned_input}`")

if __name__ == "__main__":
    main()
