import streamlit as st
import torch
import re
from transformers import BertTokenizer, BertForSequenceClassification

# --- 1. Setup & Config ---
st.set_page_config(page_title="BERT Movie AI", page_icon="🍿", layout="centered")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# --- 2. Data Preprocessing Pipeline ---
def clean_text(text):
    """Cleans raw IMDB reviews by removing HTML tags and extra whitespace."""
    text = re.sub(r'<[^>]+>', ' ', text)
    text = re.sub(r'\s+', ' ', text)
    return text.strip()

# --- 3. Model Loading (Cached for Performance) ---
@st.cache_resource
def load_model():
    # This points to the folder where you save your model from the notebook
    MODEL_PATH = "./saved_bert_model" 
    
    try:
        tokenizer = BertTokenizer.from_pretrained(MODEL_PATH)
        model = BertForSequenceClassification.from_pretrained(MODEL_PATH)
        model.to(device)
        model.eval() # Set model to evaluation mode
        return tokenizer, model
    except Exception as e:
        return None, None

tokenizer, model = load_model()

# --- 4. User Interface ---
st.title("🍿 Custom BERT Sentiment Engine")
st.markdown("Powered by a fine-tuned PyTorch BERT model to analyze complex movie review sentiment.")

user_review = st.text_area("Enter a movie review to analyze:", height=150, placeholder="Type your review here...")

if st.button("Analyze Sentiment", type="primary"):
    if not model:
        st.error("⚠️ Model files not found! Please ensure your trained model is saved in the './saved_bert_model' directory.")
    elif user_review:
        with st.spinner("Running PyTorch inference..."):
            # Clean the input text
            cleaned_review = clean_text(user_review)
            
            # Tokenize exactly like the training loop
            encoding = tokenizer(
                cleaned_review,
                max_length=256,
                padding='max_length',
                truncation=True,
                return_tensors='pt'
            )
            
            input_ids = encoding['input_ids'].to(device)
            attention_mask = encoding['attention_mask'].to(device)
            
            # Forward pass through the neural network
            with torch.no_grad():
                outputs = model(input_ids=input_ids, attention_mask=attention_mask)
                probs = torch.softmax(outputs.logits, dim=1)
                pred = torch.argmax(probs, dim=1).item()
                conf = probs[0][pred].item()
            
            # Dashboard Results
            st.divider()
            col1, col2 = st.columns(2)
            
            with col1:
                if pred == 1:
                    st.success("Verdict: **POSITIVE**")
                else:
                    st.error("Verdict: **NEGATIVE**")
            
            with col2:
                st.info(f"Model Confidence: **{conf * 100:.2f}%**")
    else:
        st.warning("Please enter a review first.")