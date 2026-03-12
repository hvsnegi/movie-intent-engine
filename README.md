# 🍿 Movie Review Intent Engine (Fine-Tuned BERT)

![Python](https://img.shields.io/badge/Python-3.12-blue?style=for-the-badge&logo=python)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)
![Hugging Face](https://img.shields.io/badge/Hugging%20Face-Transformers-F9AB00?style=for-the-badge&logo=huggingface&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)

An end-to-end Natural Language Processing (NLP) pipeline that fine-tunes a PyTorch BERT model to classify complex movie review sentiment and intent, deployed via a high-speed Streamlit web application.

## 🚀 Project Overview
Standard sentiment analysis relies on outdated lexicons and struggles with sarcasm, double negatives (e.g., "no plotholes"), and complex movie jargon. This project solves that by utilizing a **Transformer-based architecture** (`bert-base-uncased`). 

The model was fine-tuned on a heavily preprocessed subset of the IMDB 50k dataset utilizing PyTorch and GPU-hardware acceleration to understand deep semantic context.

### ✨ Key Features
* **Transformer Architecture:** Fine-tuned BERT using Hugging Face `transformers` and PyTorch.
* **Robust Data Preprocessing:** Engineered a custom Regex (`re.sub`) pipeline to scrub raw HTML tags and format artifacts from scraped web data prior to tokenization.
* **High-Performance UI:** Deployed a Streamlit frontend utilizing `@st.cache_resource` to lock the 400MB+ Transformer model in VRAM, dropping inference latency to sub-second speeds.
* **Evaluation Metrics:** Achieved high accuracy and ROC-AUC scores, validated via Scikit-Learn confusion matrices and classification reports.

---

## 📸 Application Interface

![BERT Sentiment Dashboard](demo.png)

---

## 🛠️ Tech Stack
* **Machine Learning:** PyTorch, Hugging Face Transformers, Scikit-Learn
* **Data Processing:** Pandas, Regex (`re`)
* **Visualization:** Matplotlib, Seaborn
* **Deployment:** Streamlit

---

## ⚙️ Running the Project Locally

**1. Clone the repository**
```bash
git clone [https://github.com/hvsnegi/movie-review-intent-engine.git](https://github.com/YOUR-USERNAME/movie-review-intent-engine.git)
cd movie-review-intent-engine