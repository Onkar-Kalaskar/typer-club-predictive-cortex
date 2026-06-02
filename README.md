# 🧠 Typer's Club: Predictive Typing Cortex

<img width="807" height="450" alt="image" src="https://github.com/user-attachments/assets/e99a503b-08c3-4290-a170-72773495d985" />


<div align="center">

[![Python](https://img.shields.io/badge/Python-3.9%2B-blue?logo=python)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.10-orange?logo=tensorflow)](https://www.tensorflow.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.20-red?logo=streamlit)](https://streamlit.io/)
[![License](https://img.shields.io/badge/License-MIT-green)](LICENSE)
[![Status](https://img.shields.io/badge/Status-Completed-brightgreen)]()

**A Deep Learning Powered Next-Word Prediction System using LSTM Neural Networks**

</div>

---

## 📑 Table of Contents

- [Chapter 1: System Architecture & Overview](#chapter-1-system-architecture--overview)
- [Chapter 2: Data Pipeline & Preprocessing](#chapter-2-data-pipeline--preprocessing)

---

# Chapter 1: System Architecture & Overview

## 🎯 Problem Statement & Objective

**Typer's Club: Predictive Typing Cortex** addresses the challenge of building a lightweight, transparent, locally-deployable predictive typing system that learns sequential language patterns using custom-trained LSTM models while maintaining low-latency inference suitable for real-time typing assistance.

**Core Objective:** Train a neural network on a curated text corpus to predict the most probable next word given an input sequence of *n* preceding words, and deploy it as an interactive web application with sub-second response time.
<img width="807" height="450" alt="image" src="https://github.com/user-attachments/assets/743a07b9-fdb7-44bc-b7f2-7c2b1ed0ff41" />
<img width="807" height="450" alt="image" src="https://github.com/user-attachments/assets/8cb5b545-0efd-48e6-94e0-f9690aa4ab78" />


## 🏗️ Enterprise System Architecture

<img width="807" height="450" alt="image" src="https://github.com/user-attachments/assets/36d546a9-4721-4ffd-8c4f-7ccda59208a9" />

<p align="center"><em>Figure 1.1: Enterprise-grade system architecture showing real-time data flow from user input through API gateway, model inference engine with LSTM, caching layer, and database integration with latency optimization.</em></p>

The system operates through a sophisticated multi-layer architecture:

1. **User Interface Layer:** Streamlit web application providing real-time interaction
2. **API Gateway:** FastAPI backend handling request routing and validation
3. **Model Inference Engine:** Optimized LSTM model with ONNX runtime for sub-20ms predictions
4. **Caching Layer:** Redis-based cache for frequent predictions
5. **Data Persistence:** SQLite database for user preferences and model metadata

## 🔄 End-to-End ML Pipeline

<img width="807" height="450" alt="image" src="https://github.com/user-attachments/assets/f5f33aa8-7646-4033-9322-49abe3c2a3bc" />

<p align="center"><em>Figure 1.2: Complete machine learning pipeline showing data ingestion, preprocessing, tokenization, sequence generation, GPU-accelerated training, evaluation metrics computation, and production deployment workflow.</em></p>

The pipeline follows a structured 7-stage process:

| **Stage** | **Process** | **Technology** | **Output** |
|-----------|-------------|----------------|------------|
| 1 | Data Collection | Web scraping, APIs | Raw text corpus (~50K sentences) |
| 2 | Preprocessing | Regex, NLTK | Cleaned, normalized text |
| 3 | Tokenization | Keras Tokenizer | Integer-encoded sequences |
| 4 | Sequence Generation | Sliding window | (X, y) training pairs |
| 5 | Model Training | TensorFlow/Keras | Trained LSTM weights |
| 6 | Evaluation | Custom metrics | Performance reports |
| 7 | Deployment | Streamlit | Live web application |

<img width="807" height="450" alt="image" src="https://github.com/user-attachments/assets/0aebf7e9-eb97-4c6e-a335-a5c3303a708c" />
<img width="807" height="450" alt="image" src="https://github.com/user-attachments/assets/082957ad-b4ee-445f-a013-546f80cf2446" />


## 📊 Dataset Characteristics

| **Attribute** | **Value** | **Rationale** |
|---------------|-----------|---------------|
| **Total Sentences** | ~50,000+ | Sufficient for pattern learning |
| **Vocabulary Size** | ~8,000–12,000 | Balanced coverage vs. sparsity |
| **Avg. Sentence Length** | 8–15 words | Optimal for LSTM context window |
| **Language** | English | General-purpose applicability |
| **Domain Coverage** | Multi-domain | Prevents overfitting to specific topics |

---

# Chapter 2: Data Pipeline & Preprocessing

## 🧹 Data Preprocessing Pipeline

<img width="807" height="450" alt="image" src="https://github.com/user-attachments/assets/8492829c-9175-4ea5-bd6f-b3a1442addb8" />

<p align="center"><em>Figure 2.1: Scientific data preprocessing pipeline showing raw text input, regex-based cleaning, tokenization with vocabulary building, frequency analysis, sequence padding, and train-test split with mathematical transformations.</em></p>

### Stage 1: Text Cleaning & Normalization

python
import re
import nltk
from nltk.corpus import stopwords

def clean_text(text):
    """Multi-stage text cleaning pipeline"""
    # Lowercase normalization
    text = text.lower()
    
    # Remove special characters and punctuation
    text = re.sub(r'[^a-z\s]', '', text)
    
    # Normalize whitespace
    text = re.sub(r'\s+', ' ', text).strip()
    
    # Remove stopwords (optional, depends on use case)
    # tokens = text.split()
    # tokens = [w for w in tokens if w not in stopwords.words('english')]
    # text = ' '.join(tokens)
    
    return text
📝 License & Author
License: MIT License - See LICENSE file
Author: Onkar Kalaskar
🏫 Institution: MGM's Collage of Engineerign, Nanded
📧 Email: onkarkalaskar11@gmail.com
💼 GitHub: Onkar-Kalaskar
🎓 Course: B.Tech
👨‍🏫 Professor: Nitu Peryal
📅 Date: June 2026
