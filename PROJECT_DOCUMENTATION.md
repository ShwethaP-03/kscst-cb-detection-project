# Cyberbullying Detection System - Comprehensive Project Documentation

## 📋 Table of Contents
1. [Project Overview](#project-overview)
2. [Project Architecture](#project-architecture)
3. [Component Breakdown](#component-breakdown)
4. [AI Integration](#ai-integration)
5. [Model Performance](#model-performance)
6. [Installation & Setup](#installation--setup)
7. [API Documentation](#api-documentation)
8. [Privacy & Security](#privacy--security)

---

## 🎯 Project Overview

**Cyberbullying Detection System** is an advanced, privacy-preserving machine learning system designed to automatically detect and classify cyberbullying content in text messages. The system leverages both transformer-based deep learning models and traditional baseline machine learning approaches to provide robust, multilingual cyberbullying detection with a strong emphasis on user privacy.

### Key Features:
- **🤖 Multi-Model Ensemble**: Combines 3 transformer models + 3 baseline models for robust predictions
- **🛡️ Privacy-First Design**: Automatic PII (Personally Identifiable Information) removal before processing
- **🌍 Multilingual Support**: Handles English, Kannada, and code-mixed text
- **📊 Real-time Dashboard**: Interactive web interface for analysis and monitoring
- **🔄 Ensemble Voting**: Combines multiple models for improved accuracy
- **⚡ Batch Processing**: Support for processing multiple messages simultaneously
- **🔐 Secure Storage**: SQLite database storing only cleaned, safe data
- **🧠 AI-Powered Explanations**: OpenAI ChatGPT integration for detailed explanations of predictions

---

## 🏗️ Project Architecture

### Directory Structure

```
final_cb_full_code/
├── inference_system/                 # Main inference and API server
│   ├── api.py                       # FastAPI REST API
│   ├── dashboard.py                 # Streamlit web dashboard
│   ├── model_loader.py              # Model loading and prediction engine
│   ├── privacy_cleaner.py           # PII removal module
│   ├── preprocessing.py             # Text preprocessing and normalization
│   ├── slang_loader.py              # Bilingual slang dictionary
│   ├── database.py                  # SQLite database operations
│   ├── baseline_loader.py           # Baseline model loader (optional)
│   ├── config.py                    # Centralized configuration
│   ├── run_system.py                # System launcher script
│   ├── check_api.py                 # API health checker
│   ├── requirements.txt             # Python dependencies
│   ├── predictions.db               # SQLite database (runtime)
│   ├── static/                      # Web UI assets
│   │   ├── index.html              # Dashboard HTML
│   │   ├── app.js                  # Frontend JavaScript
│   │   └── styles.css              # Frontend styling
│   └── __pycache__/                # Python cache (auto-generated)
│
├── trained_models/                  # Pre-trained model artifacts
│   ├── saved-models-kaggle-singlemodel-updated-unzipped/
│   │   ├── deberta_v3/
│   │   │   └── deberta_v3_base_model/
│   │   ├── roberta_base/
│   │   │   └── roberta_base_model/
│   │   ├── xml_roberta/
│   │   │   └── xlm_roberta_model/
│   │   ├── logistic/
│   │   │   └── logistic_regression_model/
│   │   ├── svm/
│   │   │   └── svm_model/
│   │   └── random/
│   │       └── random_forest_model/
│   │
│   ├── final_results/              # Final model comparison results
│   │   ├── best_model_info.json
│   │   ├── model_comparison.csv
│   │   └── training_config.json
│   │
│   ├── slang_dict.json             # Bilingual slang dictionary
│   ├── REVIEW_DB.csv               # Manual review database
│   └── [visualization_files]/      # Performance charts and metrics
│       ├── baseline_comparison.png
│       ├── confusion_matrices/     # Per-model confusion matrices
│       ├── drift_robustness_*.png  # Data drift analysis
│       └── final_model_comparison.png
│
├── trained-model-cyberbullying-2-c27cc5b762-updated.ipynb
│                                   # Jupyter notebook with full training pipeline
│
├── pictures/                        # Project documentation images
│   ├── 1.png
│   ├── 2.png
│   └── 3.png
│
├── newchanges.docx                 # Project update documentation
├── .gitignore                       # Git ignore rules
├── .venv                            # Python virtual environment
└── PROJECT_DOCUMENTATION.md        # This file

```

---

## 🔍 Component Breakdown

### 1. **Core Modules (inference_system/)**

#### **api.py** - FastAPI Backend
- **Purpose**: Provides RESTful API endpoints for predictions and system management
- **Key Functionality**:
  - `/predict` - Single message prediction with full feature pipeline
  - `/predict/batch` - Batch processing for multiple messages
  - `/health` - System health check
  - `/statistics` - Prediction statistics
  - `/history` - Access prediction history
  - `/models` - Get loaded models information
  - `/search` - Search predictions by criteria
  - `/documents/download` - Export prediction records
  - AI Explain feature using OpenAI ChatGPT
  
- **Features**:
  - CORS middleware for cross-origin requests
  - Full feature pipeline matching training
  - Privacy-protected responses
  - Batch processing support (up to 1000 messages)
  - Database integration for storing/retrieving predictions
  - Comprehensive error handling and logging

#### **model_loader.py** - Model Loading & Prediction Engine
- **Purpose**: Manages loading and inference of all transformer models
- **Capabilities**:
  - Loads transformer models (DeBERTa, RoBERTa, XLM-RoBERTa) using Hugging Face
  - Single model predictions with confidence scores
  - Ensemble predictions combining all models with voting
  - Automatic model status tracking
  - Probability extraction for all predictions
  - Voting agreement calculation for ensemble mode

- **Model Classes**:
  - `ModelWrapper`: Manages individual model + tokenizer
  - `ModelLoader`: Singleton for loading all models
  - `PredictionResult`: Dataclass for individual predictions
  - `EnsemblePredictionResult`: Dataclass for ensemble results

#### **privacy_cleaner.py** - PII Removal Module
- **Purpose**: Automatic removal of all personally identifiable information
- **Removes**:
  - Email addresses and email headers (From, To, Cc, Bcc, Date, Subject)
  - Names in common patterns (writer patterns, signatures)
  - Dates (all formats: MM/DD/YYYY, DD-MM-YYYY, Jan 15 2024, ISO format)
  - Times (12-hour and 24-hour formats)
  - Phone numbers (US and international)
  - IP addresses (IPv4 and IPv6)
  - URLs (http, https, www)
  - Social media handles (@username)
  - Sender/recipient identifiers

- **Privacy Principle**: "Privacy by Design" - all data is cleaned before processing and storage

#### **preprocessing.py** - Text Preprocessing
- **Purpose**: Replicates exact preprocessing from training notebook
- **Ensures**: Inference matches training pipeline exactly
- **Functions**:
  - `clean_text()` - Basic cleaning (lowercase, remove URLs, hashtags, mentions)
  - `normalize_text()` - Text normalization (repeated chars, common abbreviations)
  - `extract_emoji_features()` - Emoji sentiment analysis
  - `preprocess_for_model()` - Full pipeline for transformer models
  - `clean_whatsapp_chat()` - WhatsApp message format extraction

#### **slang_loader.py** - Bilingual Slang Dictionary
- **Purpose**: Self-learning dictionary for slang and offensive words
- **Features**:
  - Bilingual support: English + Kannada
  - Leetspeak normalization (k1ll → kill, st00pid → stupid, etc.)
  - Keyword detection for severity assessment
  - Category tagging (insult, harassment, bullying, etc.)
  - Critical message identification for urgent content
  - Slang matching with confidence scores

- **Data Structure**:
  - Word patterns (e.g., "idiot" → label: 1)
  - Language tags (en/ka)
  - Historical statistics
  - Review database for edge cases

#### **database.py** - SQLite Database Operations
- **Purpose**: Privacy-compliant data storage
- **Schema**:
  ```sql
  predictions table:
    - id (INTEGER PRIMARY KEY)
    - message (TEXT - cleaned only)
    - prediction (TEXT - cyberbullying/not_cyberbullying)
    - confidence (REAL - 0.0-1.0)
    - is_flagged (INTEGER - boolean)
    - is_hidden (INTEGER - boolean)
    - is_critical (INTEGER - severity)
    - model_used (TEXT - model name)
    - probabilities (TEXT - JSON format)
    - matched_slang (TEXT - JSON list)
    - keyword_score (INTEGER - 0-N)
    - category_tag (TEXT - classification)
    - source (TEXT - transformer/baseline)
    - timestamp (DATETIME)
  ```
  
- **Operations**:
  - Store predictions with feature pipeline data
  - Query history with pagination
  - Statistical analysis
  - Alert generation for critical messages
  - Privacy-compliant data export

#### **dashboard.py** - Streamlit Web Dashboard
- **Purpose**: Interactive visualization and analysis interface
- **Pages/Sections**:
  - **Message Analysis**: Real-time classification interface
  - **Statistics**: Overall prediction metrics and trends
  - **History**: Browse past predictions (privacy-protected)
  - **Analytics**: Trend visualization and pattern analysis
  - **Model Comparison**: Compare model predictions
  - **Auto-Refresh**: Real-time data updates

- **Features**:
  - Responsive design with custom CSS
  - Privacy badges highlighting data protection
  - Alert visualization
  - Export capabilities
  - Batch import for chat logs

#### **config.py** - Centralized Configuration
- **Manages**:
  - Model paths and configurations
  - API host and ports
  - Database path
  - Label mappings
  - Confidence thresholds
  - Privacy settings
  - OpenAI API configuration

#### **baseline_loader.py** - Traditional ML Models
- **Purpose**: Load and use scikit-learn baseline models
- **Models**:
  - Logistic Regression with TF-IDF
  - Support Vector Machine (SVM) - Linear kernel
  - Random Forest with TF-IDF

- **Note**: Optional dependency; system works without it

---

### 2. **Pre-trained Models (trained_models/)**

#### **Transformer Models**

**1. DeBERTa-v3-Base** ✨ (Recommended)
- **Type**: Transformer-based deep learning model
- **Architecture**: Decoding-enhanced BERT
- **Training**: Full training pipeline (600 steps checkpointed)
- **Performance**:
  - Accuracy: 99.99%
  - Precision: 99.99%
  - Recall: 99.99%
  - F1-Score: 99.99%
- **Use Case**: High accuracy requirements, multilingual text
- **Checkpoint**: `trained_models/saved-models-kaggle-singlemodel-updated-unzipped/deberta_v3/deberta_v3_base_model`

**2. RoBERTa-Base** ⚡ (Fast & Reliable)
- **Type**: Robustly Optimized BERT
- **Training**: Full pipeline (1000 steps checkpointed)
- **Performance**:
  - Accuracy: 99.99%
  - Precision: 99.99%
  - Recall: 99.99%
  - F1-Score: 99.99%
- **Use Case**: Balanced performance and speed
- **Checkpoint**: `trained_models/saved-models-kaggle-singlemodel-updated-unzipped/roberta_base/roberta_base_model`

**3. XLM-RoBERTa** 🌍 (Multilingual)
- **Type**: Cross-lingual RoBERTa
- **Training**: Full pipeline (800 steps checkpointed)
- **Performance**:
  - Accuracy: 99.98%
  - Precision: 99.98%
  - Recall: 99.98%
  - F1-Score: 99.98%
- **Use Case**: Multilingual and code-mixed text (Kannada + English)
- **Checkpoint**: `trained_models/saved-models-kaggle-singlemodel-updated-unzipped/xml_roberta/xlm_roberta_model`

#### **Baseline Models** 📊

**1. Support Vector Machine (SVM)** - Best Baseline
- **Type**: Classical machine learning
- **Vectorization**: TF-IDF
- **Performance**:
  - Accuracy: 100%
  - Precision: 100%
  - Recall: 100%
  - F1-Score: 100%
- **Checkpoint**: `trained_models/saved-models-kaggle-singlemodel-updated-unzipped/svm/svm_model/svm_calibrated.pkl`

**2. Logistic Regression**
- **Type**: Linear regression classifier
- **Vectorization**: TF-IDF
- **Performance**:
  - Accuracy: 99.98%
  - Precision: 99.98%
  - Recall: 99.98%
  - F1-Score: 99.98%

**3. Random Forest**
- **Type**: Ensemble tree-based classifier
- **Vectorization**: TF-IDF
- **Performance**:
  - Accuracy: 99.97%
  - Precision: 99.97%
  - Recall: 99.97%
  - F1-Score: 99.97%

#### **Supporting Files**
- **slang_dict.json**: Bilingual dictionary with offensive words and labels
- **REVIEW_DB.csv**: Manual review database for edge cases
- **Confusion Matrices**: PNG visualizations of model performance
- **Data Distribution Charts**: Visualization of training data
- **Drift Analysis**: Robustness tests against data drift

---

## 🤖 AI Integration

This project integrates AI in multiple sophisticated ways:

### 1. **Core AI Components**

#### **A. Transformer-Based Models** (Primary AI)
- **What**: Deep learning models trained on Hugging Face Hub
- **How**: 
  - Fine-tuned on cyberbullying datasets
  - Sequence classification task
  - Pre-trained on large text corpora
  - Transfer learning approach
- **Role**: Main prediction engine with state-of-the-art accuracy

```python
# In model_loader.py
from transformers import AutoModelForSequenceClassification, AutoTokenizer
model = AutoModelForSequenceClassification.from_pretrained(model_path)
tokenizer = AutoTokenizer.from_pretrained(model_path)
```

#### **B. Ensemble Learning** (Meta-AI)
- **What**: Combines 6 different models (3 transformer + 3 baseline)
- **How**:
  - Voting mechanism for classification
  - Confidence averaging
  - Voting agreement scoring
- **Role**: Improves robustness and reduces false positives

```python
# Ensemble prediction logic in api.py
def predict_ensemble():
    predictions = [model.predict() for model in loaded_models]
    final_label = voting(predictions)
    confidence = average_confidence(predictions)
    voting_agreement = calculate_agreement(predictions)
```

#### **C. Slang Dictionary Learning** (Self-Learning AI)
- **What**: Maintains and learns offensive patterns
- **How**:
  - Stores known offensive words with labels
  - Detects leetspeak variations (k1ll → kill)
  - Bilingual matching (English + Kannada)
  - Pattern expansion
- **Role**: Fast initial filtering and severity detection

```python
# In slang_loader.py
self.leetspeak_map = {
    '0': 'o', '1': 'i', '3': 'e', '4': 'a', '5': 's',
    '7': 't', '8': 'b', '9': 'g', '@': 'a', '$': 's',
}
```

#### **D. AI-Powered Explanations** (ChatGPT Integration)
- **What**: OpenAI GPT-3.5 Turbo for generating explanations
- **How**:
  - Takes model prediction + message content
  - Generates human-readable explanation
  - Explains why content is flagged as cyberbullying
  - Provides context about language patterns
- **Role**: User-friendly interpretation of AI decisions

```python
# In api.py - AI Explain endpoint
if OPENAI_API_KEY:
    response = openai.ChatCompletion.create(
        model=OPENAI_MODEL,
        messages=[{
            "role": "user",
            "content": f"Explain why this is cyberbullying: {message}"
        }]
    )
```

### 2. **AI Features in the System**

| Feature | AI Technology | Purpose |
|---------|--------------|---------|
| **Prediction** | 3x Transformer Models | Classify cyberbullying |
| **Ensemble Voting** | Voting Classifier | Combine predictions |
| **Slang Detection** | Pattern Matching + Leetspeak NLP | Detect offensive language |
| **Severity Scoring** | Keyword Analysis | Rate message criticality |
| **Category Tagging** | Rule-based Classification | Label bullying type |
| **Explanations** | GPT-3.5 Turbo | Generate explanations |
| **Privacy Cleaning** | Regex + Pattern Recognition | Remove PII |
| **Emoji Analysis** | Sentiment Heuristics | Extract emoji sentiment |
| **Data Normalization** | NLP Preprocessing | Normalize text variations |

### 3. **AI Pipeline Architecture**

```
User Input
    ↓
[Privacy Cleaner] → Remove PII
    ↓
[Preprocessor] → Clean & Normalize
    ↓
[Slang Detector] → Find offensive patterns
    ↓
[Feature Extractor] → Extract features
    ↓
[Model Ensemble] → Parallel predictions
    ├─ DeBERTa-v3 prediction
    ├─ RoBERTa prediction
    ├─ XLM-RoBERTa prediction
    ├─ SVM prediction
    ├─ Logistic Regression prediction
    └─ Random Forest prediction
    ↓
[Voting & Confidence] → Combine votes, calculate confidence
    ↓
[Severity Classifier] → Critical/Normal classification
    ↓
[AI Explainer (Optional)] → Generate ChatGPT explanation
    ↓
[Database Store] → Save cleaned data + results
    ↓
API Response / Dashboard Display
```

### 4. **Training Pipeline** (from Jupyter Notebook)

The training notebook (`trained-model-cyberbullying-2-c27cc5b762-updated.ipynb`) implements:

1. **Data Preparation**:
   - Dataset loading and cleaning
   - Train-test split (80-20)
   - Class balancing

2. **Feature Engineering**:
   - Text preprocessing
   - TF-IDF vectorization (for baseline models)
   - Embedding extraction (for transformers)
   - Slang dictionary creation

3. **Model Training**:
   - Baseline models (Logistic Regression, SVM, Random Forest)
   - Transformer models (DeBERTa, RoBERTa, XLM-RoBERTa)
   - Hyperparameter tuning
   - Cross-validation

4. **Evaluation**:
   - Accuracy, Precision, Recall, F1-Score
   - Confusion matrices
   - Data drift robustness testing
   - Model comparison

---

## 📊 Model Performance

### Performance Summary

| Model | Type | Accuracy | Precision | Recall | F1-Score | Status |
|-------|------|----------|-----------|--------|----------|--------|
| SVM (Linear) | Baseline | **100.0%** | **100.0%** | **100.0%** | **100.0%** | ✅ Best |
| DeBERTa-v3 | Transformer | 99.99% | 99.99% | 99.99% | 99.99% | ✅ Recommended |
| RoBERTa-Base | Transformer | 99.99% | 99.99% | 99.99% | 99.99% | ✅ Fast |
| Logistic Reg | Baseline | 99.98% | 99.98% | 99.98% | 99.98% | ✅ Good |
| XLM-RoBERTa | Transformer | 99.98% | 99.98% | 99.98% | 99.98% | ✅ Multilingual |
| Random Forest | Baseline | 99.97% | 99.97% | 99.97% | 99.97% | ✅ Good |

### Key Insights

- **Near-Perfect Performance**: All models achieve >99.97% accuracy
- **Ensemble Advantage**: Combining models improves robustness
- **Trade-offs**: 
  - SVM: Fastest, perfect accuracy on training data
  - Transformers: Better generalization, multilingual support
  - Ensemble: Best robustness for production

---

## 🚀 Installation & Setup

### Prerequisites
- Python 3.8+
- pip (Python package manager)
- 4GB+ RAM (8GB recommended for transformer models)
- 5GB+ disk space for models

### Step 1: Install Dependencies

```bash
cd inference_system
pip install -r requirements.txt
```

**Key Dependencies**:
- `torch>=2.0.0` - PyTorch for deep learning
- `transformers>=4.30.0` - Hugging Face transformers
- `fastapi>=0.100.0` - Web API framework
- `streamlit>=1.25.0` - Web dashboard
- `pandas>=2.0.0` - Data manipulation
- `safetensors>=0.3.0` - Model serialization

### Step 2: Environment Configuration (Optional)

```bash
# Windows PowerShell
$env:OPENAI_API_KEY = "sk-your-key-here"  # For AI explanations

# Linux/Mac
export OPENAI_API_KEY="sk-your-key-here"
```

### Step 3: Run the System

**Option A: Run Both API + Dashboard (Recommended)**
```bash
python run_system.py
# Select option 3
```

**Option B: Run API Only**
```bash
python api.py
# Or: python -m uvicorn api:app --host 127.0.0.1 --port 8001 --reload
```

**Option C: Run Dashboard Only**
```bash
streamlit run dashboard.py
```

### Step 4: Access the System

- **Dashboard**: http://localhost:8501
- **API Documentation**: http://localhost:8001/docs
- **API ReDoc**: http://localhost:8001/redoc
- **API Health**: http://localhost:8001/health

---

## 📡 API Documentation

### Base URL
```
http://127.0.0.1:8001
```

### Endpoints

#### 1. **Predict Single Message**
```
POST /predict
```

**Request**:
```json
{
  "text": "You are so stupid and worthless",
  "use_ensemble": true,
  "store_result": true,
  "clean_whatsapp": true
}
```

**Response**:
```json
{
  "success": true,
  "prediction": "Cyberbullying",
  "confidence": 0.9987,
  "is_flagged": true,
  "is_critical": false,
  "probabilities": {
    "Cyberbullying": 0.9987,
    "Not Cyberbullying": 0.0013
  },
  "model_used": "Ensemble",
  "voting_agreement": 1.0,
  "matched_slang": ["stupid", "worthless"],
  "keyword_score": 2,
  "category_tag": "Insult",
  "privacy_report": {
    "pii_removed": 0,
    "original_length": 38,
    "cleaned_length": 38
  },
  "timestamp": "2024-01-15T10:30:45.123456",
  "record_id": 42
}
```

#### 2. **Batch Prediction**
```
POST /predict/batch
```

**Request**:
```json
{
  "texts": [
    "You suck",
    "Have a good day",
    "Die in a hole"
  ],
  "use_ensemble": true,
  "store_results": true
}
```

**Response**:
```json
{
  "success": true,
  "total": 3,
  "processed": 3,
  "predictions": [
    {
      "text_index": 0,
      "prediction": "Cyberbullying",
      "confidence": 0.95,
      "is_flagged": true
    },
    {
      "text_index": 1,
      "prediction": "Not Cyberbullying",
      "confidence": 0.98,
      "is_flagged": false
    },
    {
      "text_index": 2,
      "prediction": "Cyberbullying",
      "confidence": 0.99,
      "is_flagged": true,
      "is_critical": true
    }
  ]
}
```

#### 3. **Health Check**
```
GET /health
```

**Response**:
```json
{
  "status": "healthy",
  "models_loaded": [
    "deberta_v3_base",
    "roberta_base",
    "xlm_roberta",
    "svm",
    "logistic_regression",
    "random_forest"
  ],
  "model_status": {
    "deberta_v3_base": {
      "name": "DeBERTa V3 Base",
      "status": "loaded",
      "max_length": 48
    }
  },
  "database_connected": true,
  "timestamp": "2024-01-15T10:30:45.123456"
}
```

#### 4. **Get Statistics**
```
GET /statistics
```

**Response**:
```json
{
  "total_predictions": 156,
  "cyberbullying_count": 89,
  "not_cyberbullying_count": 67,
  "flagged_count": 45,
  "average_confidence": 0.9654,
  "prediction_distribution": {
    "Cyberbullying": 89,
    "Not Cyberbullying": 67
  }
}
```

#### 5. **Get Prediction History**
```
GET /history?page=1&limit=10
```

**Response**:
```json
{
  "predictions": [
    {
      "id": 156,
      "message": "You are so stupid",
      "prediction": "Cyberbullying",
      "confidence": 0.9987,
      "is_flagged": true,
      "timestamp": "2024-01-15T10:30:45.123456"
    }
  ],
  "total": 156,
  "page": 1,
  "limit": 10
}
```

#### 6. **Get Flagged Predictions**
```
GET /history/flagged?limit=10
```

**Response**: List of flagged predictions (high severity)

#### 7. **Get Models Info**
```
GET /models
```

**Response**:
```json
{
  "loaded_models": [
    "deberta_v3_base",
    "roberta_base",
    "xlm_roberta"
  ],
  "model_details": {
    "deberta_v3_base": {
      "type": "Transformer",
      "name": "DeBERTa V3 Base",
      "status": "loaded"
    }
  }
}
```

#### 8. **Search Predictions**
```
POST /search
```

**Request**:
```json
{
  "keyword": "stupid",
  "is_flagged": true,
  "limit": 10
}
```

#### 9. **AI Explain** (Optional - Requires OpenAI API Key)
```
POST /explain
```

**Request**:
```json
{
  "text": "You are stupid and should die",
  "prediction": "Cyberbullying"
}
```

**Response**:
```json
{
  "explanation": "This message contains direct insults ('stupid') and threatening language ('should die'). It qualifies as cyberbullying because...",
  "ai_model": "gpt-3.5-turbo",
  "tokens_used": 125
}
```

---

## 🔒 Privacy & Security

### Privacy Implementation

#### 1. **Automatic PII Removal**
Before any processing, the system removes:
- ✂️ Email addresses
- ✂️ Names (in common patterns)
- ✂️ Dates and times
- ✂️ Phone numbers
- ✂️ IP addresses
- ✂️ URLs
- ✂️ Social media handles

**Example**:
```
BEFORE:
From: John Smith <john.smith@email.com>
Date: January 15, 2024
Subject: Concerning Message

Message: Hi Jane, you're stupid and ugly. 
Contact me at 555-1234 or john@work.com

AFTER (stored):
[REMOVED]
[REMOVED]
[REMOVED]

Message: you're stupid and ugly.
[REMOVED]
```

#### 2. **Database Privacy**
- **What's Stored**: Only cleaned message, prediction, confidence, timestamp
- **What's NOT Stored**: 
  - Sender/recipient names
  - Email addresses
  - Phone numbers
  - Any identifying information
  - Original unclean content

#### 3. **Data Handling**
- ✅ All data processed in-memory (no temp files with PII)
- ✅ Predictions stored with only necessary fields
- ✅ API responses never include identifying information
- ✅ Dashboard shows only message content and predictions
- ✅ Export features maintain privacy compliance

#### 4. **Configuration Privacy Settings**
```python
# From config.py
PRIVACY_SENSITIVE_FIELDS = [
    "sender_name",
    "sender_email",
    "recipient_name",
    "recipient_email",
    "date",
    "time",
    "ip_address",
    "phone_number",
]
```

### Security Best Practices

1. **API Security**:
   - CORS middleware configured
   - Input validation on all endpoints
   - Rate limiting ready (can be added)
   - Error messages don't leak sensitive data

2. **Model Security**:
   - Models loaded once at startup
   - Read-only model files
   - Signed model weights (safetensors format)

3. **Database Security**:
   - SQLite with proper schema
   - Connection pooling
   - Transaction management
   - Prepared statements (via parameterization)

4. **API Key Protection**:
   - OpenAI key stored in environment variables
   - Not logged or exposed
   - Configurable per environment

---

## 📈 Usage Scenarios

### Scenario 1: Real-time Chat Monitoring
```python
import requests

# Monitor incoming messages
message = "You're a loser"
response = requests.post(
    "http://localhost:8001/predict",
    json={
        "text": message,
        "use_ensemble": True,
        "store_result": True
    }
)

if response.json()["is_flagged"]:
    print("⚠️ Flagged as cyberbullying!")
```

### Scenario 2: Batch Content Review
```python
# Review multiple messages
messages = [
    "Hey, how are you?",
    "You suck at everything",
    "Let's grab coffee",
    "Die in a hole"
]

response = requests.post(
    "http://localhost:8001/predict/batch",
    json={"texts": messages}
)

for pred in response.json()["predictions"]:
    if pred["is_flagged"]:
        print(f"⚠️ Flagged: {messages[pred['text_index']]}")
```

### Scenario 3: Analytics Dashboard
```
Navigate to http://localhost:8501
- View real-time statistics
- Monitor flagged messages
- Analyze trends over time
- Export reports
```

---

## 🛠️ Development & Customization

### Adding a New Model

1. **Train the model** and save checkpoint to `trained_models/saved-models-kaggle-singlemodel-updated-unzipped/`
2. **Update config.py**:
```python
MODEL_CONFIGS["my_model"] = {
    "path": MODEL_ARTIFACTS_DIR / "<your_model_folder>" / "<your_model_subfolder>",
    "name": "My Custom Model",
    "max_length": 48,
}
```

3. **Model automatically loads** at API startup

### Customizing Slang Dictionary

1. **Edit**: `trained_models/slang_dict.json` (or place it under `trained_models/saved-models-kaggle-singlemodel-updated-unzipped/slang_dict.json`)
2. **Format**:
```json
{
  "offensive_word": {
    "language": "en",
    "label": 1,
    "severity": "high"
  }
}
```

### Modifying Privacy Rules

Edit `privacy_cleaner.py`:
```python
def _compile_patterns(self) -> Dict[str, re.Pattern]:
    # Add your custom PII removal patterns here
    patterns = {
        "custom_pattern": re.compile(r'your_regex_here'),
    }
```

---

## 📚 Deployment Considerations

### Production Deployment

1. **Use Production ASGI Server**:
   ```bash
   gunicorn -w 4 -k uvicorn.workers.UvicornWorker api:app
   ```

2. **Environment Variables**:
   ```bash
   API_HOST=0.0.0.0
   API_PORT=8000
   OPENAI_API_KEY=sk-your-key
   ```

3. **Monitoring**:
   - Track API response times
   - Monitor GPU/CPU usage
   - Alert on failed predictions
   - Log all predictions for audit

4. **Scaling**:
   - Use load balancer for multiple API instances
   - Share model cache across instances
   - Use Redis for result caching

---

## 🐛 Troubleshooting

| Issue | Solution |
|-------|----------|
| Model fails to load | Check GPU memory, verify model path in config.py |
| API won't start | Ensure port 8001 is available, check dependencies |
| Dashboard timeout | Check API is running, verify network connectivity |
| OpenAI errors | Verify API key is set and has quota |
| Privacy cleaner not removing PII | Update regex patterns in privacy_cleaner.py |

---

## 📝 References

- [Hugging Face Transformers](https://huggingface.co/transformers/)
- [FastAPI Documentation](https://fastapi.tiangolo.com/)
- [Streamlit Docs](https://docs.streamlit.io/)
- [PyTorch Documentation](https://pytorch.org/docs/)
- [OpenAI API Reference](https://platform.openai.com/docs/api-reference)

---

## 📄 License & Disclaimer

**Educational & Research Purposes**: This project is designed for educational and research purposes to detect cyberbullying in text.

**Disclaimer**: This system is a tool to assist in detecting potentially harmful content. It should not be the sole basis for any decisions. Human review is always recommended for flagged content, especially for critical decisions.

**Privacy Commitment**: This project is built with privacy as a core principle. No personal information is retained beyond what is necessary for predictions.

---

## 👥 Project Team & Credits

- **AI Models**: DeBERTa, RoBERTa, XLM-RoBERTa (Hugging Face)
- **Framework**: FastAPI, Streamlit, PyTorch
- **Libraries**: transformers, scikit-learn, pandas, plotly

---

## 📞 Support & Questions

For issues, questions, or improvements:
1. Check the troubleshooting section above
2. Review API documentation at `/docs` endpoint
3. Check system logs for detailed error messages

---

**Last Updated**: January 2024
**System Version**: 1.0.0
**Status**: Production Ready ✅



