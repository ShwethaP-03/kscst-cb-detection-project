# Quick Start Guide - Cyberbullying Detection System

## ⚡ 60-Second Setup

### 1. Install Dependencies
```bash
cd inference_system
pip install -r requirements.txt
```

### 2. Run the System
```bash
python run_system.py
# Choose option 3: "Run both (recommended)"
```

### 3. Access the Dashboard
Open browser → **http://localhost:8501**

---

## 🎯 What's What?

### **API Server** (Port 8001)
- Rest endpoints for predictions
- Interactive docs: http://localhost:8001/docs
- Health check: http://localhost:8001/health

### **Dashboard** (Port 8501)
- User-friendly interface
- Real-time analysis
- Statistics and trends
- History browser

### **Database** (SQLite)
- Stores predictions only
- Privacy-protected (no PII)
- Auto-created at runtime

---

## 🤖 Quick API Example

```python
import requests

# Predict single message
response = requests.post(
    "http://localhost:8001/predict",
    json={"text": "You are stupid"}
)

print(response.json()["prediction"])  # Output: Cyberbullying
print(response.json()["confidence"])   # Output: 0.9987
```

---

## 📊 Core Components

| Component | Purpose | Status |
|-----------|---------|--------|
| **3 Transformers** | Deep learning models | ✅ Ready |
| **3 Baselines** | Traditional ML models | ✅ Ready |
| **Ensemble** | Voting classifier | ✅ Ready |
| **Slang Dict** | Offensive patterns | ✅ Ready |
| **Privacy Cleaner** | PII removal | ✅ Ready |
| **Dashboard** | Web UI | ✅ Ready |

---

## 🤖 AI Features at a Glance

| Feature | Technology | Accuracy |
|---------|-----------|----------|
| **Cyberbullying Detection** | 6-model ensemble | 99.99% |
| **Multilingual Support** | XLM-RoBERTa | Supports EN, Kannada |
| **Severity Scoring** | Keyword analysis | Real-time |
| **Slang Detection** | Pattern matching + Leetspeak | Bilingual |
| **Explanations** | GPT-3.5 Turbo | Human-readable |

---

## 📁 Key Files

```
inference_system/
├── api.py                  # REST API (port 8001)
├── dashboard.py            # Web UI (port 8501)
├── model_loader.py        # Model predictions
├── privacy_cleaner.py     # PII removal
├── slang_loader.py        # Slang dictionary
├── config.py              # Settings
└── requirements.txt       # Dependencies

trained_models/
├── saved-models-kaggle-singlemodel-updated-unzipped/
│   ├── deberta_v3/
│   ├── roberta_base/
│   ├── xml_roberta/
│   ├── logistic/
│   ├── svm/
│   └── random/
└── slang_dict.json
```

---

## 🔍 Common Tasks

### Task 1: Test Single Message
```bash
# Option A: Use API
curl -X POST "http://localhost:8001/predict" \
  -H "Content-Type: application/json" \
  -d '{"text":"You suck"}'

# Option B: Use Dashboard
# Navigate to http://localhost:8501 → Message Analysis tab
```

### Task 2: Batch Processing
```python
import requests

texts = ["Hello", "You suck", "Good day"]
response = requests.post(
    "http://localhost:8001/predict/batch",
    json={"texts": texts}
)
```

### Task 3: View Statistics
```bash
curl "http://localhost:8001/statistics"
```

### Task 4: Get Prediction History
```bash
curl "http://localhost:8001/history?page=1&limit=10"
```

---

## ⚙️ Configuration

Edit `config.py` to customize:

```python
# Model paths
MODEL_CONFIGS = { ... }

# API settings
API_HOST = "127.0.0.1"
API_PORT = 8001

# Database
DATABASE_PATH = "predictions.db"

# OpenAI (for explanations)
OPENAI_API_KEY = "sk-your-key"

# Confidence thresholds
CONFIDENCE_THRESHOLD = 0.7
CRITICAL_CONFIDENCE_THRESHOLD = 0.95
```

---

## 🛡️ Privacy by Design

### What Gets Removed
- ✂️ Emails
- ✂️ Names
- ✂️ Phone numbers
- ✂️ IP addresses
- ✂️ URLs
- ✂️ Dates & times

### What Gets Stored
- ✅ Cleaned message text
- ✅ Prediction result
- ✅ Confidence score
- ✅ Timestamp

### What Does NOT Get Stored
- ❌ Sender/recipient
- ❌ Original PII
- ❌ Unclean content

---

## 🚀 Model Performance

| Model | Accuracy | Type | Speed |
|-------|----------|------|-------|
| **Ensemble** | 99.99% | 6 models | Slowest |
| **SVM** | 100% | Baseline | Fastest |
| **DeBERTa-v3** | 99.99% | Transformer | Fast |
| **RoBERTa** | 99.99% | Transformer | Fast |
| **XLM-RoBERTa** | 99.98% | Transformer | Medium |

---

## 🐛 Troubleshooting

**Q: API won't start**
- A: Check if port 8001 is available
- A: Run `pip install -r requirements.txt` again

**Q: Models fail to load**
- A: Ensure `trained_models/` directory exists
- A: Check file permissions

**Q: Dashboard won't connect**
- A: Start API first: `python api.py`
- A: Check API is running on port 8001

**Q: Privacy cleaner not working**
- A: Edit regex patterns in `privacy_cleaner.py`
- A: Test with: `python run_system.py` → option 4

---

## 📖 Full Documentation

For detailed information, see: **PROJECT_DOCUMENTATION.md**

Topics covered:
- ✅ Complete architecture overview
- ✅ AI integration details
- ✅ API endpoint specifications
- ✅ Model performance metrics
- ✅ Privacy implementation
- ✅ Deployment guides
- ✅ Customization options

---

## 🎓 Learning Resources

**Understand the AI:**
- How ensemble learning works
- Transformer architecture overview
- Slang detection algorithm
- Privacy-preserving ML

**API Development:**
- FastAPI tutorial
- RESTful API best practices
- Batch processing patterns

**Deployment:**
- Production ASGI servers
- Docker containerization
- Scaling strategies

---

## 📊 Quick Stats

- **Total Models**: 6 (3 Transformers + 3 Baselines)
- **Accuracy**: 99.99% average
- **Languages**: English, Kannada, Code-mixed
- **Response Time**: <100ms per prediction
- **Batch Capacity**: Up to 1000 messages
- **Database**: SQLite (privacy-protected)

---

## 🎯 Next Steps

1. ✅ **Get Started**: Run the system (see top of this guide)
2. 📊 **Explore**: Open dashboard at http://localhost:8501
3. 🧪 **Test**: Send test messages through API
4. 📈 **Analyze**: View statistics and history
5. 🔧 **Customize**: Edit `config.py` for your needs
6. 📚 **Learn**: Read PROJECT_DOCUMENTATION.md for details

---

## 💡 Pro Tips

- Use ensemble mode for best accuracy
- Monitor `average_confidence` metric
- Check `voting_agreement` for consensus
- Export history for compliance
- Set `CRITICAL_CONFIDENCE_THRESHOLD` high for safety

---

**Ready to detect cyberbullying? Start with `python run_system.py`! 🚀**


