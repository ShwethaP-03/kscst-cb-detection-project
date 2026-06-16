# Cyberbullying Detection System

A privacy-preserving inference system for detecting cyberbullying in text messages.

## 🛡️ Privacy by Design

This system is built with privacy as a core principle:

- **Automatic PII Removal**: All personal identifiable information (emails, names, dates, times, phone numbers) is automatically removed before processing
- **No Sender Information**: The system never stores or displays sender/recipient details
- **Clean Storage**: Only sanitized message content is stored in the database
- **Minimal Data**: Only essential data (cleaned message, prediction, confidence, timestamp) is retained

## 📁 System Architecture

```
inference_system/
├── config.py           # Configuration settings
├── privacy_cleaner.py  # PII removal module
├── model_loader.py     # Model loading and prediction
├── database.py         # SQLite database operations
├── api.py              # FastAPI REST API
├── dashboard.py        # Streamlit web dashboard
├── run_system.py       # System runner script
└── requirements.txt    # Python dependencies
```

## 🚀 Quick Start

### 1. Install Dependencies

```bash
cd inference_system
pip install -r requirements.txt
```

### 2. Run the System

**Option A: Run both API and Dashboard**
```bash
python run_system.py
# Select option 3
```

**Option B: Run separately**

Terminal 1 (API):
```bash
python api.py
```

Terminal 2 (Dashboard):
```bash
streamlit run dashboard.py
```

### 3. Access the System

- **Dashboard**: http://localhost:8501
- **API Docs**: http://localhost:8001/docs
- **API Health**: http://localhost:8001/health

### 🔐 Role-Based Access (RBAC)

On first startup, a default admin account is created:

- **Username:** `admin`
- **Password:** `admin123` (override with `DEFAULT_ADMIN_PASSWORD` env var)

Login on the dashboard to access role-based features and manage users.

### 📧 SMTP Email Configuration

Set these environment variables to enable parent email notifications:

- `SMTP_HOST`
- `SMTP_PORT` (default 587)
- `SMTP_USER`
- `SMTP_PASSWORD`
- `SMTP_FROM` (optional)
- `SMTP_USE_TLS` (default true)

Optional auto-email for critical cases:

- `DEFAULT_PARENT_EMAIL` (used for automatic critical alerts when no parent email is provided)

## 📡 API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/predict` | POST | Analyze a message for cyberbullying |
| `/predict/batch` | POST | Batch prediction for multiple messages |
| `/health` | GET | System health check |
| `/statistics` | GET | Get prediction statistics |
| `/history` | GET | Get prediction history |
| `/history/flagged` | GET | Get flagged predictions |
| `/history/daily` | GET | Get daily statistics |
| `/history/hourly` | GET | Get hourly distribution |
| `/models` | GET | Get loaded models info |
| `/search` | POST | Search predictions |
| `/login` | POST | Authenticate and receive JWT |
| `/users` | GET | List users (admin only) |
| `/create-user` | POST | Create user (admin only) |
| `/feedback` | POST | Store feedback for false positives/negatives |
| `/take-action` | POST | Store teacher/admin intervention action |
| `/actions` | GET | List intervention actions |
| `/actions/history` | GET | Action history with filters |
| `/actions/{action_id}/status` | PATCH | Update action status |
| `/send-email` | POST | Send parent notification email |
| `/assign-counselor` | POST | Assign counselor to a case |
| `/counselor/assignments` | GET | Counselor assigned cases |
| `/counselors` | GET | List counselors for assignment |
| `/alerts` | GET | Get alert events |
| `/alerts/history` | GET | Alert history with filters |
| `/alerts/{alert_id}/status` | PATCH | Update alert status |
| `/ws/alerts` | WS | Realtime critical alerts (WebSocket) |
| `/ws/actions` | WS | Realtime action history updates (WebSocket) |

### Example API Request

```python
import requests

response = requests.post(
    "http://localhost:8001/predict",
    json={
        "text": "Your message here",
        "use_ensemble": True,
        "store_result": True
    }
)

print(response.json())
```

## 🔒 Privacy Features

### What Gets Removed

The `privacy_cleaner.py` module automatically removes:

- Email addresses (`user@domain.com`)
- Email headers (`From:`, `To:`, `Date:`, `Subject:`)
- Sender/recipient names in common patterns
- Dates (all formats)
- Times (12h and 24h formats)
- Phone numbers (US and international)
- IP addresses (v4 and v6)
- URLs
- Social media handles (@username)
- Greeting/signature names

### Example

**Input:**
```
From: John Smith <john.smith@email.com>
Date: January 15, 2024

Hi Jane,

This is the message content.

Best regards,
John Smith
```

**Output (stored):**
```
[REMOVED]

[REMOVED]

This is the message content.

[REMOVED]
```

## 🤖 Models

The system supports multiple transformer models:

- **DeBERTa V3 Base**: High accuracy model
- **RoBERTa Base**: Fast and reliable
- **XLM-RoBERTa**: Multilingual support

Models are loaded once at startup and reused for all predictions. Ensemble mode combines predictions from all available models.

## 📊 Dashboard Features

- **Message Analysis**: Input messages for real-time classification
- **Statistics**: View overall prediction statistics
- **History**: Browse past predictions (privacy-protected)
- **Analytics**: Visualize trends and patterns
- **Auto-refresh**: Real-time updates

## 💾 Database Schema

```sql
predictions (
    id INTEGER PRIMARY KEY,
    message TEXT,           -- Cleaned, no PII
    prediction TEXT,
    confidence REAL,
    is_flagged INTEGER,
    model_used TEXT,
    probabilities TEXT,
    timestamp DATETIME
)
```

## ⚙️ Configuration

Edit `config.py` to customize:

- Model paths
- API host/port
- Database path
- Label mapping
- Confidence threshold

## 🛠️ Development

### Testing Privacy Cleaner

```bash
python run_system.py
# Select option 4
```

### Testing Model Loader

```bash
python run_system.py
# Select option 5
```

### Running Tests

```bash
python -m pytest tests/
```

## 📝 License

This project is for educational and research purposes.

## ⚠️ Disclaimer

This system is a tool to assist in detecting potentially harmful content. It should not be the sole basis for any decisions. Human review is always recommended for flagged content.
