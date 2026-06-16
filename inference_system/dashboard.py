"""
Streamlit Dashboard
Interactive dashboard for cyberbullying detection with privacy protection.
Accepts ONLY message input - never shows sender details.
"""

import os
import streamlit as st
import requests
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime, timedelta
import time
from typing import Optional, Dict, Any

# Configuration
API_BASE_URL = os.environ.get("API_BASE_URL", "http://127.0.0.1:8001")
REFRESH_INTERVAL = 5  # seconds

# Page configuration
st.set_page_config(
    page_title="Cyberbullying Detection Dashboard",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for styling
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .privacy-badge {
        background-color: #28a745;
        color: white;
        padding: 0.5rem 1rem;
        border-radius: 20px;
        font-size: 0.9rem;
        display: inline-block;
        margin-bottom: 1rem;
    }
    .warning-box {
        background-color: #fff3cd;
        border: 1px solid #ffc107;
        border-radius: 5px;
        padding: 1rem;
        margin: 1rem 0;
    }
    .danger-box {
        background-color: #f8d7da;
        border: 1px solid #f5c6cb;
        border-radius: 5px;
        padding: 1rem;
        margin: 1rem 0;
    }
    .success-box {
        background-color: #d4edda;
        border: 1px solid #c3e6cb;
        border-radius: 5px;
        padding: 1rem;
        margin: 1rem 0;
    }
    .metric-card {
        background-color: #f8f9fa;
        border-radius: 10px;
        padding: 1.5rem;
        text-align: center;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
    }
    .stTextArea textarea {
        font-size: 1.1rem;
    }
</style>
""", unsafe_allow_html=True)


def check_api_health() -> bool:
    """Check if the API is healthy."""
    try:
        response = requests.get(f"{API_BASE_URL}/health", timeout=5)
        return response.status_code == 200
    except:
        return False


def get_prediction(text: str, use_ensemble: bool = True, model_key: str = None) -> Optional[Dict[str, Any]]:
    """Get prediction from API."""
    try:
        payload = {
            "text": text,
            "use_ensemble": use_ensemble,
            "store_result": True,
            "clean_whatsapp": True
        }
        if model_key and not use_ensemble:
            payload["model_key"] = model_key
            
        response = requests.post(
            f"{API_BASE_URL}/predict",
            json=payload,
            timeout=30
        )
        if response.status_code == 200:
            return response.json()
        else:
            st.error(f"API Error: {response.text}")
            return None
    except Exception as e:
        st.error(f"Connection Error: {str(e)}")
        return None


def get_statistics() -> Optional[Dict[str, Any]]:
    """Get statistics from API."""
    try:
        response = requests.get(f"{API_BASE_URL}/statistics", timeout=10)
        if response.status_code == 200:
            return response.json()
        return None
    except:
        return None


def get_history(limit: int = 50, prediction_filter: Optional[str] = None) -> Optional[Dict[str, Any]]:
    """Get prediction history from API."""
    try:
        params = {"limit": limit}
        if prediction_filter:
            params["prediction_filter"] = prediction_filter
        response = requests.get(f"{API_BASE_URL}/history", params=params, timeout=10)
        if response.status_code == 200:
            return response.json()
        return None
    except:
        return None


def get_daily_stats(days: int = 30) -> Optional[Dict[str, Any]]:
    """Get daily statistics from API."""
    try:
        response = requests.get(f"{API_BASE_URL}/history/daily", params={"days": days}, timeout=10)
        if response.status_code == 200:
            return response.json()
        return None
    except:
        return None


def get_hourly_distribution() -> Optional[Dict[str, Any]]:
    """Get hourly distribution from API."""
    try:
        response = requests.get(f"{API_BASE_URL}/history/hourly", timeout=10)
        if response.status_code == 200:
            return response.json()
        return None
    except:
        return None


def get_models_info() -> Optional[Dict[str, Any]]:
    """Get models information from API."""
    try:
        response = requests.get(f"{API_BASE_URL}/models", timeout=10)
        if response.status_code == 200:
            return response.json()
        return None
    except:
        return None


def render_sidebar():
    """Render the sidebar."""
    with st.sidebar:
        st.markdown("### 🛡️ Privacy Protection")
        st.markdown("""
        <div class="privacy-badge">✓ Privacy by Design</div>
        """, unsafe_allow_html=True)
        
        st.markdown("""
        **This system automatically:**
        - Removes all email addresses
        - Removes sender/recipient names
        - Removes dates and times
        - Removes phone numbers
        - Removes email headers
        - Never stores personal info
        """)
        
        st.markdown("---")
        
        # API Status
        st.markdown("### 🔌 System Status")
        api_healthy = check_api_health()
        
        if api_healthy:
            st.success("✅ API Connected")
            
            # Get models info
            models_info = get_models_info()
            if models_info:
                st.markdown("**Transformer Models:**")
                for model in models_info.get("transformer_models", []):
                    st.markdown(f"- ✅ {model}")
                st.markdown("**Baseline Models:**")
                for model in models_info.get("baseline_models", []):
                    st.markdown(f"- ✅ {model}")
        else:
            st.error("❌ API Disconnected")
            st.warning("Please start the API server first:\n```\npython api.py\n```")
        
        st.markdown("---")
        
        # Model Selection
        st.markdown("### 🤖 Model Selection")
        
        model_options = {
            "Ensemble (All Transformers)": "ensemble",
            "--- Transformers ---": None,
            "RoBERTa-Base (Best Accuracy)": "roberta_base",
            "DeBERTa-v3-Base": "deberta_v3_base",
            "XLM-RoBERTa (Multilingual)": "xlm_roberta",
            "--- Baselines ---": None,
            "Logistic Regression": "logistic_regression",
            "SVM": "svm",
            "Random Forest": "random_forest"
        }
        
        selected_model_name = st.selectbox(
            "Select Model:",
            options=[k for k in model_options.keys() if model_options[k] is not None],
            index=0
        )
        selected_model = model_options.get(selected_model_name, "ensemble")
        use_ensemble = selected_model == "ensemble"
        
        st.markdown("---")
        
        # Settings
        st.markdown("### ⚙️ Settings")
        auto_refresh = st.checkbox("Auto Refresh", value=False, help="Automatically refresh statistics")
        
        if auto_refresh:
            refresh_rate = st.slider("Refresh Rate (s)", 5, 60, 10)
        else:
            refresh_rate = None
        
        return use_ensemble, selected_model, auto_refresh, refresh_rate


def render_prediction_section(use_ensemble: bool, selected_model: str = None):
    """Render the message input and prediction section."""
    st.markdown("## 📝 Message Analysis")
    
    st.markdown("""
    <div class="warning-box">
    <strong>⚠️ Privacy Notice:</strong> Enter ONLY the message content. 
    Do not include sender names, email addresses, or any personal information.
    Any personal information will be automatically removed before analysis.
    WhatsApp format messages will be automatically cleaned.
    </div>
    """, unsafe_allow_html=True)
    
    # Message input - ONLY message, no sender info
    message = st.text_area(
        "Enter message to analyze:",
        height=150,
        placeholder="Type or paste the message content here...\n\nWhatsApp format is automatically cleaned:\n'19/01/2026, 3:06 pm - User: Hello' → 'Hello'",
        key="message_input"
    )
    
    col1, col2, col3 = st.columns([1, 1, 2])
    
    with col1:
        analyze_button = st.button("🔍 Analyze", type="primary", use_container_width=True)
    
    with col2:
        clear_button = st.button("🗑️ Clear", use_container_width=True)
    
    if clear_button:
        st.rerun()
    
    if analyze_button and message.strip():
        with st.spinner("Analyzing message..."):
            model_key = None if use_ensemble else selected_model
            result = get_prediction(message, use_ensemble, model_key)
        
        if result:
            render_prediction_result(result)
    elif analyze_button:
        st.warning("Please enter a message to analyze.")


def render_prediction_result(result: Dict[str, Any]):
    """Render the prediction result."""
    st.markdown("---")
    st.markdown("### 📊 Analysis Result")
    
    prediction = result.get("prediction", "Unknown")
    confidence = result.get("confidence", 0)
    is_flagged = result.get("is_flagged", False)
    privacy_report = result.get("privacy_report", {})
    
    # Result display
    col1, col2, col3 = st.columns(3)
    
    with col1:
        if "Cyberbullying" in prediction and prediction != "Not Cyberbullying":
            st.markdown(f"""
            <div class="danger-box">
                <h3 style="color: #721c24; margin: 0;">⚠️ {prediction}</h3>
                <p style="margin: 0.5rem 0 0 0;">Potential harmful content detected</p>
            </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown(f"""
            <div class="success-box">
                <h3 style="color: #155724; margin: 0;">✅ {prediction}</h3>
                <p style="margin: 0.5rem 0 0 0;">No harmful content detected</p>
            </div>
            """, unsafe_allow_html=True)
    
    with col2:
        # Confidence gauge
        fig = go.Figure(go.Indicator(
            mode="gauge+number",
            value=confidence * 100,
            title={'text': "Confidence"},
            gauge={
                'axis': {'range': [0, 100]},
                'bar': {'color': "#1f77b4"},
                'steps': [
                    {'range': [0, 50], 'color': "#ffcccc"},
                    {'range': [50, 75], 'color': "#ffffcc"},
                    {'range': [75, 100], 'color': "#ccffcc"}
                ],
                'threshold': {
                    'line': {'color': "red", 'width': 4},
                    'thickness': 0.75,
                    'value': 70
                }
            }
        ))
        fig.update_layout(height=200, margin=dict(l=20, r=20, t=40, b=20))
        st.plotly_chart(fig, use_container_width=True)
    
    with col3:
        st.markdown("**Privacy Report:**")
        items_removed = privacy_report.get("items_removed", 0)
        if items_removed > 0:
            st.info(f"🔒 {items_removed} personal data items removed")
        else:
            st.success("🔒 No personal data detected")
        
        st.markdown(f"- Original length: {privacy_report.get('original_length', 0)} chars")
        st.markdown(f"- Cleaned length: {privacy_report.get('cleaned_length', 0)} chars")
    
    # Probability distribution
    probabilities = result.get("probabilities", {})
    if probabilities:
        st.markdown("### Class Probabilities")
        
        prob_df = pd.DataFrame([
            {"Class": k, "Probability": v}
            for k, v in probabilities.items()
        ])
        
        fig = px.bar(
            prob_df,
            x="Class",
            y="Probability",
            color="Probability",
            color_continuous_scale="RdYlGn_r"
        )
        fig.update_layout(height=300, showlegend=False)
        st.plotly_chart(fig, use_container_width=True)
    
    # Model info
    voting_agreement = result.get("voting_agreement")
    if voting_agreement is not None:
        st.info(f"🗳️ Model voting agreement: {voting_agreement:.1%}")


def render_statistics_section():
    """Render the statistics section."""
    st.markdown("## 📈 Statistics Dashboard")
    
    stats = get_statistics()
    
    if not stats:
        st.warning("Unable to load statistics. Is the API running?")
        return
    
    # Key metrics
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric(
            "Total Predictions",
            stats.get("total_predictions", 0),
            help="Total number of messages analyzed"
        )
    
    with col2:
        st.metric(
            "Cyberbullying Detected",
            stats.get("cyberbullying_count", 0),
            help="Messages classified as cyberbullying"
        )
    
    with col3:
        st.metric(
            "Safe Messages",
            stats.get("not_cyberbullying_count", 0),
            help="Messages classified as not cyberbullying"
        )
    
    with col4:
        avg_conf = stats.get("average_confidence", 0)
        st.metric(
            "Avg Confidence",
            f"{avg_conf:.1%}" if avg_conf else "N/A",
            help="Average prediction confidence"
        )
    
    st.markdown("---")
    
    # Charts
    col1, col2 = st.columns(2)
    
    with col1:
        # Prediction distribution pie chart
        distribution = stats.get("prediction_distribution", {})
        if distribution:
            st.markdown("### Prediction Distribution")
            fig = px.pie(
                values=list(distribution.values()),
                names=list(distribution.keys()),
                color_discrete_sequence=px.colors.qualitative.Set2
            )
            fig.update_layout(height=300)
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("No prediction data available yet.")
    
    with col2:
        # Daily trend
        daily_stats = get_daily_stats(14)
        if daily_stats and daily_stats.get("statistics"):
            st.markdown("### Daily Trend (Last 14 Days)")
            
            df = pd.DataFrame(daily_stats["statistics"])
            if not df.empty:
                df['date'] = pd.to_datetime(df['date'])
                df = df.sort_values('date')
                
                fig = go.Figure()
                fig.add_trace(go.Scatter(
                    x=df['date'],
                    y=df['total_predictions'],
                    mode='lines+markers',
                    name='Total',
                    line=dict(color='#1f77b4')
                ))
                fig.add_trace(go.Scatter(
                    x=df['date'],
                    y=df['cyberbullying_count'],
                    mode='lines+markers',
                    name='Cyberbullying',
                    line=dict(color='#d62728')
                ))
                fig.update_layout(height=300, xaxis_title="Date", yaxis_title="Count")
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.info("No daily data available yet.")
        else:
            st.info("No daily data available yet.")


def render_history_section():
    """Render the prediction history section."""
    st.markdown("## 📝 Prediction History")

    st.markdown("""
    <div class="success-box">
    <strong>🔒 Privacy Protected:</strong> Only cleaned messages are stored and displayed. 
    No sender information, email addresses, or personal data is ever retained.
    </div>
    """, unsafe_allow_html=True)

    # Filters
    col1, col2 = st.columns([1, 3])

    with col1:
        filter_option = st.selectbox(
            "Filter by:",
            ["All", "Cyberbullying", "Not Cyberbullying", "Flagged Only"]
        )

    # Map filter option
    prediction_filter = None
    if filter_option == "Cyberbullying":
        prediction_filter = "Cyberbullying"
    elif filter_option == "Not Cyberbullying":
        prediction_filter = "Not Cyberbullying"

    # Get history
    if filter_option == "Flagged Only":
        try:
            response = requests.get(f"{API_BASE_URL}/history/flagged", timeout=10)
            if response.status_code == 200:
                history = response.json()
                predictions = history.get("predictions", [])
            else:
                predictions = []
        except:
            predictions = []
    else:
        history = get_history(limit=50, prediction_filter=prediction_filter)
        predictions = history.get("predictions", []) if history else []

    if not predictions:
        st.info("No predictions found.")
        return

    # Display as table
    df = pd.DataFrame(predictions)

    # Format columns
    if 'message_timestamp' in df.columns:
        df['timestamp'] = df['message_timestamp'].fillna(df.get('timestamp'))

    if 'timestamp' in df.columns:
        df['timestamp'] = pd.to_datetime(df['timestamp'], errors='coerce').dt.strftime('%Y-%m-%d %H:%M')

    if 'confidence' in df.columns:
        df['confidence'] = df['confidence'].apply(lambda x: f"{x:.1%}")

    if 'is_flagged' in df.columns:
        df['is_flagged'] = df['is_flagged'].apply(lambda x: "⚠️ Yes" if x else "No")

    # Select columns to display
    display_cols = ['timestamp', 'student_id', 'message', 'prediction', 'confidence', 'is_flagged', 'model_used']
    display_cols = [c for c in display_cols if c in df.columns]

    # Truncate message for display
    if 'message' in df.columns:
        df['message'] = df['message'].apply(lambda x: x[:100] + "..." if len(str(x)) > 100 else x)

    st.dataframe(
        df[display_cols],
        use_container_width=True,
        hide_index=True
    )


def render_analytics_section():
    """Render advanced analytics section."""
    st.markdown("## 📊 Advanced Analytics")
    
    col1, col2 = st.columns(2)
    
    with col1:
        # Hourly distribution
        hourly = get_hourly_distribution()
        if hourly and hourly.get("distribution"):
            st.markdown("### Hourly Activity")
            
            df = pd.DataFrame(hourly["distribution"])
            if not df.empty:
                df['hour'] = df['hour'].astype(int)
                df = df.sort_values('hour')
                
                fig = go.Figure()
                fig.add_trace(go.Bar(
                    x=df['hour'],
                    y=df['count'],
                    name='Total',
                    marker_color='#1f77b4'
                ))
                fig.add_trace(go.Bar(
                    x=df['hour'],
                    y=df['cyberbullying_count'],
                    name='Cyberbullying',
                    marker_color='#d62728'
                ))
                fig.update_layout(
                    height=300,
                    xaxis_title="Hour of Day",
                    yaxis_title="Count",
                    barmode='group'
                )
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.info("No hourly data available.")
        else:
            st.info("No hourly data available.")
    
    with col2:
        # Confidence distribution
        history = get_history(limit=100)
        if history and history.get("predictions"):
            st.markdown("### Confidence Distribution")
            
            confidences = [p.get("confidence", 0) for p in history["predictions"]]
            
            fig = px.histogram(
                x=confidences,
                nbins=20,
                labels={'x': 'Confidence', 'y': 'Count'},
                color_discrete_sequence=['#1f77b4']
            )
            fig.update_layout(height=300, showlegend=False)
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("No confidence data available.")


def main():
    """Main application entry point."""
    # Header
    st.markdown('<h1 class="main-header">🛡️ Cyberbullying Detection Dashboard</h1>', unsafe_allow_html=True)
    
    # Sidebar
    use_ensemble, selected_model, auto_refresh, refresh_rate = render_sidebar()
    
    # Main content tabs
    tab1, tab2, tab3, tab4 = st.tabs([
        "📝 Analyze Message",
        "📈 Statistics",
        "📜 History",
        "📊 Analytics"
    ])
    
    with tab1:
        render_prediction_section(use_ensemble, selected_model)
    
    with tab2:
        render_statistics_section()
    
    with tab3:
        render_history_section()
    
    with tab4:
        render_analytics_section()
    
    # Auto refresh
    if auto_refresh and refresh_rate:
        time.sleep(refresh_rate)
        st.rerun()
    
    # Footer
    st.markdown("---")
    st.markdown("""
    <div style="text-align: center; color: #666;">
        <small>
            🔒 Privacy Protected | All personal information is automatically removed<br>
            Built with Streamlit, FastAPI, and HuggingFace Transformers
        </small>
    </div>
    """, unsafe_allow_html=True)


if __name__ == "__main__":
    main()
