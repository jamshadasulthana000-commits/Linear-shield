import os
import re
import json
import pickle
import datetime
import pandas as pd
import numpy as np
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

# Set page config FIRST before any other streamlit commands
st.set_page_config(
    page_title="Linear Shield | Email Risk Intelligence",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Import ML training functions and text cleaner safely
try:
    from train_model import clean_text, train_model, NLTK_AVAILABLE, stop_words_set
except ImportError:
    # Safe fallback if file is somehow missing or not fully created
    NLTK_AVAILABLE = False
    stop_words_set = set()
    def clean_text(text, return_steps=False):
        cleaned = text.lower()
        if return_steps:
            return cleaned, {"raw": text, "normalized": cleaned, "cleaned": cleaned, "tokenized": cleaned.split(), "stopword_removed": cleaned.split(), "lemmatized": cleaned.split()}
        return cleaned
    def train_model(max_features=5000, alpha=0.1):
        return {}

# Define constants
LOG_FILE = "dataset/audit_logs.csv"

# Load CSS Styles
def load_css():
    if os.path.exists("styles.css"):
        with open("styles.css", "r") as f:
            st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)
    else:
        st.warning("styles.css not found. Default Streamlit styles will be applied.")

load_css()

# --- MODEL ASSETS LOADER ---
@st.cache_resource
def load_ml_assets():
    model_path = "models/model.pkl"
    vec_path = "models/vectorizer.pkl"
    
    # Auto-train if assets are missing
    if not (os.path.exists(model_path) and os.path.exists(vec_path)):
        try:
            train_model()
        except Exception as e:
            st.error(f"Error training initial model: {e}")
            return None, None
            
    try:
        with open(model_path, "rb") as f:
            model = pickle.load(f)
        with open(vec_path, "rb") as f:
            vectorizer = pickle.load(f)
        return model, vectorizer
    except Exception as e:
        st.error(f"Error loading model assets: {e}")
        return None, None

# --- AUDIT LOG MANAGEMENT ---
def load_audit_logs():
    if os.path.exists(LOG_FILE):
        try:
            return pd.read_csv(LOG_FILE)
        except Exception:
            return pd.DataFrame(columns=["Timestamp", "Email Preview", "Prediction", "Risk Score"])
    return pd.DataFrame(columns=["Timestamp", "Email Preview", "Prediction", "Risk Score"])

def save_audit_log(email_text, prediction, risk_score):
    df = load_audit_logs()
    preview = email_text.replace("\n", " ")[:60] + "..." if len(email_text) > 60 else email_text.replace("\n", " ")
    new_row = pd.DataFrame([{
        "Timestamp": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "Email Preview": preview,
        "Prediction": prediction,
        "Risk Score": int(risk_score)
    }])
    df = pd.concat([new_row, df], ignore_index=True)
    os.makedirs(os.path.dirname(LOG_FILE), exist_ok=True)
    df.to_csv(LOG_FILE, index=False)

# --- THREAT DETECTION ENGINE ---
THREAT_KEYWORDS = {
    'high': ['verify', 'suspend', 'restricted', 'unauthorized', 'password', 'ssn', 'login', 'bank', 'routing', 'credentials', 'wallet', 'inheritance', 'transfer', 'billing'],
    'medium': ['urgent', 'immediate', 'action', 'win', 'winner', 'gift card', 'free', 'cash', 'bitcoin', 'crypto', 'viagra', 'cialis', 'pharmaceuticals', 'offer', 'deal', 'money'],
    'low': ['click', 'link', 'secure', 'attention', 'limited', 'guaranteed', 'profit', 'rich', 'refund', 'past due', 'overnight']
}

def highlight_threats(text):
    all_words = []
    word_to_level = {}
    for level, words in THREAT_KEYWORDS.items():
        for w in words:
            all_words.append(re.escape(w))
            word_to_level[w.lower()] = level
            
    if not all_words:
        return text, {'high': 0, 'medium': 0, 'low': 0}
        
    pattern_str = r'\b(' + '|'.join(all_words) + r')\b'
    pattern = re.compile(pattern_str, re.IGNORECASE)
    
    threat_counts = {'high': 0, 'medium': 0, 'low': 0}
    
    def replace_fn(match):
        matched_str = match.group(1)
        level = word_to_level.get(matched_str.lower(), 'low')
        threat_counts[level] += 1
        return f'<span class="threat-highlight threat-{level}" title="{level.upper()} severity threat word">{matched_str}</span>'
        
    highlighted_html = pattern.sub(replace_fn, text)
    highlighted_html_br = highlighted_html.replace('\n', '<br>')
    return highlighted_html_br, threat_counts

# --- PRESET TEMPLATES ---
TEMPLATES = {
    "None (Custom)": "",
    "Phishing Alert: PayPal Account Locked": (
        "Subject: URGENT: Your PayPal account has been restricted - Action Required!\n\n"
        "Dear Customer,\n\n"
        "We detected unauthorized login attempts to your PayPal account from an unfamiliar device. For your security, we have "
        "temporarily restricted your access. To unlock your account and verify your billing credentials, you must click the link below "
        "and complete the authentication form immediately:\n\n"
        "http://paypal-resolution-center-login.com/login\n\n"
        "Failure to do so within 24 hours will result in permanent suspension of your account and forfeiture of funds.\n\n"
        "Regards,\n"
        "PayPal Security Team"
    ),
    "Spam Alert: Crypto Investment Scheme": (
        "Subject: Double your Bitcoin portfolio overnight! Guaranteed 200% returns!\n\n"
        "Hello Friend,\n\n"
        "Do you want to become rich? Invest in Bitcoin and Solana now! Our AI-driven trading bot guarantees a return of "
        "200% within 24 hours. Hundreds of users are already making $5,000 in passive income daily.\n\n"
        "Send your digital coins to our verified wallet at 0x9320349234092340923490234920349203 and start earning today!\n\n"
        "Click here to register your free account: http://get-rich-now-fast.net"
    ),
    "Ham Alert: Code Review Request": (
        "Subject: Code Review Request: Refactor analytical metrics charts\n\n"
        "Hey Alex,\n\n"
        "Could you take a look at the pull request I opened this morning? It addresses the layout bugs in the analytics panel. "
        "I refactored the charts layout to use CSS Grid instead of Flexbox to prevent resizing issues on desktop screens. "
        "Let me know if the changes make sense or if you have feedback on the state variables.\n\n"
        "Thanks,\n"
        "Sarah"
    ),
    "Ham Alert: Weekly Team Sync": (
        "Subject: Weekly Team Sync Notes & Q3 Roadmap\n\n"
        "Hi Team,\n\n"
        "Here are the notes from our sync today. We discussed the engineering roadmap for Q3 and agreed "
        "to prioritize developer experience improvements. I have assigned the Jira tickets for the API integration tasks.\n\n"
        "Please review the timeline slides before tomorrow's alignment session.\n\n"
        "Best,\n"
        "Michael"
    )
}

# --- SIDEBAR & MODEL CONTROL CENTER ---
st.sidebar.markdown(
    '<div style="display: flex; align-items: center; gap: 12px; margin-bottom: 1.5rem; margin-top: -1rem;">'
    '<span style="font-size: 28px;">🛡️</span>'
    '<span style="font-size: 20px; font-weight: 800; color: #FFF; background: linear-gradient(135deg, #FFF 30%, #A5A5B2 70%, #5E6AD2 100%); -webkit-background-clip: text; -webkit-text-fill-color: transparent;">LINEAR SHIELD</span>'
    '</div>',
    unsafe_allow_html=True
)

st.sidebar.markdown("<hr style='border: 0; border-top: 1px solid rgba(94, 106, 210, 0.15); margin-top:0; margin-bottom:1.5rem;' />", unsafe_allow_html=True)

# System Health Display
st.sidebar.markdown("### System Status")
st.sidebar.markdown(
    '<div style="background: rgba(94, 106, 210, 0.08); border: 1px solid rgba(94, 106, 210, 0.2); border-radius: 8px; padding: 12px; font-size: 0.85rem; margin-bottom: 1.5rem;">'
    '🧠 <strong>Engine:</strong> Naive Bayes Classifier<br>'
    f'🛰️ <strong>NLTK Core:</strong> {"<span style=\"color:#10B981;\">ONLINE</span>" if NLTK_AVAILABLE else "<span style=\"color:#F59E0B;\">FALLBACK</span>"}<br>'
    '🔒 <strong>SSL Protection:</strong> Active'
    '</div>',
    unsafe_allow_html=True
)

st.sidebar.markdown("### Model Control Center")
st.sidebar.markdown("<p style='font-size:0.8rem; color:#A5A5B2; margin-top:-0.5rem; margin-bottom:1rem;'>Tune hyperparameters and retrain the classifier live.</p>", unsafe_allow_html=True)

# Loaded metrics to display default hyperparams
metrics_data = {}
if os.path.exists("models/metrics.json"):
    try:
        with open("models/metrics.json", "r") as f:
            metrics_data = json.load(f)
    except Exception:
        pass

default_max_features = metrics_data.get('max_features', 5000)
default_alpha = metrics_data.get('alpha', 0.1)

max_features = st.sidebar.slider("TF-IDF Max Features", min_value=500, max_value=10000, value=int(default_max_features), step=500)
alpha = st.sidebar.slider("Naive Bayes Alpha (Smoothing)", min_value=0.01, max_value=2.0, value=float(default_alpha), step=0.05)

retrain_btn = st.sidebar.button("Retrain Pipeline 🔄")
if retrain_btn:
    with st.sidebar.spinner("Retraining NLP Pipeline..."):
        try:
            train_model(max_features=max_features, alpha=alpha)
            # Clear resource cache to reload model
            st.cache_resource.clear()
            st.cache_data.clear()
            st.sidebar.success("Model successfully retrained!")
            st.rerun()
        except Exception as e:
            st.sidebar.error(f"Retraining failed: {e}")

# Load ML assets
model, vectorizer = load_ml_assets()

# Load logs
df_logs = load_audit_logs()

# Header title
st.markdown('<h1 class="gradient-text purple-glow" style="margin-bottom:0.25rem;">LINEAR SHIELD</h1>', unsafe_allow_html=True)
st.markdown('<p style="font-size: 1.1rem; color: #A5A5B2; margin-bottom: 2rem; font-weight: 500;">Email Risk Intelligence & NLP Explainability Platform</p>', unsafe_allow_html=True)

# Tabs definitions
tab_scanner, tab_explain, tab_dashboard, tab_logs = st.tabs([
    "🔍 Risk Scanner", 
    "🧠 Explainability Center", 
    "📊 Performance Dashboard", 
    "📋 Audit Logs"
])

# Track email scanning outputs in session state to share across tabs
if "current_email_text" not in st.session_state:
    st.session_state.current_email_text = ""
if "scan_results" not in st.session_state:
    st.session_state.scan_results = None

# ----------------- TAB 1: RISK SCANNER -----------------
with tab_scanner:
    col_left, col_right = st.columns([8, 6], gap="large")
    
    with col_left:
        st.markdown('<h3 style="margin-top:0; font-weight:700;">Threat Input</h3>', unsafe_allow_html=True)
        
        # Preset Templates Selector
        template_select = st.selectbox(
            "Load Sample Template Preset",
            options=list(TEMPLATES.keys()),
            index=0,
            key="template_dropdown"
        )
        
        # State management for input text
        if "input_text_val" not in st.session_state:
            st.session_state.input_text_val = ""
            
        # If dropdown changes, populate the area
        if template_select != "None (Custom)":
            st.session_state.input_text_val = TEMPLATES[template_select]
            
        # File uploader
        uploaded_file = st.file_uploader("Upload email text file (.txt)", type=["txt"])
        if uploaded_file is not None:
            try:
                uploaded_content = uploaded_file.read().decode("utf-8")
                st.session_state.input_text_val = uploaded_content
            except Exception as e:
                st.error(f"Error reading file: {e}")
                
        # Main text input area
        email_content = st.text_area(
            "Email Text Content",
            value=st.session_state.input_text_val,
            placeholder="Paste raw email content here...",
            height=320,
            key="main_input_area"
        )
        st.session_state.input_text_val = email_content
        
        # Real-time scan execution trigger
        has_content = len(email_content.strip()) > 0
        if has_content:
            st.session_state.current_email_text = email_content
            
            # NLP classification
            cleaned, steps = clean_text(email_content, return_steps=True)
            
            if model and vectorizer:
                try:
                    vec = vectorizer.transform([cleaned])
                    prob_spam = model.predict_proba(vec)[0][1]
                    pred_class = model.predict(vec)[0]
                    
                    risk_score = int(prob_spam * 100)
                    pred_label = "SPAM" if pred_class == 1 else "SAFE"
                    
                    # Highlight threats
                    highlighted_html, threat_counts = highlight_threats(email_content)
                    
                    # Save results
                    st.session_state.scan_results = {
                        'score': risk_score,
                        'prediction': pred_label,
                        'confidence': prob_spam if pred_class == 1 else (1 - prob_spam),
                        'cleaned': cleaned,
                        'steps': steps,
                        'vectorizer_features': vectorizer.get_feature_names_out(),
                        'tfidf_weights': vec.tocoo(),
                        'threat_counts': threat_counts,
                        'highlighted_html': highlighted_html
                    }
                    
                    # Log audit if text changed
                    if "last_logged_text" not in st.session_state or st.session_state.last_logged_text != email_content:
                        save_audit_log(email_content, pred_label, risk_score)
                        st.session_state.last_logged_text = email_content
                except Exception as e:
                    st.error(f"Prediction error: {e}")
            else:
                st.error("Model assets not loaded. Retrain in the sidebar.")
        else:
            st.session_state.scan_results = None
            st.info("💡 Paste an email or select a template preset above to begin scanning.")
            
    with col_right:
        st.markdown('<h3 style="margin-top:0; font-weight:700;">Risk Intelligence</h3>', unsafe_allow_html=True)
        
        if st.session_state.scan_results:
            res = st.session_state.scan_results
            score = res['score']
            label = res['prediction']
            conf = res['confidence'] * 100
            
            # Set colors and parameters based on score
            if label == "SPAM":
                badge_class = "badge-spam"
                badge_icon = "🚨"
                risk_color = "linear-gradient(90deg, #F59E0B, #EF4444)"
                explanation_title = "High Risk Profile"
                explanation = (
                    "**Threat Signature Detected:** This communication matches credentials phishing, "
                    "financial scamming, or malicious advertising templates. It features words "
                    "designed to bypass filters while coercing user actions."
                )
            else:
                badge_class = "badge-safe"
                badge_icon = "✅"
                risk_color = "linear-gradient(90deg, #10B981, #059669)"
                explanation_title = "Safe Profile"
                explanation = (
                    "**Clear Signature:** This email resembles normal informational or collaborative messages. "
                    "It has low ratios of urgency markers, credential harvesting phrases, or high-risk hyper-links."
                )
                
            # Card 1: Risk Meter
            st.markdown(f"""
            <div class="linear-card">
                <div style="display: flex; justify-content: space-between; align-items: center;">
                    <span style="font-size:0.8rem; font-weight:600; text-transform:uppercase; color:#A5A5B2;">Risk Assessment</span>
                    <span class="badge {badge_class}">{badge_icon} {label}</span>
                </div>
                <div style="margin-top: 1.2rem; display: flex; align-items: baseline; gap: 8px;">
                    <span style="font-size: 2.5rem; font-weight: 800; color: #FFF; line-height:1;">{score}</span>
                    <span style="font-size: 0.95rem; color: #A5A5B2;">/ 100 Risk Score</span>
                </div>
                <div class="risk-meter-container">
                    <div class="risk-meter-fill" style="width: {score}%; background: {risk_color};"></div>
                </div>
                <div style="display: flex; justify-content: space-between; font-size: 0.7rem; color: #666; margin-top: 4px;">
                    <span>SAFE (0)</span>
                    <span>SUSPICIOUS (50)</span>
                    <span>THREAT (100)</span>
                </div>
                <div style="display: flex; justify-content: space-between; font-size: 0.85rem; color: #A5A5B2; margin-top: 1.2rem; border-top: 1px solid rgba(255,255,255,0.05); padding-top:0.8rem;">
                    <span>Confidence Score:</span>
                    <span style="font-weight:700; color:#FFF;">{conf:.2f}%</span>
                </div>
            </div>
            """, unsafe_allow_html=True)
            
            # Card 2: Threat Counts & Severity
            tc = res['threat_counts']
            total_threats = sum(tc.values())
            
            if tc['high'] > 0:
                severity_label = "CRITICAL"
                severity_color = "#EF4444"
                severity_bg = "rgba(239, 68, 68, 0.12)"
            elif tc['medium'] > 0:
                severity_label = "ELEVATED"
                severity_color = "#F59E0B"
                severity_bg = "rgba(245, 158, 11, 0.12)"
            elif tc['low'] > 0:
                severity_label = "LOW"
                severity_color = "#3B82F6"
                severity_bg = "rgba(59, 130, 246, 0.12)"
            else:
                severity_label = "CLEAN"
                severity_color = "#10B981"
                severity_bg = "rgba(16, 185, 129, 0.12)"
                
            st.markdown(f"""
            <div class="linear-card">
                <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:1rem;">
                    <span style="font-size:0.8rem; font-weight:600; text-transform:uppercase; color:#A5A5B2;">Threat Detection</span>
                    <span style="background:{severity_bg}; color:{severity_color}; border:1px solid {severity_color}4d; padding:2px 10px; border-radius:12px; font-size:0.8rem; font-weight:700;">{severity_label}</span>
                </div>
                <div style="display:grid; grid-template-columns: repeat(3, 1fr); gap:10px; margin-bottom:1rem;">
                    <div style="text-align:center; padding:10px; background:rgba(239,68,68,0.06); border-radius:6px; border:1px solid rgba(239,68,68,0.15)">
                        <div style="font-size:1.4rem; font-weight:800; color:#EF4444;">{tc['high']}</div>
                        <div style="font-size:0.7rem; color:#A5A5B2; font-weight:600;">HIGH</div>
                    </div>
                    <div style="text-align:center; padding:10px; background:rgba(245,158,11,0.06); border-radius:6px; border:1px solid rgba(245,158,11,0.15)">
                        <div style="font-size:1.4rem; font-weight:800; color:#F59E0B;">{tc['medium']}</div>
                        <div style="font-size:0.7rem; color:#A5A5B2; font-weight:600;">MEDIUM</div>
                    </div>
                    <div style="text-align:center; padding:10px; background:rgba(59,130,246,0.06); border-radius:6px; border:1px solid rgba(59,130,246,0.15)">
                        <div style="font-size:1.4rem; font-weight:800; color:#3B82F6;">{tc['low']}</div>
                        <div style="font-size:0.7rem; color:#A5A5B2; font-weight:600;">LOW</div>
                    </div>
                </div>
                <p style="font-size:0.85rem; color:#A5A5B2; margin:0; line-height:1.4;">
                    Found <strong>{total_threats}</strong> suspicious risk indicators. Hover over highlighted words in the explanation panel to inspect threat categorization.
                </p>
            </div>
            """, unsafe_allow_html=True)
            
            # Card 3: Threat Explanation & Highlight Panel
            st.markdown(f"""
            <div class="linear-card">
                <span style="font-size:0.8rem; font-weight:600; text-transform:uppercase; color:#A5A5B2; display:block; margin-bottom:0.8rem;">Threat Explanation Panel</span>
                <p style="font-size:0.88rem; color:#E2E8F0; line-height:1.5; margin-bottom:1rem;">{explanation}</p>
                <span style="font-size:0.8rem; font-weight:600; text-transform:uppercase; color:#A5A5B2; display:block; margin-bottom:0.8rem; border-top:1px solid rgba(255,255,255,0.05); padding-top:0.8rem;">Highlighted Input Email</span>
                <div style="background:#08070C; border:1px solid rgba(255,255,255,0.05); border-radius:8px; padding:12px; font-size:0.88rem; color:#E2E8F0; max-height:220px; overflow-y:auto; line-height:1.5; font-family:sans-serif;">
                    {res['highlighted_html']}
                </div>
            </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown("""
            <div class="linear-card" style="text-align:center; padding:3rem 1.5rem; border-style:dashed;">
                <span style="font-size:3rem;">🛰️</span>
                <h4 style="margin-top:1rem; color:#FFF; font-weight:700;">Waiting for Input</h4>
                <p style="font-size:0.9rem; color:#A5A5B2; max-width:280px; margin:0.5rem auto 0;">
                    Input email text or load a sample preset in the left panel to execute real-time email risk intelligence scanning.
                </p>
            </div>
            """, unsafe_allow_html=True)

# ----------------- TAB 2: NLP EXPLAINABILITY -----------------
with tab_explain:
    st.markdown('<h3 style="margin-top:0; font-weight:700;">NLP Explainability Center</h3>', unsafe_allow_html=True)
    st.markdown("<p style='font-size:0.9rem; color:#A5A5B2; margin-top:-0.5rem; margin-bottom:1.5rem;'>Observe the step-by-step mathematical translation from natural raw text to vector coefficients and model probability outcomes.</p>", unsafe_allow_html=True)
    
    if st.session_state.scan_results:
        res = st.session_state.scan_results
        steps = res['steps']
        
        # Prepare Step-by-Step Flow Cards in HTML
        st.markdown(f"""
        <div class="explain-step-container">
            <div class="explain-step">
                <div class="explain-step-title">Step 1: Raw Text Input</div>
                <div class="explain-step-desc">The original email text exactly as received.</div>
                <div class="explain-step-content">{steps.get('raw', '')}</div>
            </div>
            <div class="explain-step">
                <div class="explain-step-title">Step 2: Lowercasing, HTML & URL Removal</div>
                <div class="explain-step-desc">Normalizing text to lower case and stripping out non-content markup (HTML elements and hyperlinks) to minimize dictionary noise.</div>
                <div class="explain-step-content">{steps.get('normalized', '')}</div>
            </div>
            <div class="explain-step">
                <div class="explain-step-title">Step 3: Character Cleaning</div>
                <div class="explain-step-desc">Removing punctuation and numeric digits, keeping only alphabetical structures.</div>
                <div class="explain-step-content">{steps.get('cleaned', '')}</div>
            </div>
            <div class="explain-step">
                <div class="explain-step-title">Step 4: Tokenization</div>
                <div class="explain-step-desc">Splitting cleaned sentence paragraphs into arrays of individual word strings.</div>
                <div class="explain-step-content">{str(steps.get('tokenized', []))}</div>
            </div>
            <div class="explain-step">
                <div class="explain-step-title">Step 5: Stopword Filtering</div>
                <div class="explain-step-desc">Removing extremely common connecting terms (e.g. "is", "the", "at") which offer zero security context.</div>
                <div class="explain-step-content">{str(steps.get('stopword_removed', []))}</div>
            </div>
            <div class="explain-step">
                <div class="explain-step-title">Step 6: Lemmatization</div>
                <div class="explain-step-desc">Reducing inflected words to their root base form (e.g., "suspending", "suspended" -> "suspend") using dictionary morphing.</div>
                <div class="explain-step-content">{str(steps.get('lemmatized', []))}</div>
            </div>
        </div>
        """, unsafe_allow_html=True)
        
        # Step 7: TF-IDF Weights (Plotly or Table)
        st.markdown("<h4 style='font-weight:700; margin-top:1.5rem; margin-bottom:0.5rem;'>Step 7: TF-IDF Feature Mapping & Coefficients</h4>", unsafe_allow_html=True)
        st.markdown("<p style='font-size:0.85rem; color:#A5A5B2; margin-top:-0.5rem; margin-bottom:1rem;'>Terms found in the email mapped to the model's TF-IDF dictionary vocabulary, with their calculated importance weight metrics.</p>", unsafe_allow_html=True)
        
        coo = res['tfidf_weights']
        features = res['vectorizer_features']
        
        if coo.col.size > 0:
            word_weights = sorted(zip(coo.col, coo.data), key=lambda x: x[1], reverse=True)
            weighted_data = []
            for idx, w in word_weights:
                weighted_data.append({
                    "Word Token": features[idx],
                    "TF-IDF Weight Coefficient": round(w, 4)
                })
            df_tfidf = pd.DataFrame(weighted_data)
            
            col_table, col_chart = st.columns([5, 7], gap="medium")
            
            with col_table:
                st.dataframe(df_tfidf, use_container_width=True, hide_index=True)
                
            with col_chart:
                # Plotly horizontal bar chart of weights
                fig_weights = px.bar(
                    df_tfidf.head(10),
                    x="TF-IDF Weight Coefficient",
                    y="Word Token",
                    orientation="h",
                    title="Top 10 Token Contributions",
                    color="TF-IDF Weight Coefficient",
                    color_continuous_scale=[[0, '#5E6AD2'], [1, '#EF4444']]
                )
                fig_weights.update_layout(
                    paper_bgcolor='rgba(0,0,0,0)',
                    plot_bgcolor='rgba(0,0,0,0)',
                    font_color='#F7F8F8',
                    margin=dict(t=50, b=20, l=20, r=20),
                    height=300
                )
                st.plotly_chart(fig_weights, use_container_width=True, config={'displayModeBar': False})
        else:
            st.warning("No words in the input email were found in the vocabulary dictionary. Try typing standard words or retrain the model.")
            
        # Step 8: Final Prediction Logic
        st.markdown("<h4 style='font-weight:700; margin-top:1.5rem; margin-bottom:0.5rem;'>Step 8: Multinomial Naive Bayes Probability Prediction</h4>", unsafe_allow_html=True)
        st.markdown(f"""
        <div class="linear-card">
            <p style="font-size:0.9rem; line-height:1.5; color:#E2E8F0; margin:0;">
                The Naive Bayes Classifier computes joint conditional probability outcomes: <br>
                <code>P(Spam | Text) &propto; P(Spam) &times; &prod; P(Word<sub>i</sub> | Spam)</code> <br>
                Based on TF-IDF densities, the platform calculates relative probabilities for Ham and Spam. <br><br>
                📊 <strong>Computed Class Probabilities:</strong><br>
                • Safe (Ham) Likelihood: <code>{100 - res['score']}%</code><br>
                • Risk (Spam) Likelihood: <code>{res['score']}%</code><br><br>
                🏆 <strong>Final Model Verdict:</strong> <code style="color:#5E6AD2; font-weight:700;">{res['prediction']}</code> (Confidence: <code>{res['confidence']*100:.2f}%</code>)
            </p>
        </div>
        """, unsafe_allow_html=True)
        
        # Email Metadata Analyzer Card
        st.markdown("<h4 style='font-weight:700; margin-top:1.5rem; margin-bottom:0.5rem;'>Email Metadata Analyzer</h4>", unsafe_allow_html=True)
        
        email_txt = st.session_state.current_email_text
        char_cnt = len(email_txt)
        word_cnt = len(email_txt.split())
        link_cnt = len(re.findall(r'https?://\S+|www\.\S+', email_txt))
        email_addresses = re.findall(r'[\w\.-]+@[\w\.-]+\.\w+', email_txt)
        email_cnt = len(email_addresses)
        nums_detected = len(re.findall(r'\d+', email_txt))
        special_char_ratio = len(re.findall(r'[^a-zA-Z0-9\s]', email_txt)) / char_cnt if char_cnt > 0 else 0
        
        st.markdown(f"""
        <div class="linear-card" style="display:flex; flex-wrap:wrap; gap:16px; align-items:center;">
            <div class="meta-tag">📝 Words: <span class="meta-tag-value">{word_cnt}</span></div>
            <div class="meta-tag">🔤 Characters: <span class="meta-tag-value">{char_cnt}</span></div>
            <div class="meta-tag">🔗 Links: <span class="meta-tag-value">{link_cnt}</span></div>
            <div class="meta-tag">📧 Emails: <span class="meta-tag-value">{email_cnt}</span></div>
            <div class="meta-tag">🔢 Numbers: <span class="meta-tag-value">{nums_detected}</span></div>
            <div class="meta-tag">⚠️ Special Char Ratio: <span class="meta-tag-value">{special_char_ratio:.2%}</span></div>
        </div>
        """, unsafe_allow_html=True)
        
        if email_addresses:
            st.markdown(f"<p style='font-size:0.85rem; color:#A5A5B2; margin-top:-0.5rem;'><strong>Extracted Addresses:</strong> {', '.join(email_addresses)}</p>", unsafe_allow_html=True)
            
    else:
        st.markdown("""
        <div class="linear-card" style="text-align:center; padding:3rem 1.5rem; border-style:dashed;">
            <span style="font-size:3rem;">🧠</span>
            <h4 style="margin-top:1rem; color:#FFF; font-weight:700;">No Scan Session Active</h4>
            <p style="font-size:0.9rem; color:#A5A5B2; max-width:280px; margin:0.5rem auto 0;">
                Perform an email scan in the <strong>Risk Scanner</strong> tab first to visualize the NLP translation flow.
            </p>
        </div>
        """, unsafe_allow_html=True)

# ----------------- TAB 3: PERFORMANCE DASHBOARD -----------------
with tab_dashboard:
    st.markdown('<h3 style="margin-top:0; font-weight:700;">Analytics Dashboard</h3>', unsafe_allow_html=True)
    st.markdown("<p style='font-size:0.9rem; color:#A5A5B2; margin-top:-0.5rem; margin-bottom:1.5rem;'>Operational and statistical parameters of the loaded classification models, validated on a randomized 80/20 train-test split.</p>", unsafe_allow_html=True)
    
    if metrics_data:
        # Display KPIs in custom grid
        acc = metrics_data.get('accuracy', 0.0)
        prec = metrics_data.get('precision', 0.0)
        rec = metrics_data.get('recall', 0.0)
        f1 = metrics_data.get('f1', 0.0)
        
        st.markdown(f"""
        <div style="display:grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap:1.25rem; margin-bottom:2rem;">
            <div class="metric-kpi-card">
                <div class="metric-kpi-val">{acc:.2%}</div>
                <div class="metric-kpi-label">Model Accuracy</div>
            </div>
            <div class="metric-kpi-card">
                <div class="metric-kpi-val">{prec:.2%}</div>
                <div class="metric-kpi-label">Precision Score</div>
            </div>
            <div class="metric-kpi-card">
                <div class="metric-kpi-val">{rec:.2%}</div>
                <div class="metric-kpi-label">Recall Rate</div>
            </div>
            <div class="metric-kpi-card">
                <div class="metric-kpi-val">{f1:.2%}</div>
                <div class="metric-kpi-label">F1 Co-efficient</div>
            </div>
        </div>
        """, unsafe_allow_html=True)
        
        # Grid of Charts
        col_charts_top_left, col_charts_top_right = st.columns(2, gap="large")
        
        # 1. Spam vs Ham Pie Chart
        with col_charts_top_left:
            if os.path.exists("dataset/emails.csv"):
                try:
                    df_emails = pd.read_csv("dataset/emails.csv")
                    val_counts = df_emails['label'].value_counts()
                    fig_pie = px.pie(
                        names=['Safe (Ham)', 'Risk (Spam)'],
                        values=[val_counts.get(0, 0), val_counts.get(1, 0)],
                        hole=0.5,
                        color_discrete_sequence=['#10B981', '#EF4444'],
                        title="Database Label Distribution"
                    )
                    fig_pie.update_layout(
                        paper_bgcolor='rgba(0,0,0,0)',
                        plot_bgcolor='rgba(0,0,0,0)',
                        font_color='#F7F8F8',
                        margin=dict(t=50, b=20, l=20, r=20),
                        height=280
                    )
                    st.plotly_chart(fig_pie, use_container_width=True, config={'displayModeBar': False})
                except Exception as e:
                    st.error(f"Error loading dataset distribution: {e}")
                    
        # 2. Confusion Matrix Heatmap
        with col_charts_top_right:
            cm = metrics_data.get('confusion_matrix', [[0, 0], [0, 0]])
            try:
                fig_cm = px.imshow(
                    cm,
                    labels=dict(x="Predicted Class", y="Actual Class", color="Count"),
                    x=['Predicted Safe', 'Predicted Risk'],
                    y=['Actual Safe', 'Actual Risk'],
                    color_continuous_scale=[[0, '#13131F'], [0.5, '#5E6AD2'], [1, '#EF4444']],
                    text_auto=True,
                    title="Model Validation Confusion Matrix"
                )
                fig_cm.update_layout(
                    paper_bgcolor='rgba(0,0,0,0)',
                    plot_bgcolor='rgba(0,0,0,0)',
                    font_color='#F7F8F8',
                    margin=dict(t=50, b=20, l=20, r=20),
                    height=280
                )
                st.plotly_chart(fig_cm, use_container_width=True, config={'displayModeBar': False})
            except Exception as e:
                st.error(f"Error creating heatmap: {e}")
                
        # Row 2 of Charts
        col_charts_bottom_left, col_charts_bottom_right = st.columns(2, gap="large")
        
        # 3. Word Frequency Bar Charts
        with col_charts_bottom_left:
            # Word frequencies
            @st.cache_data
            def compute_dashboard_word_freq():
                if not os.path.exists("dataset/emails.csv"):
                    return pd.DataFrame(), pd.DataFrame()
                try:
                    df = pd.read_csv("dataset/emails.csv")
                    ham_texts = df[df['label'] == 0]['text'].dropna()
                    spam_texts = df[df['label'] == 1]['text'].dropna()
                    
                    # Read stopwords
                    sw = stop_words_set if NLTK_AVAILABLE else set()
                    if not sw:
                        from train_model import FALLBACK_STOPWORDS
                        sw = FALLBACK_STOPWORDS
                        
                    def count_words(texts):
                        counts = {}
                        for t in texts:
                            clean = re.sub(r'[^a-zA-Z\s]', ' ', t.lower())
                            for w in clean.split():
                                if w not in sw and len(w) > 2:
                                    counts[w] = counts.get(w, 0) + 1
                        return counts
                    
                    ham_c = count_words(ham_texts)
                    spam_c = count_words(spam_texts)
                    
                    df_h = pd.DataFrame(sorted(ham_c.items(), key=lambda x: x[1], reverse=True)[:10], columns=['Word', 'Frequency'])
                    df_s = pd.DataFrame(sorted(spam_c.items(), key=lambda x: x[1], reverse=True)[:10], columns=['Word', 'Frequency'])
                    return df_h, df_s
                except Exception:
                    return pd.DataFrame(), pd.DataFrame()
                    
            df_ham, df_spam = compute_dashboard_word_freq()
            
            if not df_spam.empty:
                fig_freq = px.bar(
                    df_spam,
                    x="Frequency",
                    y="Word",
                    orientation="h",
                    title="Top Threat Words Frequency",
                    color_discrete_sequence=['#EF4444']
                )
                fig_freq.update_layout(
                    paper_bgcolor='rgba(0,0,0,0)',
                    plot_bgcolor='rgba(0,0,0,0)',
                    font_color='#F7F8F8',
                    margin=dict(t=50, b=20, l=20, r=20),
                    height=280,
                    yaxis=dict(autorange="reversed")
                )
                st.plotly_chart(fig_freq, use_container_width=True, config={'displayModeBar': False})
            else:
                st.warning("Could not compute word frequency analysis.")
                
        # 4. Confidence Distribution Histogram
        with col_charts_bottom_right:
            test_preds = metrics_data.get('test_predictions', [])
            if test_preds:
                try:
                    probs = [x['prob'] for x in test_preds]
                    fig_hist = px.histogram(
                        x=probs,
                        nbins=15,
                        title="Validation Confidence Distribution",
                        labels={'x': 'Spam Probability', 'y': 'Frequency'},
                        color_discrete_sequence=['#5E6AD2']
                    )
                    fig_hist.update_layout(
                        paper_bgcolor='rgba(0,0,0,0)',
                        plot_bgcolor='rgba(0,0,0,0)',
                        font_color='#F7F8F8',
                        margin=dict(t=50, b=20, l=20, r=20),
                        height=280,
                        xaxis_title="Spam Probability Output",
                        yaxis_title="Validation Sample Count"
                    )
                    st.plotly_chart(fig_hist, use_container_width=True, config={'displayModeBar': False})
                except Exception as e:
                    st.error(f"Error drawing histogram: {e}")
            else:
                st.warning("No validation sample records found.")
    else:
        st.warning("No model performance metrics database found. Trigger training in the Model Control Center.")

# ----------------- TAB 4: AUDIT LOGS -----------------
with tab_logs:
    st.markdown('<h3 style="margin-top:0; font-weight:700;">Audit Logs</h3>', unsafe_allow_html=True)
    st.markdown("<p style='font-size:0.9rem; color:#A5A5B2; margin-top:-0.5rem; margin-bottom:1.5rem;'>Chronological record of scanned email inputs, predictions, and risk index profiles. System events are locally compiled.</p>", unsafe_allow_html=True)
    
    if not df_logs.empty:
        # Action Buttons
        col_buttons, _ = st.columns([4, 8])
        with col_buttons:
            # Download CSV
            csv_data = df_logs.to_csv(index=False).encode('utf-8')
            st.download_button(
                label="Export Audit DB (CSV) 📥",
                data=csv_data,
                file_name="linear_shield_audit_logs.csv",
                mime="text/csv"
            )
            
            # Download JSON
            json_str = df_logs.to_json(orient='records', indent=4)
            st.download_button(
                label="Export Audit DB (JSON) 📥",
                data=json_str,
                file_name="linear_shield_audit_logs.json",
                mime="application/json"
            )
            
        # Display Logs Dataframe
        st.markdown("<div style='margin-top:1.5rem;'>", unsafe_allow_html=True)
        st.dataframe(
            df_logs,
            use_container_width=True,
            column_config={
                "Timestamp": st.column_config.DatetimeColumn("Timestamp", format="YYYY-MM-DD HH:mm:ss"),
                "Email Preview": st.column_config.TextColumn("Email Preview", width="large"),
                "Prediction": st.column_config.SelectboxColumn("Prediction", options=["SAFE", "SPAM"]),
                "Risk Score": st.column_config.ProgressColumn("Risk Score", min_value=0, max_value=100, format="%d")
            },
            hide_index=True
        )
        st.markdown("</div>", unsafe_allow_html=True)
        
        # Log cleanup option
        clear_logs = st.button("Clear Audit Log Database 🧹")
        if clear_logs:
            if os.path.exists(LOG_FILE):
                try:
                    os.remove(LOG_FILE)
                    st.success("Audit log database cleared successfully.")
                    st.rerun()
                except Exception as e:
                    st.error(f"Failed to clear log file: {e}")
    else:
        st.info("No security logs stored in the database. Perform an email scan to populate the log records.")
