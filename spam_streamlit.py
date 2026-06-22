import streamlit as st
import pickle
import time

# --- PAGE CONFIGURATION ---
st.set_page_config(
    page_title="Email Spam Detector",
    page_icon="✉️",
    layout="centered"
)

# --- CUSTOM LIGHT THEME (CSS) ---
st.markdown("""
    <style>
    /* Gradient Background */
    .stApp {
        background: linear-gradient(135deg, #f5f7fa 0%, #c3cfe2 100%);
        font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
    }
    
    /* Clean Main Card Container */
    .main-card {
        background-color: white;
        padding: 2.5rem;
        border-radius: 16px;
        box-shadow: 0 10px 30px rgba(0,0,0,0.05);
        margin-bottom: 2rem;
    }
    
    /* Headers */
    .main-title {
        color: #1e293b;
        font-weight: 800;
        text-align: center;
        margin-bottom: 0.5rem;
    }
    .subtitle {
        color: #64748b;
        text-align: center;
        margin-bottom: 2rem;
    }
    </style>
""", unsafe_allow_html=True)

# --- LOAD MODELS ---
@st.cache_resource
def load_assets():
    try:
        with open('spam_model.pkl', 'rb') as model_file:
            model = pickle.load(model_file)
        with open('vectorizer.pkl', 'rb') as vec_file:
            vectorizer = pickle.load(vec_file)
        return model, vectorizer
    except Exception as e:
        st.error(f"⚠️ **Error loading files:** {e}. Make sure you ran the pickle saving code in your notebook!")
        return None, None

model, vectorizer = load_assets()

# --- HEADER SECTION ---
st.markdown("<h1 class='main-title'>✉️ Smart Email Spam Detector</h1>", unsafe_allow_html=True)
st.markdown("<p class='subtitle'>Instant spam classification powered by Multinomial Naive Bayes</p>", unsafe_allow_html=True)

# --- MAIN INTERFACE ---
if model and vectorizer:
    with st.container():
        st.markdown("<div class='main-card'>", unsafe_allow_html=True)
        
        # User Input text area
        email_input = st.text_area(
            "Paste the content of the email below:",
            height=180,
            placeholder="e.g., Congratulations! You have won a free mobile. Call now..."
        )
        
        # Action Button Centered
        col1, col2, col3 = st.columns([1, 1.2, 1])
        with col2:
            predict_btn = st.button("✨ Analyze Text", use_container_width=True)
            
        st.markdown("</div>", unsafe_allow_html=True)

    # --- PREDICTION LOGIC ---
    if predict_btn:
        if not email_input.strip():
            st.warning("Please type or paste some text first!")
        else:
            with st.spinner("Processing token vectors..."):
                time.sleep(0.4) # Aesthetic delay for UI smooth feel
                
                # Transform using the exact CountVectorizer ('cv') loaded from file
                msg_vector = vectorizer.transform([email_input])
                
                # Predict using MultinomialNB model
                prediction = model.predict(msg_vector)[0]
                
            # Display Clean Custom Alert Results
            st.markdown("### 📊 Classification Output")
            if prediction == 1:
                st.error("🚨 **This looks like a SPAM email!**")
                st.toast("Spam content flagged.", icon="⚠️")
            else:
                st.success("✅ **This email looks SAFE (Ham).**")
                st.toast("Email is clear!", icon="🛡️")