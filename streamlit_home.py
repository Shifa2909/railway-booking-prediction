import streamlit as st

# Page configuration
st.set_page_config(
    page_title="Railway Booking Predictor",
    page_icon="🚂",
    layout="wide"
)

# Custom CSS
st.markdown("""
<style>
    .main-title {
        text-align: center;
        color: #1f77b4;
        font-size: 3rem;
        margin-bottom: 1rem;
    }
    .subtitle {
        text-align: center;
        color: #555;
        font-size: 1.2rem;
        margin-bottom: 3rem;
    }
    .feature-card {
        padding: 2rem;
        border-radius: 10px;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        text-align: center;
        height: 100%;
        cursor: pointer;
        transition: transform 0.3s;
    }
    .feature-card:hover {
        transform: translateY(-5px);
    }
    .feature-icon {
        font-size: 4rem;
        margin-bottom: 1rem;
    }
    .feature-title {
        font-size: 1.5rem;
        font-weight: bold;
        margin-bottom: 1rem;
    }
    .feature-desc {
        font-size: 1rem;
        opacity: 0.9;
    }
</style>
""", unsafe_allow_html=True)

def main():
    # Title
    st.markdown('<h1 class="main-title">🚂 Railway Booking Predictor</h1>', unsafe_allow_html=True)
    st.markdown('<p class="subtitle">AI-Powered Booking Predictions for Indian Railways</p>', unsafe_allow_html=True)
    
    # Main description
    st.markdown("---")
    st.markdown("""
    <div style="text-align: center; font-size: 1.1rem; margin-bottom: 2rem;">
        Get instant predictions for booking confirmation probability, cancellation risk, 
        and dynamic fare estimates using advanced machine learning.
    </div>
    """, unsafe_allow_html=True)
    
    # Feature selection
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("""
        <div class="feature-card" style="background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);">
            <div class="feature-icon">🎯</div>
            <div class="feature-title">Single Prediction</div>
            <div class="feature-desc">
                Enter booking details for one journey and get instant predictions 
                with visual analytics and recommendations.
            </div>
        </div>
        """, unsafe_allow_html=True)
        
        if st.button("Launch Single Predictor", use_container_width=True, type="primary"):
            st.info("Run this command to start the single prediction UI:")
            st.code("streamlit run streamlit_app.py", language="bash")
    
    with col2:
        st.markdown("""
        <div class="feature-card" style="background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%);">
            <div class="feature-icon">📊</div>
            <div class="feature-title">Batch Prediction</div>
            <div class="feature-desc">
                Upload a CSV with multiple bookings and get predictions for all at once. 
                Perfect for analyzing multiple routes.
            </div>
        </div>
        """, unsafe_allow_html=True)
        
        if st.button("Launch Batch Predictor", use_container_width=True, type="primary"):
            st.info("Run this command to start the batch prediction UI:")
            st.code("streamlit run streamlit_batch.py", language="bash")
    
    # Features section
    st.markdown("---")
    st.markdown("## 🌟 Key Features")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown("### 🎯 Accurate Predictions")
        st.markdown("""
        - Multi-head neural network
        - Trained on real booking data
        - Considers 13+ parameters
        - 85%+ accuracy rate
        """)
    
    with col2:
        st.markdown("### 📊 Visual Analytics")
        st.markdown("""
        - Interactive gauge charts
        - Probability visualizations
        - Trend analysis
        - Comparative metrics
        """)
    
    with col3:
        st.markdown("### 💡 Smart Insights")
        st.markdown("""
        - Context-aware recommendations
        - Risk assessment
        - Alternative suggestions
        - Detailed explanations
        """)
    
    # Model information
    st.markdown("---")
    st.markdown("## 🤖 About the Model")
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.markdown("""
        Our prediction system uses a sophisticated **Multi-Head Neural Network** architecture that simultaneously predicts:
        
        1. **Confirmation Probability** (0-100%)
           - Analyzes seat availability, quota type, and booking patterns
           - Considers lead time and historical confirmation rates
           - Accounts for train type and route popularity
        
        2. **Cancellation Risk** (0-100%)
           - Evaluates booking stability factors
           - Considers passenger count and lead time
           - Analyzes seasonal and quota-based patterns
        
        3. **Future Fare Prediction** (₹)
           - Dynamic pricing based on demand
           - Surge pricing for low availability
           - Quota premiums (Tatkal, Premium Tatkal)
           - Seasonal adjustments
        """)
    
    with col2:
        st.info("""
        **Model Details**
        
        - **Type**: Multi-head NN
        - **Features**: 13+
        - **Outputs**: 3
        - **Framework**: TensorFlow/Keras
        - **Preprocessing**: Scikit-learn
        """)
    
    # How to use section
    st.markdown("---")
    st.markdown("## 🚀 Quick Start Guide")
    
    with st.expander("📋 Step 1: Ensure Model is Trained", expanded=False):
        st.markdown("""
        Before using the UI, make sure you have trained the model:
        
        ```powershell
        python railway_model\\pipeline.py --csv "Railway Ticket Confirmation.csv.csv" --save-dir models
        ```
        
        This creates the necessary model artifacts in the `models/` folder.
        """)
    
    with st.expander("📦 Step 2: Install Dependencies", expanded=False):
        st.markdown("""
        Install all required packages:
        
        ```powershell
        python -m pip install -r requirements.txt
        ```
        
        Or use the setup script:
        
        ```powershell
        .\\setup_streamlit.cmd
        ```
        """)
    
    with st.expander("▶️ Step 3: Run the Application", expanded=False):
        st.markdown("""
        **For Single Prediction:**
        ```powershell
        streamlit run streamlit_app.py
        ```
        
        **For Batch Prediction:**
        ```powershell
        streamlit run streamlit_batch.py
        ```
        
        **Quick Launch (Windows):**
        ```powershell
        .\\run_streamlit.cmd
        ```
        """)
    
    # Footer
    st.markdown("---")
    st.markdown("""
    <div style="text-align: center; color: #666; padding: 2rem 0;">
        <p>Built with ❤️ using Streamlit, TensorFlow, and Scikit-learn</p>
        <p>For support and documentation, see <code>STREAMLIT_README.md</code></p>
    </div>
    """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()
