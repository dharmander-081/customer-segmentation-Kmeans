import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.cluster import KMeans

# -----------------------------------------------------------------------------
# PAGE CONFIGURATION
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="Customer Intelligence Pro",
    page_icon="💎",
    layout="wide",
    initial_sidebar_state="expanded"
)

# -----------------------------------------------------------------------------
# CUSTOM CSS (Glassmorphism & Premium UI)
# -----------------------------------------------------------------------------
def inject_custom_css():
    st.markdown("""
        <style>
        /* Main background */
        .stApp {
            background-color: #0E1117;
            color: #FAFAFA;
        }
        
        /* Hide default Streamlit clutter */
        header {visibility: hidden;}
        #MainMenu {visibility: hidden;}
        footer {visibility: hidden;}
        
        /* Typography */
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;800&display=swap');
        html, body, [class*="css"]  {
            font-family: 'Inter', sans-serif !important;
        }
        
        /* Titles with gradient text */
        h1 {
            font-weight: 800 !important;
            background: -webkit-linear-gradient(45deg, #FF6B6B, #4ECDC4);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            padding-bottom: 10px;
        }
        h2, h3 {
            font-weight: 600 !important;
            color: #E2E8F0;
        }
        
        /* Metric cards styling */
        div[data-testid="metric-container"] {
            background: rgba(255, 255, 255, 0.03);
            border-radius: 16px;
            box-shadow: 0 4px 30px rgba(0, 0, 0, 0.1);
            backdrop-filter: blur(10px);
            -webkit-backdrop-filter: blur(10px);
            border: 1px solid rgba(255, 255, 255, 0.05);
            padding: 20px;
            text-align: center;
            transition: transform 0.3s ease;
        }
        div[data-testid="metric-container"]:hover {
            transform: translateY(-5px);
            border: 1px solid rgba(78, 205, 196, 0.3);
        }

        /* Input styling */
        .stTextInput>div>div>input, .stNumberInput>div>div>input {
            border-radius: 8px;
            border: 1px solid rgba(255, 255, 255, 0.2);
            background-color: rgba(255, 255, 255, 0.05);
            color: white;
        }
        
        /* Form submit button */
        div.stButton > button:first-child {
            border-radius: 8px;
            background: linear-gradient(90deg, #FF6B6B 0%, #FF8E53 100%);
            color: white;
            border: none;
            padding: 10px 24px;
            font-weight: bold;
            transition: all 0.3s ease;
            width: 100%;
        }
        div.stButton > button:first-child:hover {
            transform: translateY(-2px);
            box-shadow: 0 8px 15px rgba(255, 107, 107, 0.3);
            color: white;
        }
        </style>
    """, unsafe_allow_html=True)

inject_custom_css()

# -----------------------------------------------------------------------------
# APP HEADER
# -----------------------------------------------------------------------------
st.title("Customer Intelligence Hub 💎")
st.markdown("### Uncover hidden purchasing patterns and segment your audience with AI.")
st.markdown("---")

# -----------------------------------------------------------------------------
# DATA LOADING
# -----------------------------------------------------------------------------
@st.cache_data
def load_data():
    return pd.read_csv('Mall_Customers.csv')

try:
    df = load_data()
except FileNotFoundError:
    st.error("Mall_Customers.csv not found! Please ensure it is in the same directory.")
    st.stop()

# -----------------------------------------------------------------------------
# SIDEBAR CONTROLS
# -----------------------------------------------------------------------------
st.sidebar.markdown("## ⚙️ Model Engine")
st.sidebar.markdown("Tweak the Machine Learning parameters in real-time.")

# Real-time K-Means slider
k_clusters = st.sidebar.slider(
    "Number of Clusters (K)",
    min_value=2,
    max_value=10,
    value=5, # Default optimal K
    step=1,
    help="Adjusting this will instantly retrain the AI and re-cluster your customers."
)

st.sidebar.markdown("---")
st.sidebar.markdown("### Model Details")
st.sidebar.markdown("- **Algorithm**: K-Means\n- **Features**: Annual Income, Spending Score\n- **Distance**: Euclidean")

# -----------------------------------------------------------------------------
# MODEL TRAINING & CLUSTERING
# -----------------------------------------------------------------------------
# Extract features
X = df[['Annual Income (k$)', 'Spending Score (1-100)']].values

# Train model
kmeans = KMeans(n_clusters=k_clusters, init='k-means++', max_iter=300, n_init=10, random_state=42)
df['Cluster'] = kmeans.fit_predict(X)
centroids = kmeans.cluster_centers_

# Give clusters nice names based on their centroid position
cluster_labels = []
for inc, sp in centroids:
    income_level = "High" if inc > 60 else ("Low" if inc < 45 else "Med")
    spend_level = "High" if sp > 60 else ("Low" if sp < 40 else "Med")
    cluster_labels.append(f"{income_level} Inc, {spend_level} Spend")

df['Segment'] = df['Cluster'].apply(lambda x: cluster_labels[x])

# -----------------------------------------------------------------------------
# EXECUTIVE SUMMARY METRICS
# -----------------------------------------------------------------------------
col1, col2, col3, col4 = st.columns(4)
col1.metric("Total Customers", len(df))
col2.metric("Avg Annual Income", f"${df['Annual Income (k$)'].mean()*1000:,.0f}")
col3.metric("Avg Spending Score", f"{df['Spending Score (1-100)'].mean():.1f} / 100")
col4.metric("Active Segments", k_clusters)

st.markdown("<br>", unsafe_allow_html=True)

# -----------------------------------------------------------------------------
# TABS FOR CONTENT
# -----------------------------------------------------------------------------
tab1, tab2, tab3 = st.tabs(["📊 Interactive Clustering", "🔮 What-If Predictor", "🗄️ Raw Data Explorer"])

with tab1:
    st.markdown("### Interactive Customer Landscape")
    st.markdown("Hover over any dot to view individual customer details. Colors represent the AI-generated segments.")
    
    # Plotly Scatter Plot
    fig = px.scatter(
        df, 
        x="Annual Income (k$)", 
        y="Spending Score (1-100)", 
        color="Segment",
        hover_data=['CustomerID', 'Age', 'Gender'],
        color_discrete_sequence=px.colors.qualitative.Bold,
        size_max=12,
    )
    
    # Make dots larger and add styling
    fig.update_traces(marker=dict(size=10, line=dict(width=1, color='rgba(255,255,255,0.3)')))
    
    # Add Centroids
    centroid_df = pd.DataFrame(centroids, columns=["Annual Income (k$)", "Spending Score (1-100)"])
    fig.add_trace(go.Scatter(
        x=centroid_df["Annual Income (k$)"],
        y=centroid_df["Spending Score (1-100)"],
        mode='markers+text',
        marker=dict(color='white', size=16, symbol='star', line=dict(width=2, color='black')),
        name='Centroids',
        text=[f"C{i}" for i in range(k_clusters)],
        textposition="top center",
        textfont=dict(color='white', size=12)
    ))

    # Styling the plot for Dark Mode
    fig.update_layout(
        plot_bgcolor='rgba(0,0,0,0)',
        paper_bgcolor='rgba(0,0,0,0)',
        font=dict(color='white'),
        legend=dict(title=None, orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        margin=dict(l=0, r=0, t=30, b=0)
    )
    fig.update_xaxes(showgrid=True, gridwidth=1, gridcolor='rgba(255,255,255,0.1)')
    fig.update_yaxes(showgrid=True, gridwidth=1, gridcolor='rgba(255,255,255,0.1)')

    st.plotly_chart(fig, use_container_width=True)

with tab2:
    st.markdown("### The 'What-If' Predictor")
    st.markdown("Enter a hypothetical customer's profile to instantly classify them and get a recommended marketing strategy.")
    
    with st.form("predictor_form"):
        pred_col1, pred_col2 = st.columns(2)
        with pred_col1:
            new_income = st.number_input("Annual Income (k$)", min_value=0, max_value=200, value=60, step=5)
        with pred_col2:
            new_spend = st.number_input("Spending Score (1-100)", min_value=1, max_value=100, value=50, step=5)
        
        submit_prediction = st.form_submit_button("Predict Customer Segment")
        
    if submit_prediction:
        # Predict
        predicted_cluster = kmeans.predict([[new_income, new_spend]])[0]
        predicted_segment = cluster_labels[predicted_cluster]
        
        st.success(f"🎯 **AI Prediction:** This customer belongs to the **{predicted_segment}** segment (Cluster {predicted_cluster}).")
        
        # Strategy lookup
        st.markdown("#### 💡 Recommended Marketing Strategy:")
        if "High Inc, High Spend" in predicted_segment:
            st.info("VIP loyalty programs, exclusive early access to premium products, personalized luxury offers.")
        elif "High Inc, Low Spend" in predicted_segment:
            st.info("Send targeted discount vouchers, premium product showcases, exclusive membership invitations to activate them.")
        elif "Low Inc, High Spend" in predicted_segment:
            st.info("Offer EMI/buy-now-pay-later options, budget-friendly deals, reward points for frequent buyers.")
        elif "Low Inc, Low Spend" in predicted_segment:
            st.info("Attract with heavy discounts, seasonal sales, and combo offers to build a shopping habit.")
        else:
            st.info("Engage with mid-range bundle offers, referral programs, and loyalty points to gradually increase their spending.")

with tab3:
    st.markdown("### Raw Data Explorer")
    st.markdown("View, sort, and search the underlying dataset with the AI's cluster assignments appended.")
    
    # Styled dataframe
    st.dataframe(
        df,
        use_container_width=True,
        hide_index=True,
        column_config={
            "Annual Income (k$)": st.column_config.NumberColumn(format="$%dk"),
            "Cluster": st.column_config.NumberColumn(help="The K-Means assigned cluster ID.")
        }
    )
