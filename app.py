import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import matplotlib.pyplot as plt
import seaborn as sns
import os
from datetime import datetime, timedelta

# Set page config
st.set_page_config(
    page_title="RFM & CLTV Analysis Dashboard",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
    <style>
    .main-header {font-size:24px; font-weight: bold; color: #1f77b4;}
    .section-header {font-size:20px; font-weight: bold; color: #2ca02c; margin-top: 20px;}
    .metric-card {background-color: #f8f9fa; padding: 15px; border-radius: 10px; margin-bottom: 15px;}
    </style>
""", unsafe_allow_html=True)

# Load data
@st.cache_data
def load_data():
    # Define possible file paths
    file_paths = [
        'rfm_cltv_results.xlsx',  # Local development
        'data/rfm_cltv_results.xlsx',  # Streamlit Cloud
        '/mount/src/mod-2/app/rfm_cltv_results.xlsx'  # Alternative Streamlit Cloud path
    ]
    
    data_file = None
    for path in file_paths:
        if os.path.exists(path):
            data_file = path
            break
    
    if not data_file:
        st.error("Data file not found. Please ensure the data file is in the correct location.")
        return None
    
    try:
        # Load data from Excel
        rfm_data = pd.read_excel(data_file, sheet_name='RFM_CLTV_Data')
        segment_summary = pd.read_excel(data_file, sheet_name='Segment_Summary')
        top_customers = pd.read_excel(data_file, sheet_name='Top_Customers')
        
        return {
            'rfm_data': rfm_data,
            'segment_summary': segment_summary,
            'top_customers': top_customers
        }
    except Exception as e:
        st.error(f"Error loading data: {str(e)}")
        return None

# Main app
def main():
    st.title("📊 RFM & CLTV Analysis Dashboard")
    st.markdown("---")
    
    # Load data
    data = load_data()
    if data is None:
        st.warning("No data available. Please run the analysis first.")
        return
    
    rfm_data = data['rfm_data']
    segment_summary = data['segment_summary']
    top_customers = data['top_customers']
    
    # Sidebar filters
    st.sidebar.title("Filters")
    selected_segment = st.sidebar.multiselect(
        "Select RFM Segments",
        options=rfm_data['RFM_Segment'].unique(),
        default=rfm_data['RFM_Segment'].unique()
    )
    
    # Apply filters
    filtered_data = rfm_data[rfm_data['RFM_Segment'].isin(selected_segment)]
    
    # KPI Cards
    st.markdown("### 📈 Key Metrics")
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.markdown("<div class='metric-card'>" + 
                    f"<div>Total Customers</div><h3>{len(filtered_data):,}</h3>" + 
                    "</div>", unsafe_allow_html=True)
    
    with col2:
        avg_cltv = filtered_data['cltv'].mean()
        st.markdown("<div class='metric-card'>" + 
                    f"<div>Avg. CLTV</div><h3>${avg_cltv:,.2f}</h3>" + 
                    "</div>", unsafe_allow_html=True)
    
    with col3:
        total_value = filtered_data['cltv'].sum()
        st.markdown("<div class='metric-card'>" + 
                    f"<div>Total Value</div><h3>${total_value:,.2f}</h3>" + 
                    "</div>", unsafe_allow_html=True)
    
    with col4:
        avg_frequency = filtered_data['frequency'].mean()
        st.markdown("<div class='metric-card'>" + 
                    f"<div>Avg. Frequency</div><h3>{avg_frequency:.1f}</h3>" + 
                    "</div>", unsafe_allow_html=True)
    
    # Visualizations
    st.markdown("---")
    st.markdown("### 📊 Customer Segments")
    
    col1, col2 = st.columns(2)
    
    with col1:
        # RFM Segments Distribution
        segment_counts = filtered_data['RFM_Segment'].value_counts().reset_index()
        segment_counts.columns = ['Segment', 'Count']
        
        fig = px.bar(
            segment_counts, 
            x='Segment', 
            y='Count',
            color='Segment',
            title='Customer Distribution by RFM Segment',
            color_discrete_sequence=px.colors.qualitative.Pastel
        )
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        # CLTV by Segment
        fig = px.box(
            filtered_data, 
            x='RFM_Segment', 
            y='cltv',
            color='RFM_Segment',
            title='CLTV Distribution by RFM Segment',
            color_discrete_sequence=px.colors.qualitative.Pastel
        )
        fig.update_yaxes(title='CLTV ($)')
        st.plotly_chart(fig, use_container_width=True)
    
    # Top Customers
    st.markdown("---")
    st.markdown("### 🏆 Top Customers by CLTV")
    
    # Show top 10 customers
    top_n = st.slider("Show top N customers", 5, 20, 10)
    top_n_customers = filtered_data.nlargest(top_n, 'cltv')
    
    fig = px.bar(
        top_n_customers,
        x='customer_id',
        y='cltv',
        color='RFM_Segment',
        title=f'Top {top_n} Customers by CLTV',
        labels={'cltv': 'CLTV ($)', 'customer_id': 'Customer ID'},
        hover_data=['frequency', 'monetary'],
        color_discrete_sequence=px.colors.qualitative.Pastel
    )
    st.plotly_chart(fig, use_container_width=True)
    
    # Show detailed table
    st.dataframe(
        top_n_customers[['customer_id', 'RFM_Segment', 'cltv', 'frequency', 'monetary']]\
            .rename(columns={
                'customer_id': 'Customer ID',
                'RFM_Segment': 'Segment',
                'cltv': 'CLTV ($)',
                'frequency': 'Frequency',
                'monetary': 'Total Spend ($)'
            }),
        use_container_width=True,
        hide_index=True
    )
    
    # RFM Heatmap
    st.markdown("---")
    st.markdown("### 🔍 RFM Heatmap")
    
    # Create RFM score matrix
    rfm_pivot = filtered_data.pivot_table(
        index='R_Score',
        columns='F_Score',
        values='monetary',
        aggfunc='mean',
        fill_value=0
    )
    
    fig = px.imshow(
        rfm_pivot,
        labels=dict(x="Frequency Score", y="Recency Score", color="Avg. Monetary Value"),
        x=rfm_pivot.columns.astype(str),
        y=rfm_pivot.index.astype(str),
        aspect="auto",
        color_continuous_scale='YlGnBu'
    )
    
    # Customize the heatmap
    fig.update_layout(
        title='RFM Score Heatmap',
        xaxis_title="Frequency Score (1-5)",
        yaxis_title="Recency Score (1-5)",
        coloraxis_colorbar=dict(title="Avg. Spend ($)")
    )
    
    st.plotly_chart(fig, use_container_width=True)
    
    # Raw Data
    st.markdown("---")
    st.markdown("### 📋 Raw Data")
    
    # Show a sample of the data
    if st.checkbox("Show raw data"):
        st.dataframe(
            filtered_data.rename(columns={
                'customer_id': 'Customer ID',
                'recency': 'Recency (days)',
                'frequency': 'Frequency',
                'monetary': 'Monetary ($)',
                'R_Score': 'Recency Score',
                'F_Score': 'Frequency Score',
                'M_Score': 'Monetary Score',
                'RFM_Score': 'RFM Score',
                'RFM_Segment': 'Segment',
                'cltv': 'CLTV ($)',
                'predicted_purchases': 'Pred. Purchases',
                'avg_transaction_value': 'Avg. Order Value ($)'
            }),
            use_container_width=True
        )
    
    # Download button
    st.sidebar.markdown("---")
    st.sidebar.markdown("### Download Data")
    
    @st.cache_data
    def convert_df(df):
        return df.to_csv(index=False).encode('utf-8')
    
    csv = convert_df(filtered_data)
    st.sidebar.download_button(
        label="Download Filtered Data (CSV)",
        data=csv,
        file_name='rfm_cltv_analysis.csv',
        mime='text/csv'
    )

if __name__ == "__main__":
    main()
