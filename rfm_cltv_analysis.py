import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime, timedelta
from lifetimes import BetaGeoFitter, GammaGammaFitter
from lifetimes.plotting import plot_frequency_recency_matrix, plot_period_transactions
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import warnings
warnings.filterwarnings('ignore')

# Set style for plots
sns.set(style="whitegrid")
plt.rcParams['figure.figsize'] = (12, 6)

class RFM_CLTV_Analysis:
    def __init__(self, data_path):
        """Initialize with path to the retail data CSV."""
        self.data_path = data_path
        self.df = None
        self.rfm = None
        self.bgf = BetaGeoFitter(penalizer_coef=0.0)
        self.ggf = GammaGammaFitter(penalizer_coef=0.0)
        
    def load_and_preprocess_data(self):
        """Load and preprocess the retail data."""
        print("Loading and preprocessing data...")
        # Load data
        self.df = pd.read_csv(self.data_path, parse_dates=['order_date'])
        
        # Calculate total price
        self.df['total_price'] = self.df['quantity'] * self.df['price']
        
        # Set reference date (1 day after the latest order)
        self.reference_date = self.df['order_date'].max() + timedelta(days=1)
        print(f"Data loaded. Reference date set to: {self.reference_date}")
    
    def calculate_rfm(self):
        """Calculate RFM metrics and scores."""
        print("Calculating RFM metrics...")
        
        # Calculate RFM metrics separately and then merge
        recency = self.df.groupby('customer_id')['order_date'].max().reset_index()
        recency['recency'] = (self.reference_date - recency['order_date']).dt.days
        
        frequency = self.df.groupby('customer_id')['order_date'].count().reset_index()
        frequency.rename(columns={'order_date': 'frequency'}, inplace=True)
        
        monetary = self.df.groupby('customer_id')['total_price'].sum().reset_index()
        monetary.rename(columns={'total_price': 'monetary'}, inplace=True)
        
        # Merge all metrics
        rfm = recency[['customer_id', 'recency']]\
            .merge(frequency, on='customer_id')\
            .merge(monetary, on='customer_id')
        
        # Calculate RFM scores (1-5, with 5 being the best)
        # For recency: lower is better (more recent)
        rfm['R_Score'] = pd.qcut(rfm['recency'], q=5, labels=[5, 4, 3, 2, 1], duplicates='drop')
        
        # For frequency and monetary: higher is better
        # Use rank to handle duplicate values
        rfm['F_Score'] = pd.qcut(rfm['frequency'].rank(method='first'), q=5, labels=[1, 2, 3, 4, 5], duplicates='drop')
        rfm['M_Score'] = pd.qcut(rfm['monetary'].rank(method='first'), q=5, labels=[1, 2, 3, 4, 5], duplicates='drop')
        
        # Convert scores to numeric, filling any NA with 1 (lowest score)
        rfm['R_Score'] = rfm['R_Score'].fillna(1).astype(int)
        rfm['F_Score'] = rfm['F_Score'].fillna(1).astype(int)
        rfm['M_Score'] = rfm['M_Score'].fillna(1).astype(int)
        
        # Calculate RFM Score (sum of individual scores)
        rfm['RFM_Score'] = rfm['R_Score'] + rfm['F_Score'] + rfm['M_Score']
        
        # Segment customers based on RFM score (using quantiles with duplicates='drop')
        rfm['RFM_Segment'] = pd.qcut(
            rfm['RFM_Score'], 
            q=4, 
            labels=['Bronze', 'Silver', 'Gold', 'Platinum'],
            duplicates='drop'
        )
        
        # Fill any NA segments with 'Bronze' (lowest segment)
        rfm['RFM_Segment'] = rfm['RFM_Segment'].fillna('Bronze')
        
        self.rfm = rfm
        print("RFM calculation completed.")
        return rfm
    
    def calculate_cltv(self, months=12, discount_rate=0.01):
        """Calculate Customer Lifetime Value using BG/NBD and Gamma-Gamma models."""
        print("Calculating CLTV...")
        
        # Prepare data for BG/NBD model
        cltv_data = self.df.groupby('customer_id').agg({
            'order_date': ['min', 'max', 'count'],
            'total_price': ['mean', 'sum']
        })
        
        # Flatten multi-index columns
        cltv_data.columns = ['first_purchase', 'last_purchase', 'frequency', 'avg_order_value', 'total_spend']
        
        # Calculate recency in days
        cltv_data['recency'] = (cltv_data['last_purchase'] - cltv_data['first_purchase']).dt.days
        
        # Calculate T (customer age in days)
        cltv_data['T'] = (self.reference_date - cltv_data['first_purchase']).dt.days
        
        # Filter out customers with only one purchase (frequency = 1) as BG/NBD requires frequency > 1
        # Also filter out any customers with recency > T (shouldn't happen but good to check)
        valid_customers = (cltv_data['frequency'] > 1) & (cltv_data['recency'] <= cltv_data['T'])
        cltv_data = cltv_data[valid_customers].copy()
        
        if len(cltv_data) == 0:
            print("Warning: Not enough data to fit BG/NBD model. All customers have only one purchase.")
            # Set default values for all customers
            self.rfm['cltv'] = self.rfm['monetary']  # Use total spend as a simple CLTV estimate
            self.rfm['predicted_purchases'] = 1
            self.rfm['avg_transaction_value'] = self.rfm['monetary'] / self.rfm['frequency']
            return self.rfm
        
        try:
            # Fit BG/NBD model
            self.bgf.fit(cltv_data['frequency'], 
                        cltv_data['recency'], 
                        cltv_data['T'])
            
            # Predict purchases for next 'months' months
            cltv_data['predicted_purchases'] = self.bgf.predict(
                days=30 * months,
                frequency=cltv_data['frequency'],
                recency=cltv_data['recency'],
                T=cltv_data['T']
            )
            
            # Filter for customers with positive monetary values for Gamma-Gamma model
            monetary_data = cltv_data[cltv_data['avg_order_value'] > 0]
            
            if len(monetary_data) > 1:  # Need at least 2 customers with monetary values
                # Fit Gamma-Gamma model
                self.ggf.fit(monetary_data['frequency'], monetary_data['avg_order_value'])
                
                # Predict average transaction value
                cltv_data['avg_transaction_value'] = self.ggf.conditional_expected_average_profit(
                    cltv_data['frequency'],
                    cltv_data['avg_order_value']
                )
                
                # Calculate CLTV
                cltv_data['cltv'] = (self.ggf.customer_lifetime_value(
                    self.bgf,
                    cltv_data['frequency'],
                    cltv_data['recency'],
                    cltv_data['T'],
                    cltv_data['avg_order_value'],
                    time=months,  # months
                    freq='D',     # frequency of data (daily)
                    discount_rate=discount_rate
                )).round(2)
            else:
                # Fallback: use simple CLTV estimation
                cltv_data['avg_transaction_value'] = cltv_data['total_spend'] / cltv_data['frequency']
                cltv_data['cltv'] = cltv_data['predicted_purchases'] * cltv_data['avg_transaction_value']
                
        except Exception as e:
            print(f"Error fitting models: {str(e)}")
            print("Using simple CLTV estimation based on past behavior.")
            cltv_data['avg_transaction_value'] = cltv_data['total_spend'] / cltv_data['frequency']
            cltv_data['cltv'] = cltv_data['frequency'] * cltv_data['avg_transaction_value']
            cltv_data['predicted_purchases'] = cltv_data['frequency']  # Simple prediction
        
        # Merge CLTV data with RFM data
        self.rfm = self.rfm.merge(
            cltv_data[['cltv', 'predicted_purchases', 'avg_transaction_value']], 
            left_on='customer_id', 
            right_index=True, 
            how='left'
        )
        
        # Fill NaN values for customers who couldn't be included in the models
        self.rfm['cltv'] = self.rfm['cltv'].fillna(self.rfm['monetary'])
        self.rfm['predicted_purchases'] = self.rfm['predicted_purchases'].fillna(1)
        self.rfm['avg_transaction_value'] = self.rfm['avg_transaction_value'].fillna(
            self.rfm['monetary'] / self.rfm['frequency']
        )
        
        print("CLTV calculation completed.")
        return self.rfm
    
    def plot_rfm_analysis(self):
        """Create visualizations for RFM analysis."""
        print("Generating RFM visualizations...")
        
        # Plot RFM segments distribution
        plt.figure(figsize=(10, 6))
        segment_counts = self.rfm['RFM_Segment'].value_counts().sort_index()
        ax = sns.barplot(x=segment_counts.index, y=segment_counts.values, palette='viridis')
        plt.title('Customer Segments Distribution')
        plt.xlabel('RFM Segment')
        plt.ylabel('Number of Customers')
        
        # Add value labels on top of bars
        for i, v in enumerate(segment_counts.values):
            ax.text(i, v + 5, str(v), ha='center')
        
        plt.tight_layout()
        plt.savefig('rfm_segments.png')
        
        # Plot RFM heatmap
        rfm_pivot = self.rfm.pivot_table(
            index='R_Score', 
            columns='F_Score', 
            values='monetary', 
            aggfunc='mean',
            fill_value=0
        )
        
        plt.figure(figsize=(12, 8))
        sns.heatmap(rfm_pivot, annot=True, fmt=".1f", cmap='YlGnBu', cbar_kws={'label': 'Average Monetary Value'})
        plt.title('RFM Heatmap (Recency vs Frequency)')
        plt.xlabel('Frequency Score')
        plt.ylabel('Recency Score')
        plt.tight_layout()
        plt.savefig('rfm_heatmap.png')
        
        print("RFM visualizations saved as 'rfm_segments.png' and 'rfm_heatmap.png'")
    
    def plot_cltv_analysis(self):
        """Create visualizations for CLTV analysis."""
        print("Generating CLTV visualizations...")
        
        # Plot CLTV distribution
        plt.figure(figsize=(12, 6))
        sns.histplot(self.rfm['cltv'].dropna(), bins=50, kde=True)
        plt.title('CLTV Distribution')
        plt.xlabel('CLTV')
        plt.ylabel('Number of Customers')
        plt.tight_layout()
        plt.savefig('cltv_distribution.png')
        
        # Plot CLTV by RFM segment
        plt.figure(figsize=(12, 6))
        sns.boxplot(x='RFM_Segment', y='cltv', data=self.rfm, order=['Bronze', 'Silver', 'Gold', 'Platinum'])
        plt.title('CLTV by RFM Segment')
        plt.yscale('log')  # Log scale for better visualization
        plt.tight_layout()
        plt.savefig('cltv_by_segment.png')
        
        print("CLTV visualizations saved as 'cltv_distribution.png' and 'cltv_by_segment.png'")
    
    def get_customer_segments(self):
        """Return customer segments with their characteristics."""
        segment_summary = self.rfm.groupby('RFM_Segment').agg({
            'customer_id': 'count',
            'recency': 'mean',
            'frequency': 'mean',
            'monetary': 'mean',
            'cltv': 'mean'
        }).round(2).sort_values('cltv', ascending=False)
        
        segment_summary.columns = ['num_customers', 'avg_recency', 'avg_frequency', 
                                 'avg_monetary', 'avg_cltv']
        
        return segment_summary
    
    def get_top_customers(self, n=10):
        """Return top N customers by CLTV."""
        return self.rfm.nlargest(n, 'cltv')[['customer_id', 'RFM_Segment', 'cltv', 'frequency', 'monetary']]
    
    def save_results(self, output_file='rfm_cltv_results.xlsx'):
        """Save analysis results to an Excel file."""
        with pd.ExcelWriter(output_file) as writer:
            # Save RFM data
            self.rfm.to_excel(writer, sheet_name='RFM_CLTV_Data', index=False)
            
            # Save segment summary
            segment_summary = self.get_customer_segments()
            segment_summary.to_excel(writer, sheet_name='Segment_Summary')
            
            # Save top customers
            top_customers = self.get_top_customers(20)
            top_customers.to_excel(writer, sheet_name='Top_Customers', index=False)
            
        print(f"Results saved to {output_file}")

def main():
    # Initialize the analysis
    data_path = 'synthetic_online_retail_data.csv'
    analysis = RFM_CLTV_Analysis(data_path)
    
    # Load and preprocess data
    analysis.load_and_preprocess_data()
    
    # Calculate RFM
    rfm_results = analysis.calculate_rfm()
    
    # Calculate CLTV
    cltv_results = analysis.calculate_cltv(months=12)
    
    # Generate visualizations
    analysis.plot_rfm_analysis()
    analysis.plot_cltv_analysis()
    
    # Save results
    analysis.save_results()
    
    # Print summary
    print("\n=== Analysis Summary ===")
    print(analysis.get_customer_segments())
    print("\nTop 5 Customers by CLTV:")
    print(analysis.get_top_customers(5))

if __name__ == "__main__":
    # Copy the input file to the working directory
    import shutil
    shutil.copy2('/Users/delwyscabrera/Downloads/synthetic_online_retail_data.csv', 'synthetic_online_retail_data.csv')
    
    # Run the analysis
    main()
