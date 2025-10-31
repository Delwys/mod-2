# RFM and CLTV Analysis Tool

This tool performs RFM (Recency, Frequency, Monetary) analysis and calculates Customer Lifetime Value (CLTV) for an e-commerce dataset.

## Features

- **RFM Analysis**:
  - Calculates Recency, Frequency, and Monetary values for each customer
  - Assigns RFM scores (1-5) for each dimension
  - Segments customers into Bronze, Silver, Gold, and Platinum tiers

- **CLTV Prediction**:
  - Uses BG/NBD model for predicting future purchases
  - Uses Gamma-Gamma model for predicting customer value
  - Calculates 12-month CLTV for each customer

- **Visualizations**:
  - RFM segment distribution
  - RFM heatmap
  - CLTV distribution
  - CLTV by RFM segment

## Requirements

- Python 3.7+
- Required packages listed in `requirements.txt`

## Installation

1. Clone this repository
2. Install the required packages:
   ```
   pip install -r requirements.txt
   ```
3. Place your retail data CSV file in the project directory

## Usage

1. Run the analysis:
   ```
   python rfm_cltv_analysis.py
   ```

2. The script will:
   - Load and preprocess the data
   - Calculate RFM metrics and scores
   - Calculate CLTV for each customer
   - Generate visualizations
   - Save results to an Excel file

## Output Files

- `rfm_segments.png`: Distribution of customer segments
- `rfm_heatmap.png`: Heatmap of RFM scores
- `cltv_distribution.png`: Distribution of CLTV values
- `cltv_by_segment.png`: CLTV distribution by RFM segment
- `rfm_cltv_results.xlsx`: Detailed results including:
  - RFM_CLTV_Data: Complete dataset with all metrics
  - Segment_Summary: Summary statistics by customer segment
  - Top_Customers: Top 20 customers by CLTV

## Input Data Format

The script expects a CSV file with the following columns:
- `customer_id`: Unique identifier for each customer
- `order_date`: Date of the order (YYYY-MM-DD)
- `quantity`: Number of items purchased
- `price`: Price per item

## Customization

You can modify the following parameters in the script:
- `months` in `calculate_cltv()`: Timeframe for CLTV prediction (default: 12 months)
- `discount_rate` in `calculate_cltv()`: Discount rate for future values (default: 0.01)
- RFM score cutoffs in `calculate_rfm()`

## Dependencies

- pandas: Data manipulation
- numpy: Numerical operations
- matplotlib: Basic plotting
- seaborn: Statistical visualizations
- lifetimes: CLTV modeling
- plotly: Interactive visualizations
