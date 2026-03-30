import streamlit as st
import pandas as pd
import plotly.express as px
from src.data_prep import load_and_prepare_data, calculate_threshold_impact

# --- Configuration ---
st.set_page_config(page_title="GetAround Delay Analysis", layout="wide")
st.title("🚗 GetAround: Minimum Delay Threshold Analysis")

# --- Load Data ---
@st.cache_data
def get_data():
    # Adjust path if data is stored in data/raw/
    return load_and_prepare_data('data/raw/get_around_delay_analysis.xlsx')

df_merged = get_data()

# --- Sidebar Controls ---
st.sidebar.header("Product Manager Controls")

scope_option = st.sidebar.radio(
    "Select Scope:",
    ("all", "connect", "mobile")
)

threshold = st.sidebar.slider(
    "Minimum Delay Threshold (minutes):",
    min_value=0, 
    max_value=300, 
    value=60, 
    step=15
)

# --- Analysis & Metrics ---
metrics = calculate_threshold_impact(df_merged, threshold, scope_option)

st.header(f"Impact Analysis for Threshold: {threshold} mins (Scope: {scope_option.capitalize()})")

col_metric1, col_metric2, col_metric3 = st.columns(3)
col_metric1.metric("Total Consecutive Rentals", metrics["total_consecutive_rentals"])
col_metric2.metric("Total Problematic Cases (Baseline)", metrics["total_impacted_cases"])
col_metric3.metric("Total Rentals Prevented by Feature", metrics["prevented_rentals_count"])

# --- Visualizations ---
st.subheader("Trade-off Analysis: Proportions and Absolute Impact")

# Only plot if there are prevented rentals
if metrics["prevented_rentals_count"] > 0:
    
    # Define consistent color mapping
    color_mapping = {
        "Problematic Cases Solved": "#2ecc71", # Green
        "Lost Revenue (Non-impacted rentals blocked)": "#e74c3c", # Red
        "Total Problematic Cases": "#34495e" # Dark Blue/Grey
    }
    
    chart_col1, chart_col2 = st.columns(2)
    
    with chart_col1:
        st.markdown("**Proportion of Prevented Rentals**")
        pie_data = pd.DataFrame({
            "Category": ["Problematic Cases Solved", "Lost Revenue (Non-impacted rentals blocked)"],
            "Count": [metrics["problematic_cases_solved"], metrics["lost_revenue_cases"]]
        })
        
        fig_pie = px.pie(
            pie_data, 
            names="Category", 
            values="Count",
            color="Category",
            color_discrete_map=color_mapping,
            hole=0.4
        )
        st.plotly_chart(fig_pie, use_container_width=True)

    with chart_col2:
        st.markdown("**Absolute Impact vs. Baseline**")
        bar_data = pd.DataFrame({
            "Scenario": ["Baseline", "Threshold Impact", "Threshold Impact"],
            "Category": [
                "Total Problematic Cases", 
                "Problematic Cases Solved", 
                "Lost Revenue (Non-impacted rentals blocked)"
            ],
            "Count": [
                metrics["total_impacted_cases"],
                metrics["problematic_cases_solved"],
                metrics["lost_revenue_cases"]
            ]
        })
        
        fig_bar = px.bar(
            bar_data,
            x="Scenario",
            y="Count",
            color="Category",
            barmode="stack",
            color_discrete_map=color_mapping,
            text_auto=True
        )
        st.plotly_chart(fig_bar, use_container_width=True)

else:
    st.info("No rentals are affected by this threshold. Increase the threshold to see the impact.")


st.markdown("""
### **Definitions:**
* **Total Problematic Cases (Baseline):** The absolute number of times a previous rental delay caused the next driver to be impacted before any threshold was applied.
* **Problematic Cases Solved:** Rentals where the previous driver was late enough to eat into the next driver's time, and the threshold successfully prevented this overlapping booking.
* **Lost Revenue:** Rentals that were prevented by the threshold, but the previous driver returned the car on time (or early enough), meaning the rental would have been successful without the feature.
""")