import streamlit as st
import pandas as pd
import joblib
import plotly.express as px

# --- Page Setup ---
st.set_page_config(
    page_title="NexGen Delivery Forecaster",
    page_icon="🚚",
    layout="wide"
)

# --- Model Loading ---
# Load our saved model. This is the whole pipeline.
@st.cache_resource
def load_model():
    try:
        model = joblib.load('delivery_model.pkl')
        return model
    except FileNotFoundError:
        st.error("Whoops! 'delivery_model.pkl' not found. Did you run train.py first?")
        st.stop()

model = load_model()

# --- Data Loading ---
# Cache the data loading to speed things up on reload.
@st.cache_data
def load_all_data():
    try:
        orders = pd.read_csv('data/orders.csv')
        delivery = pd.read_csv('data/delivery_performance.csv')
        routes = pd.read_csv('data/routes_distance.csv')
        
        # Use 'Order_ID' with an underscore
        full_df = pd.merge(orders, delivery, on='Order_ID', how='left')
        full_df = pd.merge(full_df, routes, on='Order_ID', how='left')
        
        # Use the underscore column names
        full_df['Promised_Delivery_Days'] = pd.to_numeric(full_df['Promised_Delivery_Days'], errors='coerce')
        full_df['Actual_Delivery_Days'] = pd.to_numeric(full_df['Actual_Delivery_Days'], errors='coerce')
        full_df['is_delayed'] = (full_df['Actual_Delivery_Days'] > full_df['Promised_Delivery_Days'])
        return full_df
    except FileNotFoundError:
        st.error("Data files not found in 'data/' folder. Please check.")
        return pd.DataFrame()

df_full = load_all_data()

# --- Main Title ---
st.title("🚚 NexGen Logistics Dashboard")

# --- NEW: Prediction Tool (Moved to Expander) ---
with st.expander("🔮 New Order Risk Check (Click to Open)"):
    st.markdown("Fill this out to see the delay risk for a *new* order.")
    
    # We need to get unique values from the *full* dataset for the dropdowns
    seg_opts = df_full['Customer_Segment'].unique()
    pri_opts = df_full['Priority'].unique()
    cat_opts = df_full['Product_Category'].unique()
    ori_opts = df_full['Origin'].unique()
    dest_opts = df_full['Destination'].unique()
    car_opts = df_full['Carrier'].unique()
    
    # Use columns for layout
    pred_c1, pred_c2, pred_c3 = st.columns(3)
    
    with pred_c1:
        pred_segment = st.selectbox("Customer Segment", seg_opts, key='pred_seg')
        pred_priority = st.selectbox("Priority", pri_opts, key='pred_pri')
        pred_category = st.selectbox("Product Category", cat_opts, key='pred_cat')
    
    with pred_c2:
        pred_origin = st.selectbox("Origin", ori_opts, key='pred_ori')
        pred_destination = st.selectbox("Destination", dest_opts, key='pred_dest')
        pred_carrier = st.selectbox("Carrier", car_opts, key='pred_car')
        
    with pred_c3:
        pred_distance = st.number_input("Distance (km)", min_value=1.0, value=100.0)
        pred_traffic = st.number_input("Est. Traffic Delay (Minutes)", min_value=0.0, value=0.0)
        pred_weather = st.slider("Weather Impact (1=Clear, 5=Severe)", 1, 5, 1)

    # Prediction button
    if st.button("Analyze Risk"):
        # Create a dataframe in the *exact* format the model expects.
        input_df = pd.DataFrame({
            'Customer_Segment': [pred_segment],
            'Priority': [pred_priority],
            'Product_Category': [pred_category],
            'Origin': [pred_origin],
            'Destination': [pred_destination],
            'Carrier': [pred_carrier],
            'Distance_KM': [pred_distance],
            'Traffic_Delay_Minutes': [pred_traffic],
            'Weather_Impact': [pred_weather]
        })
        
        # Run the prediction!
        prediction_proba = model.predict_proba(input_df)
        risk_prob = prediction_proba[0][1] # Probability of class '1' (delayed)
        
        # Show the results
        st.subheader(f"Prediction Result: {risk_prob * 100:.1f}% Risk of Delay")
        if risk_prob > 0.65:
            st.error("🔴 HIGH RISK: This order is very likely to be delayed. Recommend proactive measures.")
        elif risk_prob > 0.3:
            st.warning("🟡 MEDIUM RISK: Monitor this order closely.")
        else:
            st.success("🟢 LOW RISK: Order should be on time.")

# --- NEW: Sidebar Filters ---
st.sidebar.header("Dashboard Filters")
st.sidebar.markdown("Use these filters to analyze the dashboard.")

# Get unique values for filters
segment_filter = st.sidebar.multiselect(
    "Customer Segment",
    options=df_full['Customer_Segment'].unique(),
    default=df_full['Customer_Segment'].unique()
)

priority_filter = st.sidebar.multiselect(
    "Priority",
    options=df_full['Priority'].unique(),
    default=df_full['Priority'].unique()
)

origin_filter = st.sidebar.multiselect(
    "Origin",
    options=df_full['Origin'].unique(),
    default=df_full['Origin'].unique()
)

# Apply filters to the dataframe
df_filtered = df_full[
    df_full['Customer_Segment'].isin(segment_filter) &
    df_full['Priority'].isin(priority_filter) &
    df_full['Origin'].isin(origin_filter)
]

# --- Main Dashboard Area ---
st.header("Overall Logistics Health")
st.markdown("This dashboard updates based on your filters.")

# Top-level KPIs
if not df_filtered.empty:
    col1, col2, col3 = st.columns(3)
    
    # Use df_filtered
    total_orders = df_filtered['Order_ID'].nunique()
    
    # Need to be careful with 'is_delayed' as it has NaNs for in-transit orders
    on_time_rate = 100 * (1 - (df_filtered['is_delayed'].sum() / df_filtered['is_delayed'].count()))
    avg_rating = df_filtered['Customer_Rating'].mean()
    
    col1.metric("Total Shipments (Filtered)", f"{total_orders}")
    col2.metric("On-Time Rate", f"{on_time_rate:.1f}%")
    col3.metric("Avg. Customer Rating", f"{avg_rating:.2f} ★")
else:
    st.warning("No data matches your current filters.")

st.markdown("---")

# --- Visualizations (Now using df_filtered) ---
st.header("Performance Analysis (Filtered)")

if not df_filtered.empty:
    
    # Chart 1: Bar Chart - Delays by Priority
    delay_by_priority = df_filtered.groupby('Priority')['is_delayed'].mean().reset_index().dropna()
    delay_by_priority['is_delayed'] *= 100 # as percentage
    
    fig1 = px.bar(
        delay_by_priority,
        x='Priority',
        y='is_delayed',
        title='Delay Rate % by Order Priority',
        labels={'is_delayed': 'Delay Rate (%)'},
        color='Priority'
    )
    
    # Chart 2: Scatter Plot - Distance vs. Delivery Time
    fig2_df = df_filtered.dropna(subset=['Actual_Delivery_Days', 'Distance_KM'])
    fig2 = px.scatter(
        fig2_df,
        x='Distance_KM',
        y='Actual_Delivery_Days',
        color='Traffic_Delay_Minutes',
        title='Delivery Time vs. Distance (Colored by Traffic Delay)',
        labels={'Distance_KM': 'Distance (km)', 'Actual_Delivery_Days': 'Actual Delivery Days', 'Traffic_Delay_Minutes': 'Traffic Delay (Mins)'},
        hover_data=['Order_ID', 'Priority']
    )
    
    # Chart 3: Histogram - Customer Rating Distribution
    fig3_df = df_filtered.dropna(subset=['Customer_Rating'])
    fig3 = px.histogram(
        fig3_df,
        x='Customer_Rating',
        nbins=5,
        title='Customer Rating Distribution (1-5 Stars)'
    )
    fig3.update_layout(bargap=0.1)

    # Chart 4: Stacked Bar - Order Volume by Origin/Segment
    orders_by_origin = df_filtered.groupby(['Origin', 'Customer_Segment'])['Order_ID'].count().reset_index(name='Order Count')
    fig4 = px.bar(
        orders_by_origin,
        x='Origin',
        y='Order Count',
        color='Customer_Segment',
        title='Order Volume by Origin & Customer Segment',
        barmode='stack'
    )

    # Display charts
    c1, c2 = st.columns(2)
    c1.plotly_chart(fig1, use_container_width=True)
    c2.plotly_chart(fig2, use_container_width=True)
    
    c3, c4 = st.columns(2)
    c3.plotly_chart(fig3, use_container_width=True)
    c4.plotly_chart(fig4, use_container_width=True)

    # --- Raw Data View ---
    st.subheader("Browse Filtered Shipments")
    st.dataframe(df_filtered)
    
    @st.cache_data
    def convert_df_to_csv(df_to_convert):
        return df_to_convert.to_csv(index=False).encode('utf-8')

    csv_data = convert_df_to_csv(df_filtered)
    st.download_button(
        label="Download Filtered Data as CSV",
        data=csv_data,
        file_name='nexgen_filtered_export.csv',
        mime='text/csv',
    )
else:
    st.warning("No data to display for the current filter selection.")

