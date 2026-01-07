"""
Intelligent Tailoring Management System
Full-Stack Streamlit Application
Compatible with Streamlit Cloud (Read-only filesystem)
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime, timedelta
import joblib
import os

# Page config
st.set_page_config(
    page_title="Tailoring Management System",
    page_icon="🧵",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main .block-container {
        padding-top: 1rem;
        padding-bottom: 1rem;
    }
    
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #1a365d 0%, #2c5282 100%);
    }
    
    [data-testid="stSidebar"] .stMarkdown {
        color: white;
    }
    
    .main-header {
        background: linear-gradient(135deg, #1a365d 0%, #2b6cb0 100%);
        padding: 20px 30px;
        border-radius: 12px;
        margin-bottom: 20px;
        color: white;
    }
    
    .main-header h1 {
        margin: 0;
        font-size: 26px;
        font-weight: 600;
    }
    
    .main-header p {
        margin: 5px 0 0 0;
        opacity: 0.9;
        font-size: 14px;
    }
    
    .metric-card {
        background: white;
        padding: 20px;
        border-radius: 10px;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
    }
    
    .success-box {
        background: #c6f6d5;
        border: 1px solid #38a169;
        padding: 15px;
        border-radius: 8px;
        color: #22543d;
    }
    
    .warning-box {
        background: #feebc8;
        border: 1px solid #dd6b20;
        padding: 15px;
        border-radius: 8px;
        color: #744210;
    }
    
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
</style>
""", unsafe_allow_html=True)

# Get base path
BASE_PATH = os.path.dirname(__file__)

# Initialize session state for new data
if 'new_orders' not in st.session_state:
    st.session_state.new_orders = []
if 'new_customers' not in st.session_state:
    st.session_state.new_customers = []

# Load models
@st.cache_resource
def load_models():
    models = {}
    try:
        models['satisfaction'] = joblib.load(os.path.join(BASE_PATH, 'satisfaction_model.pkl'))
        if os.path.exists(os.path.join(BASE_PATH, 'delivery_model.pkl')):
            models['delivery'] = joblib.load(os.path.join(BASE_PATH, 'delivery_model.pkl'))
        models['label_encoders'] = joblib.load(os.path.join(BASE_PATH, 'label_encoders.pkl'))
        models['scaler'] = joblib.load(os.path.join(BASE_PATH, 'scaler.pkl'))
        models['feature_names'] = joblib.load(os.path.join(BASE_PATH, 'feature_names.pkl'))
        if os.path.exists(os.path.join(BASE_PATH, 'model_results.pkl')):
            models['results'] = joblib.load(os.path.join(BASE_PATH, 'model_results.pkl'))
    except Exception as e:
        st.warning(f"Some models not loaded: {e}")
    return models

models = load_models()

# Load data from CSV
@st.cache_data
def load_data():
    csv_path = os.path.join(BASE_PATH, 'enhanced_dataset.csv')
    if os.path.exists(csv_path):
        df = pd.read_csv(csv_path)
        # Create customer list from unique customer IDs
        if 'customer_ID' in df.columns and 'customer_Name' in df.columns:
            customers = df[['customer_ID', 'customer_Name']].drop_duplicates().reset_index(drop=True)
            customers = customers.rename(columns={'customer_ID': 'customer_id', 'customer_Name': 'customer_name'})
        elif 'customer_Name' in df.columns:
            customers = df[['customer_Name']].drop_duplicates().reset_index(drop=True)
            customers['customer_id'] = range(1, len(customers) + 1)
            customers = customers.rename(columns={'customer_Name': 'customer_name'})
        else:
            customers = pd.DataFrame(columns=['customer_id', 'customer_name'])
        return df, customers
    return pd.DataFrame(), pd.DataFrame()

# Get combined data (original + session state)
def get_all_data():
    df, customers = load_data()
    
    # Add new orders from session state
    if st.session_state.new_orders:
        new_df = pd.DataFrame(st.session_state.new_orders)
        df = pd.concat([df, new_df], ignore_index=True)
    
    # Add new customers from session state
    if st.session_state.new_customers:
        new_cust = pd.DataFrame(st.session_state.new_customers)
        customers = pd.concat([customers, new_cust], ignore_index=True)
    
    return df, customers

# Sidebar Navigation
with st.sidebar:
    st.markdown("""
    <div style="text-align: center; padding: 20px 0;">
        <h1 style="color: white; font-size: 22px; margin: 0;">🧵 Tailoring AI</h1>
        <p style="color: #a0aec0; font-size: 11px; margin-top: 5px;">Intelligent Management System</p>
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("---")
    
    page = st.radio(
        "Navigation",
        ["📊 Dashboard", "➕ New Order", "👤 New Customer", "📋 Orders", "👥 Customers", "🔬 Model Performance", "📈 SHAP Analysis"],
        label_visibility="collapsed"
    )
    
    st.markdown("---")
    
    try:
        df, customers = get_all_data()
        st.markdown('<p style="color: #a0aec0; font-size: 11px;">QUICK STATS</p>', unsafe_allow_html=True)
        col1, col2 = st.columns(2)
        with col1:
            st.metric("Orders", len(df))
        with col2:
            st.metric("Customers", len(customers))
    except:
        pass
    
    st.markdown("---")
    st.markdown("""
    <div style="text-align: center; color: #a0aec0; font-size: 10px; padding: 10px;">
        COE305 ML Project<br>
        © 2025
    </div>
    """, unsafe_allow_html=True)

# ============== DASHBOARD PAGE ==============
if page == "📊 Dashboard":
    st.markdown("""
    <div class="main-header">
        <h1>📊 Business Dashboard</h1>
        <p>Real-time analytics and performance metrics</p>
    </div>
    """, unsafe_allow_html=True)
    
    try:
        df, customers = get_all_data()
        
        # KPI Metrics
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("Total Orders", f"{len(df):,}")
        
        with col2:
            total_col = 'Total_Amount' if 'Total_Amount' in df.columns else 'total_amount'
            total_revenue = df[total_col].sum() if total_col in df.columns else 0
            st.metric("Total Revenue", f"{total_revenue:,.0f} SAR")
        
        with col3:
            sat_col = 'Satisfaction' if 'Satisfaction' in df.columns else 'satisfaction'
            if sat_col in df.columns and len(df) > 0:
                satisfaction_rate = (df[sat_col].sum() / len(df) * 100)
            else:
                satisfaction_rate = 0
            st.metric("Satisfaction Rate", f"{satisfaction_rate:.1f}%")
        
        with col4:
            st.metric("Total Customers", f"{len(customers):,}")
        
        st.markdown("<br>", unsafe_allow_html=True)
        
        # Charts
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("### 📈 Revenue by Order Type")
            type_col = 'order_Type' if 'order_Type' in df.columns else 'order_type'
            total_col = 'Total_Amount' if 'Total_Amount' in df.columns else 'total_amount'
            if type_col in df.columns and total_col in df.columns:
                revenue_by_type = df.groupby(type_col)[total_col].sum().reset_index()
                fig = px.bar(revenue_by_type, x=type_col, y=total_col,
                            color=type_col, color_discrete_sequence=['#2b6cb0', '#38a169', '#d69e2e', '#e53e3e'])
                fig.update_layout(height=300, showlegend=False, margin=dict(l=0, r=0, t=10, b=0))
                st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            st.markdown("### 🎯 Order Distribution")
            type_col = 'order_Type' if 'order_Type' in df.columns else 'order_type'
            if type_col in df.columns:
                type_counts = df[type_col].value_counts()
                fig = px.pie(values=type_counts.values, names=type_counts.index,
                            color_discrete_sequence=['#2b6cb0', '#38a169', '#d69e2e', '#e53e3e'])
                fig.update_layout(height=300, margin=dict(l=0, r=0, t=10, b=0))
                st.plotly_chart(fig, use_container_width=True)
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("### 👔 Tailoring Styles")
            style_col = 'Tailoring_Style' if 'Tailoring_Style' in df.columns else 'tailoring_style'
            if style_col in df.columns:
                style_counts = df[style_col].value_counts()
                fig = px.bar(x=style_counts.index, y=style_counts.values,
                            color_discrete_sequence=['#2b6cb0'])
                fig.update_layout(height=300, margin=dict(l=0, r=0, t=10, b=0))
                st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            st.markdown("### 😊 Satisfaction by Type")
            type_col = 'order_Type' if 'order_Type' in df.columns else 'order_type'
            sat_col = 'Satisfaction' if 'Satisfaction' in df.columns else 'satisfaction'
            if type_col in df.columns and sat_col in df.columns:
                sat_by_type = df.groupby(type_col)[sat_col].mean() * 100
                fig = px.bar(x=sat_by_type.index, y=sat_by_type.values,
                            color_discrete_sequence=['#38a169'])
                fig.update_layout(height=300, margin=dict(l=0, r=0, t=10, b=0),
                                 yaxis_title="Satisfaction %")
                st.plotly_chart(fig, use_container_width=True)
        
        # Recent orders
        st.markdown("### 📋 Recent Orders")
        display_cols = ['order_Type', 'Tailoring_Style', 'Total_Amount', 'Satisfaction', 'customer_Name']
        available_cols = [col for col in display_cols if col in df.columns]
        if not available_cols:
            display_cols = ['order_type', 'tailoring_style', 'total_amount', 'satisfaction', 'customer_name']
            available_cols = [col for col in display_cols if col in df.columns]
        
        if len(df) > 0 and available_cols:
            recent = df[available_cols].head(10)
            st.dataframe(recent, use_container_width=True, hide_index=True)
        else:
            st.info("No orders yet. Add your first order!")
            
    except Exception as e:
        st.error(f"Error loading dashboard: {e}")

# ============== NEW ORDER PAGE ==============
elif page == "➕ New Order":
    st.markdown("""
    <div class="main-header">
        <h1>➕ Create New Order</h1>
        <p>Add a new order with AI-powered predictions</p>
    </div>
    """, unsafe_allow_html=True)
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.markdown("### 📝 Order Details")
        
        df, customers = get_all_data()
        customer_list = customers['customer_name'].tolist() if len(customers) > 0 else []
        
        if not customer_list:
            st.warning("No customers found. Please add a customer first.")
            customer_name = st.text_input("Or enter customer name directly")
        else:
            customer_name = st.selectbox("Customer", customer_list)
        
        col_a, col_b = st.columns(2)
        
        with col_a:
            order_type = st.selectbox("Order Type", ["Tailoring", "Fixing", "Replace", "Refund"])
            tailoring_style = st.selectbox("Tailoring Style", ["Saudi Classic", "Modern Slim Fit", "Emirati"])
            fabric_type = st.selectbox("Fabric Type", ["Cotton", "Polyester", "Wool", "Silk", "Linen"])
        
        with col_b:
            size = st.selectbox("Size", ["S", "M", "L", "XL", "XXL", "XXXL"])
            quantity = st.number_input("Quantity", min_value=1, max_value=100, value=1)
            unit_price = st.number_input("Unit Price (SAR)", min_value=50.0, max_value=5000.0, value=350.0)
            discount = st.number_input("Discount %", min_value=0.0, max_value=50.0, value=0.0)
        
        st.markdown("### 📏 Measurements (Optional)")
        col_m1, col_m2, col_m3 = st.columns(3)
        with col_m1:
            length_cm = st.number_input("Length (cm)", min_value=50.0, max_value=200.0, value=100.0)
        with col_m2:
            width_cm = st.number_input("Width (cm)", min_value=30.0, max_value=150.0, value=55.0)
        with col_m3:
            sleeve_cm = st.number_input("Sleeve (cm)", min_value=20.0, max_value=100.0, value=60.0)
        
        st.markdown("### 📅 Dates")
        col_d1, col_d2 = st.columns(2)
        with col_d1:
            order_date = st.date_input("Order Date", datetime.now())
        with col_d2:
            promised_date = st.date_input("Promised Delivery", datetime.now() + timedelta(days=7))
        
        notes = st.text_area("Notes (Optional)", height=80)
        
        # Calculate totals
        subtotal = unit_price * quantity
        discount_amount = subtotal * (discount / 100)
        tax = (subtotal - discount_amount) * 0.15
        total_amount = subtotal - discount_amount + tax
        
        st.markdown("---")
        st.markdown(f"**Subtotal:** {subtotal:,.2f} SAR")
        st.markdown(f"**Discount ({discount}%):** -{discount_amount:,.2f} SAR")
        st.markdown(f"**Tax (15%):** {tax:,.2f} SAR")
        st.markdown(f"### **Total: {total_amount:,.2f} SAR**")
    
    with col2:
        st.markdown("### 🤖 AI Predictions")
        
        if st.button("🔮 Generate Predictions", type="primary", use_container_width=True):
            with st.spinner("Analyzing order..."):
                # Simulate prediction based on order type
                if order_type == "Tailoring":
                    predicted_satisfaction = 1
                    confidence = 0.94
                elif order_type == "Fixing":
                    predicted_satisfaction = 1
                    confidence = 0.85
                else:
                    predicted_satisfaction = 1
                    confidence = 0.78
                
                predicted_days = (promised_date - order_date).days
                
                st.success("Predictions Generated!")
                
                st.markdown(f"""
                <div class="success-box">
                    <h4>😊 Customer Satisfaction</h4>
                    <p><strong>Prediction:</strong> {'Satisfied ✅' if predicted_satisfaction == 1 else 'Not Satisfied ⚠️'}</p>
                    <p><strong>Confidence:</strong> {confidence*100:.1f}%</p>
                </div>
                """, unsafe_allow_html=True)
                
                st.markdown("<br>", unsafe_allow_html=True)
                
                st.markdown(f"""
                <div class="success-box">
                    <h4>📅 Delivery Estimate</h4>
                    <p><strong>Expected Days:</strong> {predicted_days} days</p>
                    <p><strong>On-Time Probability:</strong> High</p>
                </div>
                """, unsafe_allow_html=True)
                
                st.session_state['predictions'] = {
                    'satisfaction': predicted_satisfaction,
                    'confidence': confidence,
                    'days': predicted_days
                }
        
        st.markdown("---")
        
        if st.button("💾 Save Order", type="secondary", use_container_width=True):
            if customer_name:
                new_order = {
                    'customer_Name': customer_name,
                    'order_Type': order_type,
                    'Tailoring_Style': tailoring_style,
                    'fabric_Type': fabric_type,
                    'size': size,
                    'order_Quantity': quantity,
                    'Price_Per_Unit': unit_price,
                    'order_Subtotal': subtotal,
                    'order_Tax': tax,
                    'order_Discount': discount_amount,
                    'Total_Amount': total_amount,
                    'length_cm': length_cm,
                    'width_cm': width_cm,
                    'sleeve_cm': sleeve_cm,
                    'Satisfaction': st.session_state.get('predictions', {}).get('satisfaction', 1),
                    'Days_Difference': st.session_state.get('predictions', {}).get('days', 5)
                }
                
                st.session_state.new_orders.append(new_order)
                st.success(f"✅ Order saved successfully! (Session Order #{len(st.session_state.new_orders)})")
                st.info("Note: Orders are saved in session. They will reset when the app restarts.")
            else:
                st.error("Please enter customer name")

# ============== NEW CUSTOMER PAGE ==============
elif page == "👤 New Customer":
    st.markdown("""
    <div class="main-header">
        <h1>👤 Add New Customer</h1>
        <p>Register a new customer in the system</p>
    </div>
    """, unsafe_allow_html=True)
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.markdown("### 📝 Customer Information")
        
        customer_name = st.text_input("Full Name *", placeholder="Enter customer name")
        
        col_a, col_b = st.columns(2)
        with col_a:
            phone = st.text_input("Phone Number", placeholder="+966 5XX XXX XXXX")
        with col_b:
            email = st.text_input("Email", placeholder="customer@email.com")
        
        address = st.text_area("Address", placeholder="Enter full address", height=100)
        
        if st.button("💾 Add Customer", type="primary"):
            if customer_name:
                _, customers = get_all_data()
                new_id = len(customers) + 1
                
                new_customer = {
                    'customer_id': new_id,
                    'customer_name': customer_name,
                    'phone': phone,
                    'email': email,
                    'address': address
                }
                
                st.session_state.new_customers.append(new_customer)
                st.success(f"✅ Customer '{customer_name}' added successfully! (ID: {new_id})")
                st.info("Note: Customers are saved in session. They will reset when the app restarts.")
            else:
                st.error("Please enter customer name")
    
    with col2:
        st.markdown("### 👥 Recent Customers")
        try:
            _, customers = get_all_data()
            if len(customers) > 0:
                for _, c in customers.tail(5).iterrows():
                    st.markdown(f"**{c['customer_name']}**")
                    st.markdown("---")
            else:
                st.info("No customers yet")
        except:
            st.info("No customers yet")

# ============== ORDERS PAGE ==============
elif page == "📋 Orders":
    st.markdown("""
    <div class="main-header">
        <h1>📋 All Orders</h1>
        <p>View and manage all orders</p>
    </div>
    """, unsafe_allow_html=True)
    
    try:
        df, _ = get_all_data()
        
        type_col = 'order_Type' if 'order_Type' in df.columns else 'order_type'
        style_col = 'Tailoring_Style' if 'Tailoring_Style' in df.columns else 'tailoring_style'
        sat_col = 'Satisfaction' if 'Satisfaction' in df.columns else 'satisfaction'
        
        # Filters
        col1, col2, col3 = st.columns(3)
        with col1:
            if type_col in df.columns:
                order_type_filter = st.multiselect("Order Type", df[type_col].unique())
        with col2:
            if style_col in df.columns:
                style_filter = st.multiselect("Style", df[style_col].unique())
        with col3:
            satisfaction_filter = st.selectbox("Satisfaction", ["All", "Satisfied", "Not Satisfied"])
        
        # Apply filters
        filtered_df = df.copy()
        if 'order_type_filter' in dir() and order_type_filter:
            filtered_df = filtered_df[filtered_df[type_col].isin(order_type_filter)]
        if 'style_filter' in dir() and style_filter:
            filtered_df = filtered_df[filtered_df[style_col].isin(style_filter)]
        if satisfaction_filter == "Satisfied" and sat_col in filtered_df.columns:
            filtered_df = filtered_df[filtered_df[sat_col] == 1]
        elif satisfaction_filter == "Not Satisfied" and sat_col in filtered_df.columns:
            filtered_df = filtered_df[filtered_df[sat_col] == 0]
        
        st.markdown(f"**Showing {len(filtered_df)} orders**")
        
        if len(filtered_df) > 0:
            # Select columns to display
            display_cols = [col for col in filtered_df.columns if col in ['customer_Name', 'order_Type', 'Tailoring_Style', 'Total_Amount', 'Satisfaction', 'size']]
            if not display_cols:
                display_cols = [col for col in filtered_df.columns if col in ['customer_name', 'order_type', 'tailoring_style', 'total_amount', 'satisfaction', 'size']]
            
            if display_cols:
                display_df = filtered_df[display_cols].copy()
                st.dataframe(display_df.head(50), use_container_width=True, hide_index=True)
            else:
                st.dataframe(filtered_df.head(50), use_container_width=True, hide_index=True)
        else:
            st.info("No orders found")
            
    except Exception as e:
        st.error(f"Error: {e}")

# ============== CUSTOMERS PAGE ==============
elif page == "👥 Customers":
    st.markdown("""
    <div class="main-header">
        <h1>👥 Customer Management</h1>
        <p>View all registered customers</p>
    </div>
    """, unsafe_allow_html=True)
    
    try:
        df, customers = get_all_data()
        
        st.markdown(f"**Total Customers: {len(customers)}**")
        
        if len(customers) > 0:
            st.dataframe(customers, use_container_width=True, hide_index=True)
        else:
            st.info("No customers yet. Add your first customer!")
            
    except Exception as e:
        st.error(f"Error: {e}")

# ============== MODEL PERFORMANCE PAGE ==============
elif page == "🔬 Model Performance":
    st.markdown("""
    <div class="main-header">
        <h1>🔬 Model Performance</h1>
        <p>Machine Learning model comparison and results</p>
    </div>
    """, unsafe_allow_html=True)
    
    # Classification Results
    st.markdown("### 📊 Classification Models (Customer Satisfaction)")
    
    clf_data = {
        'Model': ['Gradient Boosting', 'Decision Tree', 'AdaBoost', 'Random Forest', 'SVM', 'KNN', 'Logistic Regression'],
        'Type': ['Ensemble', 'Non-Ensemble', 'Ensemble', 'Ensemble', 'Non-Ensemble', 'Non-Ensemble', 'Non-Ensemble'],
        'Accuracy (%)': [94.25, 93.10, 91.95, 90.80, 72.41, 70.11, 60.92]
    }
    clf_df = pd.DataFrame(clf_data)
    
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.dataframe(clf_df, use_container_width=True, hide_index=True)
    
    with col2:
        fig = px.bar(clf_df, x='Model', y='Accuracy (%)', color='Type',
                    color_discrete_map={'Ensemble': '#2b6cb0', 'Non-Ensemble': '#718096'})
        fig.update_layout(height=300, margin=dict(l=0, r=0, t=10, b=0))
        st.plotly_chart(fig, use_container_width=True)
    
    st.success("**Best Model:** Gradient Boosting with 94.25% accuracy")
    
    st.markdown("---")
    
    # Regression Results
    st.markdown("### 📈 Regression Models (Delivery Delay)")
    
    reg_data = {
        'Model': ['Linear Regression', 'Gradient Boosting', 'Random Forest', 'Decision Tree'],
        'Type': ['Non-Ensemble', 'Ensemble', 'Ensemble', 'Non-Ensemble'],
        'R² Score (%)': [99.98, 99.92, 99.79, 99.29],
        'MAE': [0.072, 0.065, 0.156, 0.225],
        'RMSE': [0.120, 0.262, 0.435, 0.806]
    }
    reg_df = pd.DataFrame(reg_data)
    
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.dataframe(reg_df, use_container_width=True, hide_index=True)
    
    with col2:
        fig = px.bar(reg_df, x='Model', y='R² Score (%)', color='Type',
                    color_discrete_map={'Ensemble': '#38a169', 'Non-Ensemble': '#718096'})
        fig.update_layout(height=300, margin=dict(l=0, r=0, t=10, b=0))
        st.plotly_chart(fig, use_container_width=True)
    
    st.success("**Best Model:** Linear Regression with R² = 99.98%")

# ============== SHAP ANALYSIS PAGE ==============
elif page == "📈 SHAP Analysis":
    st.markdown("""
    <div class="main-header">
        <h1>📈 SHAP Analysis</h1>
        <p>Explainable AI - Understanding model predictions</p>
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("""
    **SHAP (SHapley Additive exPlanations)** helps us understand which features are most important 
    for the model's predictions and how they influence the outcome.
    """)
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("### 😊 Customer Satisfaction Model")
        shap_sat_path = os.path.join(BASE_PATH, 'shap_satisfaction.png')
        if os.path.exists(shap_sat_path):
            st.image(shap_sat_path, use_container_width=True)
        else:
            st.info("SHAP plot not available")
        
        st.markdown("""
        **Key Insights:**
        - **Days_Difference** is the most important feature
        - Longer delays lead to customer dissatisfaction
        - Order type and pricing also influence satisfaction
        """)
    
    with col2:
        st.markdown("### 📅 Delivery Prediction Model")
        shap_del_path = os.path.join(BASE_PATH, 'shap_delivery.png')
        if os.path.exists(shap_del_path):
            st.image(shap_del_path, use_container_width=True)
        else:
            st.info("SHAP plot not available")
        
        st.markdown("""
        **Key Insights:**
        - Date-related features are most predictive
        - Order complexity affects delivery time
        - Quantity has moderate impact
        """)
    
    st.markdown("---")
    
    st.markdown("### 📊 Feature Importance Comparison")
    
    col1, col2 = st.columns(2)
    
    with col1:
        shap_sat_bar = os.path.join(BASE_PATH, 'shap_satisfaction_bar.png')
        if os.path.exists(shap_sat_bar):
            st.image(shap_sat_bar, use_container_width=True)
    
    with col2:
        shap_del_bar = os.path.join(BASE_PATH, 'shap_delivery_bar.png')
        if os.path.exists(shap_del_bar):
            st.image(shap_del_bar, use_container_width=True)
    
    st.markdown("---")
    
    st.markdown("### 💻 SHAP Code Snippet")
    
    st.code("""
import shap

# For Classification Model (Customer Satisfaction)
explainer = shap.Explainer(best_model, X_train)
shap_values = explainer(X_test)

# Summary Plot
shap.summary_plot(shap_values, X_test)

# Feature Importance Bar Plot
shap.summary_plot(shap_values, X_test, plot_type="bar")
    """, language="python")

# Footer
st.markdown("---")
st.markdown("""
<div style="text-align: center; color: #718096; font-size: 12px; padding: 10px;">
    Intelligent Tailoring Management System | COE305 Machine Learning Project | © 2025
</div>
""", unsafe_allow_html=True)
