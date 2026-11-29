
# Import required libraries
import streamlit as st
import pandas as pd
import plotly.express as px
import joblib
# Configure the page
st.set_page_config(page_title="Used Cars Analytics",page_icon="🚗",layout="wide")

# Customise dashboard fonts and colours
st.markdown("""
<style>

/* Main dashboard background */
.stApp,
[data-testid="stAppViewContainer"] {
    background-color: #F4F6F9;
}

/* Main content font */
.stApp {
    font-family: Arial, sans-serif;
    color: #1E293B;
}

/* Main headings */
.stApp h1, .stApp h2, .stApp h3 {
    color: #1E293B !important;
    font-family: Arial, sans-serif;
    font-weight: 700;
}

/* Body text */
.stApp p {
    color: #64748B;
    font-family: Arial, sans-serif;
}

/* Sidebar background */
[data-testid="stSidebar"] {
    background-color: #0F172A;
}

/* Sidebar default text */
[data-testid="stSidebar"] p,
[data-testid="stSidebar"] label {
    color: #94A3B8;
}

/* Sidebar selected navigation item */
[data-testid="stSidebar"] [aria-checked="true"] {
    background-color: #1E293B;
}

/* Selected navigation text */
[data-testid="stSidebar"] [aria-checked="true"] p {
    color: #FFFFFF !important;
    font-weight: 600;
}
/* Statistics card numbers */
.stat-value {
    color: #FFFFFF !important;
    -webkit-text-fill-color: #FFFFFF !important;
    font-size: 32px;
    font-weight: 700;
}
.stButton > button {
    background-color: #0F172A !important;
    color: #FFFFFF !important;
    border: none !important;
    font-weight: 600;
}

.stButton > button p {
    color: #FFFFFF !important;
}

.stButton > button:hover {
    background-color: #1E293B !important;
    color: #FFFFFF !important;
}
/* Prediction card */
.stApp .prediction-card {
    background-color: #0F172A;
    padding: 25px;
    border-radius: 12px;
    text-align: center;
    margin-top: 15px;
}

/* Prediction card text */
.stApp .prediction-card .prediction-label,
.stApp .prediction-card .prediction-price {
    color: #FFFFFF !important;
    -webkit-text-fill-color: #FFFFFF !important;
}

.stApp .prediction-card .prediction-label {
    font-size: 18px;
    margin-bottom: 35px;
}

.stApp .prediction-card .prediction-price {
    font-size: 40px;
    font-weight: 700;
}
/* Sidebar headings */
[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3 {
    color: #FFFFFF !important;
}

/* Sidebar navigation label */
[data-testid="stSidebar"] label {
    color: #FFFFFF !important;
}

/* Navigation options */
[data-testid="stSidebar"] [role="radiogroup"] label p {
    color: #FFFFFF !important;
}

/* Selected navigation option */
[data-testid="stSidebar"] [aria-checked="true"] p {
    color: #FFFFFF !important;
    font-weight: 600;
}
/* Model metric cards */
.stat-card {
    background-color: #0F172A;
    padding: 25px 15px;
    border-radius: 12px;
    text-align: center;
    min-height: 110px;
}

.stat-card .stat-label {
    color: #FFFFFF !important;
    -webkit-text-fill-color: #FFFFFF !important;
    font-size: 15px;
    margin-bottom: 15px;
}

.stat-card .stat-value {
    color: #FFFFFF !important;
    -webkit-text-fill-color: #FFFFFF !important;
    font-size: 30px;
    font-weight: 700;
}
</style>
""", unsafe_allow_html=True)

# Load the feature-engineered dataset
df = pd.read_csv("data/processed/used_cars_featured.csv")
# Load the trained model and cache it for reuse
@st.cache_resource
def load_model():
    return joblib.load("models/used_car_price_pipeline.pkl")

# Load the trained price prediction pipeline
model = load_model()

# Sidebar navigation
st.sidebar.title("🚗 Used Cars Analytics")

page = st.sidebar.radio("Navigation",["Home", "Data Analytics", "Price Prediction", "Model Insights"])

# Home page
if page == "Home":
    st.title("🚗 Used Cars Price & Mileage Analytics")
    st.write(
        "Explore used car data, understand pricing trends, "
        "and predict the selling price of a used car."
    )
    # Display project statistics in dark coloured cards
    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown(f"""
        <div style="background-color: #0F172A; padding: 25px;
                    border-radius: 12px; border-left: 5px solid #3B82F6;
                    min-height: 130px;">
            <p style="color: #FFFFFF; font-size: 16px;">
                🚗 Total Cars Analysed
            </p>
            <div class="stat-value">
                {len(df):,}
            </div>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown(f"""
        <div style="background-color: #0F172A; padding: 25px;
                    border-radius: 12px; border-left: 5px solid #14B8A6;
                    min-height: 130px;">
            <p style="color: #FFFFFF; font-size: 16px;">
                💰 Average Selling Price
            </p>
            <div class="stat-value">
                ₹{df['selling_price'].mean():,.0f}
            </div>
        </div>
        """, unsafe_allow_html=True)

    with col3:
        st.markdown(f"""
        <div style="background-color: #0F172A; padding: 25px;
                    border-radius: 12px; border-left: 5px solid #F59E0B;
                    min-height: 130px;">
            <p style="color: #FFFFFF; font-size: 16px;">
                🛣️ Average Kilometres Driven
            </p>
            <div class="stat-value">
                {df['km_driven'].mean():,.0f} km
            </div>
        </div>
        """, unsafe_allow_html=True)
# Data Analytics page
elif page == "Data Analytics":
    st.title("📊 Data Analytics")
    st.write(
        "Explore used car prices, driving patterns, "
        "fuel types, transmission and brand distributions."
    )
    # Selling Price Distribution
    st.subheader("Selling Price Distribution")

    fig = px.histogram(
        df,
        x='selling_price',
        nbins=30,
        title="Distribution of Used Car Selling Prices",
        labels={
            'selling_price': 'Selling Price (₹)',
            'count': 'Number of Cars'
        },
        color_discrete_sequence=['#2563EB']
    )

    fig.update_layout(
        template="plotly_white",
        height=450
    )

    st.plotly_chart(fig, use_container_width=True)
    # Kilometres Driven Distribution
    st.subheader("Kilometres Driven Distribution")

    fig = px.histogram(
        df,
        x='km_driven',
        nbins=30,
        title="Distribution of Kilometres Driven",
        labels={
            'km_driven': 'Kilometres Driven',
            'count': 'Number of Cars'
        },
        color_discrete_sequence=['#0D9488']
    )

    fig.update_layout(
        template="plotly_white",
        height=450
    )

    st.plotly_chart(fig, use_container_width=True)
    # Cars by Fuel Type
    st.subheader("Cars by Fuel Type")

    fig = px.histogram(
        df,
        x='fuel',
        color='fuel',
        title="Number of Cars by Fuel Type",
        labels={
            'fuel': 'Fuel Type',
            'count': 'Number of Cars'
        },
        category_orders={
            'fuel': ['Diesel', 'Petrol', 'CNG', 'LPG']
        },
        color_discrete_sequence=[
            '#2563EB', '#0D9488', '#F59E0B', '#8B5CF6'
        ]
    )

    fig.update_layout(
        template="plotly_white",
        height=450,
        showlegend=False
    )

    st.plotly_chart(fig, use_container_width=True)
    # Year-wise Average Selling Price
    st.subheader("Year-wise Average Selling Price")

    year_price = (
        df.groupby('year', as_index=False)['selling_price']
        .mean()
        .sort_values('year')
    )

    fig = px.line(
        year_price,
        x='year',
        y='selling_price',
        markers=True,
        title="Average Selling Price by Manufacturing Year",
        labels={
            'year': 'Manufacturing Year',
            'selling_price': 'Average Selling Price (₹)'
        }
    )

    fig.update_traces(
        line_color='#2563EB',
        marker_color='#0D9488'
    )

    fig.update_layout(
        template="plotly_white",
        height=450
    )

    st.plotly_chart(fig, use_container_width=True)
    # Average Selling Price by Brand
    st.subheader("Average Selling Price by Brand")

    brand_price = (
        df.groupby('brand', as_index=False)['selling_price']
        .mean()
        .sort_values('selling_price', ascending=False)
    )

    fig = px.bar(
        brand_price,
        x='brand',
        y='selling_price',
        title="Average Selling Price Across Car Brands",
        labels={
            'brand': 'Car Brand',
            'selling_price': 'Average Selling Price (₹)'
        },
        color_discrete_sequence=['#2563EB']
    )

    fig.update_layout(
        template="plotly_white",
        height=500,
        xaxis_tickangle=-45
    )

    st.plotly_chart(fig, use_container_width=True)
    # Cars by Transmission Type
    st.subheader("Cars by Transmission Type")

    fig = px.pie(
        df,
        names='transmission',
        title="Distribution of Cars by Transmission Type",
        color='transmission',
        color_discrete_map={
            'Manual': '#2563EB',
            'Automatic': '#0D9488'
        },
        hole=0.4
    )

    fig.update_layout(
        template="plotly_white",
        height=450
    )

    st.plotly_chart(fig, use_container_width=True)
    # Selling Price by Owner Type
    st.subheader("Selling Price by Owner Type")

    fig = px.box(
        df,
        x='owner',
        y='selling_price',
        title="Selling Price Distribution by Owner Type",
        labels={
            'owner': 'Owner Type',
            'selling_price': 'Selling Price (₹)'
        },
        color='owner',
        color_discrete_sequence=px.colors.qualitative.Set2
    )

    fig.update_layout(
        template="plotly_white",
        height=500,
        showlegend=False
    )

    st.plotly_chart(fig, use_container_width=True)

# Price Prediction page
elif page == "Price Prediction":
    st.title("💰 Used Car Price Prediction")
    st.write(
        "Enter the details of a used car to predict its estimated selling price."
    )
    # Collect car details from the user
    col1, col2 = st.columns(2)

    with col1:
        brand = st.selectbox(
            "Car Brand",
            sorted(df['brand'].dropna().unique())
        )

        year = st.number_input(
            "Manufacturing Year",
            min_value=1983,
            max_value=2020,
            value=2018,
            step=1
        )

        km_driven = st.number_input(
            "Kilometres Driven",
            min_value=0,
            value=30000,
            step=1000
        )

        fuel = st.selectbox(
            "Fuel Type",
            sorted(df['fuel'].dropna().unique())
        )

        seller_type = st.selectbox(
            "Seller Type",
            sorted(df['seller_type'].dropna().unique())
        )

    with col2:
        transmission = st.selectbox(
            "Transmission",
            sorted(df['transmission'].dropna().unique())
        )

        owner = st.selectbox(
            "Owner Type",
            sorted(df['owner'].dropna().unique())
        )

        engine_value = st.number_input(
            "Engine Capacity (CC)",
            min_value=500,
            max_value=5000,
            value=1200,
            step=100
        )

        max_power_value = st.number_input(
            "Maximum Power (bhp)",
            min_value=20.0,
            max_value=500.0,
            value=80.0,
            step=5.0
        )

        seats = st.selectbox(
            "Number of Seats",
            sorted(df['seats'].dropna().unique())
        )
    # Calculate additional features required by the model
    car_age = 2020 - year

    if car_age > 0:
        km_per_year = km_driven / car_age
    else:
        km_per_year = None
    # Prepare car details in the format expected by the model
    input_data = pd.DataFrame({
        'car_age': [car_age],
        'km_driven': [km_driven],
        'km_per_year': [km_per_year],
        'engine_value': [engine_value],
        'max_power_value': [max_power_value],
        'seats': [seats],
        'fuel': [fuel],
        'seller_type': [seller_type],
        'transmission': [transmission],
        'owner': [owner],
        'brand': [brand]
    })
    # Predict the selling price when the button is clicked
    if st.button("Predict Selling Price"):

        # Generate the predicted price
        predicted_price = model.predict(input_data)[0]

        # Display the prediction in a styled card
        st.markdown(
            f"""
            <div class="prediction-card">
                <div class="prediction-label">
                    Estimated Selling Price
                </div>
                <div class="prediction-price">
                    ₹{predicted_price:,.0f}
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )
# Model Insights page
elif page == "Model Insights":
    st.title("📈 Model Insights")
    st.write(
        "Understand how well our Random Forest model predicts used car prices."
    )
    # Display model performance metrics in styled cards
    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown(
            f"""
            <div class="stat-card">
                <div class="stat-label">Mean Absolute Error (MAE)</div>
                <div class="stat-value">₹74,961</div>
            </div>
            """,
            unsafe_allow_html=True
        )

    with col2:
        st.markdown(
            f"""
            <div class="stat-card">
                <div class="stat-label">Root Mean Squared Error (RMSE)</div>
                <div class="stat-value">₹129,800</div>
            </div>
            """,
            unsafe_allow_html=True
        )

    with col3:
        st.markdown(
            f"""
            <div class="stat-card">
                <div class="stat-label">R² Score</div>
                <div class="stat-value">0.9232</div>
            </div>
            """,
            unsafe_allow_html=True
        )
    # Display feature importance       
    st.subheader("Feature Importance")

    feature_importance = pd.DataFrame({
        'Feature': [
            'Maximum Power',
            'Car Age',
            'Kilometres Driven',
            'Engine Capacity',
            'Kilometres Per Year',
            'Seats'
        ],
        'Importance': [
            0.616963,
            0.232795,
            0.042063,
            0.023558,
            0.015236,
            0.008856
        ]
    })

    fig = px.bar(
        feature_importance.sort_values('Importance'),
        x='Importance',
        y='Feature',
        orientation='h',
        title="Features Influencing Model Predictions",
        color_discrete_sequence=['#2563EB']
    )

    fig.update_layout(
        template="plotly_white",
        height=450,
        xaxis_title="Importance Score",
        yaxis_title=" "
    )

    st.plotly_chart(fig, use_container_width=True)
