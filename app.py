# ==========================================================
# FINAL DATA SCIENCE CAPSTONE PROJECT
# CUSTOMER CHURN PREDICTION DASHBOARD
# Developed by: Shreyas Rastogi
# ==========================================================

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score,
    recall_score, f1_score,
    confusion_matrix
)

# ==========================================================
# PAGE CONFIGURATION
# ==========================================================

st.set_page_config(
    page_title="Customer Churn Analytics",
    page_icon="📊",
    layout="wide"
)

# ==========================================================
# CUSTOM CSS
# ==========================================================

st.markdown("""
<style>

/* Main blue gradient background */
.stApp {
    background: linear-gradient(
        135deg,
        #061A40,
        #023E8A,
        #0077B6
    );
    color: white;
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background-color: #001233;
}

/* Main title */
.title {
    background: linear-gradient(100deg, #001233, #0077B6);
    padding: 25px;
    border-radius: 15px;
    color: white;
    text-align: center;
}

/* Headings and text */
.stApp h1,
.stApp h2,
.stApp h3,
.stApp p,
.stApp label {
    color: white;
}

/* Metric cards */
div[data-testid="stMetric"] {
    background-color: #023E8A;
    padding: 20px;
    border-radius: 12px;
    border: 1px solid #48CAE4;
}

div[data-testid="stMetric"] label,
div[data-testid="stMetricValue"] {
    color: white !important;
}

/* Buttons */
.stButton button {
    background-color: #00B4D8;
    color: white;
    border-radius: 10px;
    border: none;
}

/* Download button */
.stDownloadButton button {
    background-color: #0077B6;
    color: white;
    border-radius: 10px;
}

/* Input fields */
.stTextInput input,
.stNumberInput input,
.stSelectbox div[data-baseweb="select"] {
    background-color: white;
    color: #001233;
}

</style>
""", unsafe_allow_html=True)

# ==========================================================
# HEADER
# ==========================================================

st.markdown("""
<div class="title">
<h1>Customer Churn Prediction System</h1>
<h3>Final Data Science Capstone Project</h3>
<p>Developed by: Shreyas Rastogi</p>
</div>
""", unsafe_allow_html=True)

st.write("")

# ==========================================================
# DATASET GENERATION AND MODEL TRAINING
# ==========================================================

@st.cache_resource
def train_model():

    np.random.seed(42)

    n = 1000

    df = pd.DataFrame({

        "Age": np.random.randint(18, 70, n),

        "Tenure": np.random.randint(1, 72, n),

        "MonthlyCharges": np.random.randint(200, 2000, n),

        "SupportCalls": np.random.randint(0, 10, n),

        "Contract": np.random.choice([0, 1], n),

        "PaymentDelay": np.random.randint(0, 15, n)

    })

    risk = (
        0.7
        + 0.03 * df["SupportCalls"]
        + 0.025 * df["PaymentDelay"]
        - 0.025 * df["Tenure"]
        - 0.5 * df["Contract"]
    )

    probability = 1 / (1 + np.exp(-risk))

    df["Churn"] = np.random.binomial(1, probability)

    X = df.drop("Churn", axis=1)

    y = df["Churn"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    scaler = StandardScaler()

    X_train = scaler.fit_transform(X_train)

    X_test = scaler.transform(X_test)

    model = RandomForestClassifier(
        n_estimators=100,
        random_state=42,
        class_weight="balanced"
    )

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)

    precision = precision_score(
        y_test, predictions, zero_division=0
    )

    recall = recall_score(
        y_test, predictions, zero_division=0
    )

    f1 = f1_score(
        y_test, predictions, zero_division=0
    )

    return (
        df, model, scaler, X.columns,
        accuracy, precision, recall,
        f1, y_test, predictions
    )


(
    df, model, scaler, features,
    accuracy, precision, recall,
    f1, y_test, predictions
) = train_model()

# ==========================================================
# SIDEBAR
# ==========================================================

st.sidebar.title("📊 Navigation")

page = st.sidebar.radio(
    "Select Dashboard",
    [
        "Business Overview",
        "Exploratory Data Analysis",
        "Machine Learning Model",
        "Customer Prediction",
        "Business Recommendations"
    ]
)

# ==========================================================
# PAGE 1: BUSINESS OVERVIEW
# ==========================================================

if page == "Business Overview":

    st.header("Business Performance Dashboard")

    total_customers = len(df)

    churned = int(df["Churn"].sum())

    retained = total_customers - churned

    churn_rate = df["Churn"].mean() * 100

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Total Customers", total_customers)

    col2.metric("Churned Customers", churned)

    col3.metric("Retained Customers", retained)

    col4.metric("Churn Rate", f"{churn_rate:.2f}%")

    st.divider()

    st.subheader("Customer Churn Summary")

    fig, ax = plt.subplots(figsize=(8, 4))

    sns.countplot(
        data=df,
        x="Churn",
        ax=ax
    )

    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Retained", "Churned"])
    ax.set_title("Customer Churn Distribution")

    st.pyplot(fig)

    plt.close(fig)

# ==========================================================
# PAGE 2: EXPLORATORY DATA ANALYSIS
# ==========================================================

elif page == "Exploratory Data Analysis":

    st.header("Exploratory Data Analysis")

    st.subheader("Dataset Preview")

    st.dataframe(df.head(20), use_container_width=True)

    col1, col2 = st.columns(2)

    with col1:

        st.subheader("Tenure Distribution")

        fig, ax = plt.subplots()

        sns.histplot(
            df["Tenure"],
            kde=True,
            ax=ax
        )

        st.pyplot(fig)

        plt.close(fig)

    with col2:

        st.subheader("Monthly Charges Distribution")

        fig, ax = plt.subplots()

        sns.histplot(
            df["MonthlyCharges"],
            kde=True,
            ax=ax
        )

        st.pyplot(fig)

        plt.close(fig)

    st.subheader("Correlation Heatmap")

    fig, ax = plt.subplots(figsize=(10, 6))

    sns.heatmap(
        df.corr(),
        annot=True,
        cmap="coolwarm",
        ax=ax
    )

    st.pyplot(fig)

    plt.close(fig)

# ==========================================================
# PAGE 3: MACHINE LEARNING MODEL
# ==========================================================

elif page == "Machine Learning Model":

    st.header("Random Forest Model Evaluation")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Accuracy", f"{accuracy*100:.2f}%")

    col2.metric("Precision", f"{precision*100:.2f}%")

    col3.metric("Recall", f"{recall*100:.2f}%")

    col4.metric("F1 Score", f"{f1*100:.2f}%")

    st.subheader("Confusion Matrix")

    cm = confusion_matrix(y_test, predictions)

    fig, ax = plt.subplots()

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        ax=ax
    )

    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")

    st.pyplot(fig)

    plt.close(fig)

    st.subheader("Feature Importance")

    importance = pd.Series(
        model.feature_importances_,
        index=features
    ).sort_values()

    fig, ax = plt.subplots()

    importance.plot(
        kind="barh",
        ax=ax
    )

    ax.set_title("Important Churn Factors")

    st.pyplot(fig)

    plt.close(fig)

# ==========================================================
# PAGE 4: CUSTOMER CHURN PREDICTION
# ==========================================================

elif page == "Customer Prediction":

    st.header("Individual Customer Churn Prediction")

    with st.form("prediction_form"):

        col1, col2 = st.columns(2)

        with col1:

            age = st.slider(
                "Customer Age",
                18, 70, 30
            )

            tenure = st.slider(
                "Customer Tenure",
                1, 72, 12
            )

            monthly = st.number_input(
                "Monthly Charges",
                min_value=200,
                max_value=2000,
                value=1000
            )

        with col2:

            support = st.slider(
                "Support Calls",
                0, 10, 2
            )

            contract = st.selectbox(
                "Contract Type",
                ["Monthly", "Long-Term"]
            )

            delay = st.slider(
                "Payment Delay",
                0, 15, 2
            )

        submit = st.form_submit_button(
            "Predict Customer Churn"
        )

    if submit:

        contract_value = (
            0 if contract == "Monthly" else 1
        )

        customer = pd.DataFrame(
            [[
                age,
                tenure,
                monthly,
                support,
                contract_value,
                delay
            ]],
            columns=features
        )

        customer_scaled = scaler.transform(customer)

        prediction = model.predict(customer_scaled)[0]

        probability = model.predict_proba(
            customer_scaled
        )[0][1]

        st.divider()

        st.subheader("Prediction Results")

        st.metric(
            "Churn Probability",
            f"{probability*100:.2f}%"
        )

        st.progress(float(probability))

        if prediction == 1:

            st.error("Customer is predicted to churn.")

            st.warning(
                "Recommended Action: Provide retention offers, "
                "improve customer support and monitor payment delays."
            )

        else:

            st.success("Customer is predicted to stay.")

            st.info(
                "Recommended Action: Maintain engagement "
                "and customer satisfaction."
            )

# ==========================================================
# PAGE 5: BUSINESS RECOMMENDATIONS
# ==========================================================

elif page == "Business Recommendations":

    st.header("Business Insights & Recommendations")

    st.subheader("Key Business Findings")

    st.write(
        f"Total customers analyzed: {len(df)}"
    )

    st.write(
        f"Customer churn rate: {df['Churn'].mean()*100:.2f}%"
    )

    st.write(
        f"Average customer tenure: {df['Tenure'].mean():.2f} months"
    )

    st.subheader("Actionable Recommendations")

    recommendations = [
        "Identify customers with high churn probability.",
        "Improve customer support services.",
        "Introduce customer loyalty programs.",
        "Monitor delayed customer payments.",
        "Provide personalized retention offers.",
        "Improve long-term customer engagement."
    ]

    for item in recommendations:

        st.write("✅", item)

# ==========================================================
# DATA DOWNLOAD
# ==========================================================

st.sidebar.divider()

st.sidebar.subheader("Download Dataset")

csv = df.to_csv(index=False).encode("utf-8")

st.sidebar.download_button(
    "Download Customer Dataset",
    data=csv,
    file_name="Customer_Churn_Dataset.csv",
    mime="text/csv"
)

st.sidebar.success("Dashboard Ready")

# ==========================================================
# FOOTER
# ==========================================================

st.divider()

st.markdown(
    "<center>Final Data Science Capstone Project | "
    "Developed by Shreyas Rastogi</center>",
    unsafe_allow_html=True
)