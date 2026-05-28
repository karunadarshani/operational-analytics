import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import plotly.express as px
import plotly.graph_objects as go
from sklearn.cluster import KMeans
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.decomposition import PCA
import io

# =============================================
# PAGE CONFIGURATION (must be first st. call)
# =============================================
st.set_page_config(
    page_title="Operational Analytics Platform",
    page_icon="📊",
    layout="wide"
)

# =============================================
# HELPER FUNCTIONS
# =============================================

def preprocess_data(df):
    """Clean and engineer features"""
    df = df.copy()

    # Handle missing values
    num_cols = df.select_dtypes(include=[np.number]).columns
    for col in num_cols:
        df[col].fillna(df[col].median(), inplace=True)
    cat_cols = df.select_dtypes(include=["object"]).columns
    for col in cat_cols:
        df[col].fillna(df[col].mode()[0], inplace=True)

    # Encode categoricals
    le = LabelEncoder()
    for col in cat_cols:
        if col not in ["job_id"]:
            df[f"{col}_encoded"] = le.fit_transform(df[col])

    # Feature engineering
    if "output_units" in df.columns and "processing_time_min" in df.columns:
        df["efficiency_ratio"] = df["output_units"] / (df["processing_time_min"] + 1)
        df["error_rate"] = df["error_count"] / (df["output_units"] + 1)
        df["workload_pressure"] = df["queue_length"] * df["processing_time_min"]

    return df


def get_features(df):
    """Return numerical feature columns available for ML"""
    preferred = [
        "processing_time_min", "queue_length", "error_count",
        "operator_experience_yrs", "output_units",
        "efficiency_ratio", "error_rate", "workload_pressure"
    ]
    return [c for c in preferred if c in df.columns]


def run_kmeans_pipeline(X_scaled, df, k):
    """Run K-Means and return labeled dataframe"""
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    df["cluster"] = kmeans.fit_predict(X_scaled)
    return df, kmeans


def run_anomaly_pipeline(X_scaled, df, contamination):
    """Run Isolation Forest and return labeled dataframe"""
    iso = IsolationForest(n_estimators=100,
                          contamination=contamination,
                          random_state=42)
    df["anomaly_label"] = iso.fit_predict(X_scaled)
    df["anomaly_score"] = iso.score_samples(X_scaled)
    df["is_anomaly"] = df["anomaly_label"] == -1
    return df


# =============================================
# SIDEBAR — CONTROLS
# =============================================
st.sidebar.title("⚙️ Controls")
st.sidebar.markdown("---")

uploaded_file = st.sidebar.file_uploader(
    "Upload your CSV file",
    type=["csv"],
    help="Upload an operational data CSV file"
)

# Use uploaded file OR default sample data
if uploaded_file:
    df_raw = pd.read_csv(uploaded_file)
    st.sidebar.success(f"Loaded: {len(df_raw)} rows, {len(df_raw.columns)} columns")
else:
    st.sidebar.info("No file uploaded — showing sample data")
    try:
        df_raw = pd.read_csv("data/sample_operations.csv")
    except FileNotFoundError:
        # Create tiny inline sample if no file exists
        np.random.seed(42)
        df_raw = pd.DataFrame({
            "job_id": range(1, 201),
            "machine_id": [f"M{i%5+1}" for i in range(200)],
            "job_type": np.random.choice(["assembly", "packaging", "quality_check"], 200),
            "start_hour": np.random.randint(0, 24, 200),
            "processing_time_min": np.abs(np.random.normal(30, 8, 200)),
            "queue_length": np.random.randint(0, 20, 200),
            "error_count": np.random.randint(0, 5, 200),
            "operator_experience_yrs": np.random.uniform(1, 15, 200),
            "output_units": np.abs(np.random.normal(100, 20, 200)),
        })
        # Inject anomalies
        df_raw.loc[:9, "processing_time_min"] = 350
        df_raw.loc[:9, "error_count"] = 40

st.sidebar.markdown("---")
n_clusters = st.sidebar.slider("Number of clusters (K)", 2, 8, 3)
contamination = st.sidebar.slider("Anomaly sensitivity", 0.01, 0.2, 0.05, 0.01,
                                   help="Higher = more anomalies flagged")
st.sidebar.markdown("---")
st.sidebar.markdown("**About this app**")
st.sidebar.caption("ML-powered operational analytics. Upload your data and explore clusters and anomalies.")

# =============================================
# PREPROCESS DATA
# =============================================
df = preprocess_data(df_raw)
feature_cols = get_features(df)
X = df[feature_cols].copy()
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

df, _ = run_kmeans_pipeline(X_scaled, df, n_clusters)
df = run_anomaly_pipeline(X_scaled, df, contamination)

# =============================================
# MAIN PAGE
# =============================================
st.title("📊 AI-Powered Operational Analytics Platform")
st.markdown("Analyze operational data using **K-Means clustering** and **Isolation Forest anomaly detection**.")
st.markdown("---")

# ---- Top KPI Cards ----
col1, col2, col3, col4 = st.columns(4)
col1.metric("Total Records", len(df))
col2.metric("Clusters Found", n_clusters)
col3.metric("Anomalies Flagged", int(df["is_anomaly"].sum()))
col4.metric("Anomaly Rate", f"{df['is_anomaly'].mean()*100:.1f}%")

st.markdown("---")

# =============================================
# TAB LAYOUT
# =============================================
tab1, tab2, tab3, tab4 = st.tabs(["📁 Raw Data", "🔵 Clusters", "🔴 Anomalies", "📥 Download"])

# ---- TAB 1: Raw Data ----
with tab1:
    st.subheader("Dataset Preview")

    # Filter controls
    if "job_type" in df.columns:
        job_filter = st.multiselect("Filter by Job Type",
                                    df["job_type"].unique(),
                                    default=list(df["job_type"].unique()))
        df_filtered = df[df["job_type"].isin(job_filter)]
    else:
        df_filtered = df

    st.dataframe(df_filtered.head(100), use_container_width=True)
    st.caption(f"Showing first 100 of {len(df_filtered)} rows")

    # Basic stats
    st.subheader("Statistical Summary")
    st.dataframe(df[feature_cols].describe().round(2), use_container_width=True)

# ---- TAB 2: Clusters ----
with tab2:
    st.subheader("K-Means Cluster Analysis")

    left, right = st.columns([3, 2])

    with left:
        # PCA scatter plot
        pca = PCA(n_components=2)
        X_2d = pca.fit_transform(X_scaled)
        df_plot = pd.DataFrame({
            "PC1": X_2d[:, 0],
            "PC2": X_2d[:, 1],
            "Cluster": df["cluster"].astype(str),
        })
        if "job_type" in df.columns:
            df_plot["job_type"] = df["job_type"].values

        fig = px.scatter(
            df_plot, x="PC1", y="PC2",
            color="Cluster",
            title=f"Cluster Visualization (PCA) — k={n_clusters}",
            opacity=0.7,
            color_discrete_sequence=px.colors.qualitative.Bold,
        )
        fig.update_layout(height=400)
        st.plotly_chart(fig, use_container_width=True)

        explained = pca.explained_variance_ratio_.sum() * 100
        st.caption(f"PCA explains {explained:.1f}% of variance. Each dot = one operational record.")

    with right:
        # Cluster summary table
        st.markdown("**Cluster Statistics**")
        summary = df.groupby("cluster")[feature_cols[:5]].mean().round(2)
        st.dataframe(summary, use_container_width=True)

        # Cluster sizes
        st.markdown("**Records per Cluster**")
        sizes = df["cluster"].value_counts().reset_index()
        sizes.columns = ["Cluster", "Count"]
        fig2 = px.bar(sizes, x="Cluster", y="Count",
                      color="Cluster",
                      color_discrete_sequence=px.colors.qualitative.Bold)
        fig2.update_layout(height=220, showlegend=False)
        st.plotly_chart(fig2, use_container_width=True)

    # Feature comparison across clusters
    st.markdown("---")
    st.subheader("Feature Distribution by Cluster")
    selected_feature = st.selectbox("Choose feature to compare", feature_cols)
    fig3 = px.box(df, x="cluster", y=selected_feature,
                  color="cluster",
                  title=f"{selected_feature} by Cluster",
                  color_discrete_sequence=px.colors.qualitative.Bold)
    st.plotly_chart(fig3, use_container_width=True)

# ---- TAB 3: Anomalies ----
with tab3:
    st.subheader("Anomaly Detection — Isolation Forest")

    left2, right2 = st.columns([3, 2])

    with left2:
        # Scatter plot with anomalies highlighted
        x_feat = "processing_time_min" if "processing_time_min" in df.columns else feature_cols[0]
        y_feat = "error_count" if "error_count" in df.columns else feature_cols[1]

        fig4 = px.scatter(
            df,
            x=x_feat, y=y_feat,
            color="is_anomaly",
            color_discrete_map={False: "#4CAF50", True: "#F44336"},
            symbol="is_anomaly",
            symbol_map={False: "circle", True: "x"},
            opacity=0.7,
            title="Anomalies: Processing Time vs Error Count",
            labels={"is_anomaly": "Anomaly?"}
        )
        fig4.update_layout(height=400)
        st.plotly_chart(fig4, use_container_width=True)

    with right2:
        # Anomaly score distribution
        fig5 = go.Figure()
        fig5.add_trace(go.Histogram(
            x=df[df["is_anomaly"] == False]["anomaly_score"],
            name="Normal", marker_color="#4CAF50", opacity=0.7, nbinsx=30
        ))
        fig5.add_trace(go.Histogram(
            x=df[df["is_anomaly"] == True]["anomaly_score"],
            name="Anomaly", marker_color="#F44336", opacity=0.8, nbinsx=15
        ))
        fig5.update_layout(
            title="Anomaly Score Distribution",
            barmode="overlay", height=300
        )
        st.plotly_chart(fig5, use_container_width=True)

        # Stats
        st.markdown("**Anomaly Summary**")
        anom_stats = df[df["is_anomaly"] == True][feature_cols[:4]].describe().round(2)
        st.dataframe(anom_stats, use_container_width=True)

    # Anomaly records table
    st.markdown("---")
    st.subheader("Flagged Anomaly Records")
    anomaly_records = df[df["is_anomaly"] == True].sort_values("anomaly_score")
    display_cols = ["job_id"] + feature_cols[:5] + ["anomaly_score"] if "job_id" in df.columns else feature_cols[:5] + ["anomaly_score"]
    st.dataframe(anomaly_records[display_cols].head(50), use_container_width=True)

# ---- TAB 4: Download ----
with tab4:
    st.subheader("Export Results")
    st.markdown("Download the processed data with cluster labels and anomaly flags.")

    result_df = df.copy()

    # Convert to CSV for download
    csv_buffer = io.StringIO()
    result_df.to_csv(csv_buffer, index=False)
    csv_str = csv_buffer.getvalue()

    col_a, col_b = st.columns(2)
    with col_a:
        st.download_button(
            label="📥 Download Full Results (CSV)",
            data=csv_str,
            file_name="operational_analytics_results.csv",
            mime="text/csv"
        )
    with col_b:
        anomalies_only = df[df["is_anomaly"] == True]
        csv_anom = anomalies_only.to_csv(index=False)
        st.download_button(
            label="🔴 Download Anomalies Only (CSV)",
            data=csv_anom,
            file_name="anomalies_only.csv",
            mime="text/csv"
        )

    st.markdown("**Column legend:**")
    st.markdown("- `cluster` — K-Means cluster ID (0, 1, 2...)")
    st.markdown("- `is_anomaly` — True if flagged as anomaly")
    st.markdown("- `anomaly_score` — Lower = more anomalous")
    st.markdown("- `efficiency_ratio` — output_units / processing_time_min")