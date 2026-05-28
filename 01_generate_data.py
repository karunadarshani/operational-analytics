# import pandas as pd
# import numpy as np
# import random

# np.random.seed(42)
# n = 500  # 500 rows of operational records

# # --- Generate normal operational data ---
# data = {
#     "job_id": range(1, n + 1),
#     "machine_id": [f"M{random.randint(1, 10)}" for _ in range(n)],
#     "job_type": np.random.choice(["assembly", "packaging", "quality_check", "maintenance"], n),
#     "start_hour": np.random.randint(0, 24, n),
#     "processing_time_min": np.random.normal(loc=30, scale=8, size=n).clip(5, 80),
#     "queue_length": np.random.randint(0, 20, n),
#     "error_count": np.random.randint(0, 5, n),
#     "operator_experience_yrs": np.random.uniform(0.5, 15, n),
#     "output_units": np.random.normal(loc=100, scale=20, size=n).clip(20, 200),
# }

# df = pd.DataFrame(data)

# # --- Inject anomalies (10 rows with extreme values) ---
# anomaly_indices = np.random.choice(n, 10, replace=False)
# df.loc[anomaly_indices, "processing_time_min"] = np.random.uniform(200, 400, 10)
# df.loc[anomaly_indices, "error_count"] = np.random.randint(20, 50, 10)
# df.loc[anomaly_indices, "output_units"] = np.random.uniform(1, 10, 10)

# # Save to CSV
# df.to_csv("data/sample_operations.csv", index=False)

# print("Dataset created! Shape:", df.shape)
# print(df.head())

# import pandas as pd
# import numpy as np
# from sklearn.preprocessing import StandardScaler, LabelEncoder

# def load_and_preprocess(filepath):
#     # ---- Step 1: Load data ----
#     df = pd.read_csv(filepath)
#     print("Original shape:", df.shape)
#     print("\nMissing values:\n", df.isnull().sum())

#     # ---- Step 2: Handle missing values ----
#     # For numerical columns: fill missing with median
#     num_cols = df.select_dtypes(include=[np.number]).columns
#     for col in num_cols:
#         df[col].fillna(df[col].median(), inplace=True)

#     # For categorical columns: fill missing with mode (most common value)
#     cat_cols = df.select_dtypes(include=["object"]).columns
#     for col in cat_cols:
#         df[col].fillna(df[col].mode()[0], inplace=True)

#     # ---- Step 3: Encode categorical columns ----
#     # Label Encoding: converts text categories to numbers
#     # "assembly"→0, "packaging"→1, "quality_check"→2, "maintenance"→3
#     le = LabelEncoder()
#     df["job_type_encoded"] = le.fit_transform(df["job_type"])
#     df["machine_id_encoded"] = le.fit_transform(df["machine_id"])

#     # ---- Step 4: Feature Engineering ----
#     # Create NEW features from existing ones
#     # These capture relationships the raw columns miss

#     # Efficiency ratio: how much output per unit of processing time
#     df["efficiency_ratio"] = df["output_units"] / (df["processing_time_min"] + 1)

#     # Error rate: errors relative to output
#     df["error_rate"] = df["error_count"] / (df["output_units"] + 1)

#     # Is it a peak hour? (shift work: 8-16 is day shift)
#     df["is_peak_hour"] = ((df["start_hour"] >= 8) & (df["start_hour"] <= 16)).astype(int)

#     # Workload pressure: queue × processing time
#     df["workload_pressure"] = df["queue_length"] * df["processing_time_min"]

#     print("\nAfter feature engineering, shape:", df.shape)
#     print("New features: efficiency_ratio, error_rate, is_peak_hour, workload_pressure")

#     # ---- Step 5: Select features for ML ----
#     # Only use numerical features (ML models need numbers)
#     feature_cols = [
#         "processing_time_min", "queue_length", "error_count",
#         "operator_experience_yrs", "output_units",
#         "efficiency_ratio", "error_rate", "workload_pressure"
#     ]

#     X = df[feature_cols].copy()

#     # ---- Step 6: Feature Scaling (StandardScaler) ----
#     # Makes all features have mean=0 and std=1
#     # Important! K-Means uses distances, so scale matters
#     # Without scaling: processing_time (range 5-400) would dominate queue_length (range 0-20)
#     scaler = StandardScaler()
#     X_scaled = scaler.fit_transform(X)
#     X_scaled = pd.DataFrame(X_scaled, columns=feature_cols)

#     print("\nScaled features (first 3 rows):")
#     print(X_scaled.head(3))

#     return df, X_scaled, scaler, feature_cols

# # Test it
# if __name__ == "__main__":
#     df, X_scaled, scaler, features = load_and_preprocess("data/sample_operations.csv")

# import pandas as pd
# import numpy as np
# import matplotlib.pyplot as plt
# from sklearn.cluster import KMeans
# from sklearn.decomposition import PCA
# from sklearn.metrics import silhouette_score

# from preprocess import load_and_preprocess  # import our previous file

# def find_best_k(X_scaled, max_k=10):
#     """
#     Elbow Method: run K-Means for k=2 to k=10
#     Plot the inertia (how tight clusters are)
#     The 'elbow' in the curve = best k
#     """
#     inertias = []
#     silhouette_scores = []
#     k_range = range(2, max_k + 1)

#     for k in k_range:
#         kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
#         kmeans.fit(X_scaled)
#         inertias.append(kmeans.inertia_)
#         score = silhouette_score(X_scaled, kmeans.labels_)
#         silhouette_scores.append(score)
#         print(f"k={k}: Inertia={kmeans.inertia_:.0f}, Silhouette={score:.3f}")

#     # Plot elbow curve
#     fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

#     ax1.plot(k_range, inertias, 'bo-')
#     ax1.set_xlabel("Number of clusters (k)")
#     ax1.set_ylabel("Inertia (lower = tighter clusters)")
#     ax1.set_title("Elbow Method — Choose k")
#     ax1.grid(True, alpha=0.3)

#     ax2.plot(k_range, silhouette_scores, 'go-')
#     ax2.set_xlabel("Number of clusters (k)")
#     ax2.set_ylabel("Silhouette Score (higher = better)")
#     ax2.set_title("Silhouette Score — Validate k")
#     ax2.grid(True, alpha=0.3)

#     plt.tight_layout()
#     plt.savefig("elbow_curve.png", dpi=150)
#     plt.show()
#     print("\nSaved elbow_curve.png")

# def run_kmeans(X_scaled, df, n_clusters=3):
#     """
#     Run K-Means with the chosen k
#     Add cluster labels back to original dataframe
#     """
#     print(f"\nRunning K-Means with k={n_clusters}...")

#     kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
#     cluster_labels = kmeans.fit_predict(X_scaled)  # array: [0, 2, 1, 0, 0, 2, ...]

#     # Add cluster labels to original dataframe
#     df["cluster"] = cluster_labels

#     # ---- Interpret each cluster ----
#     print("\n=== Cluster Summary ===")
#     cluster_summary = df.groupby("cluster").agg({
#         "processing_time_min": "mean",
#         "error_count": "mean",
#         "output_units": "mean",
#         "efficiency_ratio": "mean",
#         "workload_pressure": "mean"
#     }).round(2)
#     print(cluster_summary)

#     # ---- Name clusters based on characteristics ----
#     # Look at the summary and manually interpret
#     # Example: cluster with lowest processing_time + highest output = "Efficient"
#     cluster_names = {}
#     for c in range(n_clusters):
#         c_data = df[df["cluster"] == c]
#         if c_data["efficiency_ratio"].mean() > df["efficiency_ratio"].quantile(0.66):
#             cluster_names[c] = "High Efficiency"
#         elif c_data["error_count"].mean() > df["error_count"].quantile(0.66):
#             cluster_names[c] = "High Error Rate"
#         else:
#             cluster_names[c] = "Average Operations"

#     df["cluster_name"] = df["cluster"].map(cluster_names)
#     print("\nCluster Names:", cluster_names)

#     # ---- Visualize clusters using PCA (reduce to 2D for plotting) ----
#     # PCA: compresses 8 features → 2 dimensions so we can plot it
#     pca = PCA(n_components=2)
#     X_2d = pca.fit_transform(X_scaled)

#     plt.figure(figsize=(9, 6))
#     colors = ["#2196F3", "#4CAF50", "#F44336", "#FF9800", "#9C27B0"]
#     for cluster_id in range(n_clusters):
#         mask = cluster_labels == cluster_id
#         label = cluster_names.get(cluster_id, f"Cluster {cluster_id}")
#         plt.scatter(X_2d[mask, 0], X_2d[mask, 1],
#                     c=colors[cluster_id], label=label,
#                     alpha=0.7, s=50)

#     plt.xlabel("Principal Component 1")
#     plt.ylabel("Principal Component 2")
#     plt.title("K-Means Clusters (PCA Projection)")
#     plt.legend()
#     plt.grid(True, alpha=0.3)
#     plt.tight_layout()
#     plt.savefig("clusters.png", dpi=150)
#     plt.show()
#     print("Saved clusters.png")

#     return df, kmeans

# if __name__ == "__main__":
#     df, X_scaled, scaler, features = load_and_preprocess("data/sample_operations.csv")
#     find_best_k(X_scaled)
#     df_clustered, model = run_kmeans(X_scaled, df, n_clusters=3)
#     df_clustered.to_csv("data/clustered_operations.csv", index=False)
#     print("\nSaved clustered_operations.csv")

# import pandas as pd
# import numpy as np
# import matplotlib.pyplot as plt
# from sklearn.ensemble import IsolationForest
# from sklearn.preprocessing import StandardScaler

# from preprocess import load_and_preprocess

# def detect_anomalies(X_scaled, df, contamination=0.05):
#     """
#     Isolation Forest: finds data points that are 'isolated' quickly
#     contamination=0.05 means we expect ~5% of data to be anomalies

#     How it works:
#     - Randomly pick a feature and a random split point
#     - Keep splitting until data point is isolated (alone)
#     - Normal points need MANY splits (they're surrounded by similar points)
#     - Anomalies need FEW splits (they're already different from everyone)
#     - Anomaly score = how few splits were needed
#     """
#     print("Running Isolation Forest anomaly detection...")
#     print(f"Expecting about {contamination*100:.0f}% anomalies = ~{int(len(df)*contamination)} rows\n")

#     iso_forest = IsolationForest(
#         n_estimators=100,      # 100 decision trees in the forest
#         contamination=contamination,  # expected % of anomalies
#         random_state=42
#     )

#     # fit_predict returns: 1 = normal, -1 = anomaly
#     predictions = iso_forest.fit_predict(X_scaled)
#     scores = iso_forest.score_samples(X_scaled)  # raw anomaly score

#     df["anomaly"] = predictions                  # 1 or -1
#     df["anomaly_score"] = scores                 # lower score = more anomalous
#     df["is_anomaly"] = df["anomaly"] == -1       # True/False column

#     # ---- Summary ----
#     n_anomalies = df["is_anomaly"].sum()
#     print(f"Anomalies detected: {n_anomalies} out of {len(df)} records ({n_anomalies/len(df)*100:.1f}%)")

#     # ---- Show the worst anomalies ----
#     print("\nTop 10 Most Anomalous Records:")
#     worst = df.nsmallest(10, "anomaly_score")[
#         ["job_id", "processing_time_min", "error_count", "output_units",
#          "efficiency_ratio", "anomaly_score"]
#     ]
#     print(worst.to_string(index=False))

#     # ---- Plot anomaly scores ----
#     fig, axes = plt.subplots(1, 2, figsize=(13, 5))

#     # Plot 1: Score distribution
#     axes[0].hist(scores[predictions == 1], bins=30, alpha=0.7,
#                  color="#4CAF50", label="Normal")
#     axes[0].hist(scores[predictions == -1], bins=15, alpha=0.8,
#                  color="#F44336", label="Anomaly")
#     threshold = np.percentile(scores, 5)

#     axes[0].axvline(
#       x=threshold,
#       color="black",
#       linestyle="--",
#       label=f"Threshold: {threshold:.2f}"
# )
#     axes[0].set_xlabel("Anomaly Score (lower = more anomalous)")
#     axes[0].set_ylabel("Count")
#     axes[0].set_title("Anomaly Score Distribution")
#     axes[0].legend()
#     axes[0].grid(True, alpha=0.3)

#     # Plot 2: Processing time vs Error count (color = anomaly)
#     normal = df[df["is_anomaly"] == False]
#     anomalies = df[df["is_anomaly"] == True]
#     axes[1].scatter(normal["processing_time_min"], normal["error_count"],
#                     c="#4CAF50", alpha=0.5, s=30, label="Normal")
#     axes[1].scatter(anomalies["processing_time_min"], anomalies["error_count"],
#                     c="#F44336", alpha=0.9, s=80, marker="X", label="Anomaly", zorder=5)
#     axes[1].set_xlabel("Processing Time (min)")
#     axes[1].set_ylabel("Error Count")
#     axes[1].set_title("Anomalies: Processing Time vs Errors")
#     axes[1].legend()
#     axes[1].grid(True, alpha=0.3)

#     plt.tight_layout()
#     plt.savefig("anomalies.png", dpi=150)
#     plt.show()
#     print("Saved anomalies.png")

#     return df

# if __name__ == "__main__":
#     df, X_scaled, scaler, features = load_and_preprocess("data/sample_operations.csv")
#     df_result = detect_anomalies(X_scaled, df)
#     df_result.to_csv("data/final_results.csv", index=False)
#     print("\nSaved final_results.csv")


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