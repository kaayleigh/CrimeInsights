import streamlit as st  # Used to build the dashboard
import pandas as pd     # Used for loading and filtering data
import matplotlib.pyplot as plt  # Used for charts
import numpy as np      # Used for calculations

from sklearn.cluster import KMeans  # Groups areas with similar crime patterns
from sklearn.preprocessing import StandardScaler  # Scales data before clustering
from sklearn.linear_model import LinearRegression  # Used for predictions
from sklearn.decomposition import PCA  # Reduces data for plotting
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay  # Used for evaluation

# ---------------------------------------------------------
# Page setup
# ---------------------------------------------------------
# Sets the layout and page title
st.set_page_config(layout="wide", page_title="CrimeInsights")

# Main title at the top
st.markdown("<h3 style='margin-top: 0; margin-bottom: 0.5rem;'>CrimeInsights | Crime Data Analysis</h3>", unsafe_allow_html=True)

# ---------------------------------------------------------
# Styling
# ---------------------------------------------------------
# Custom CSS for layout and colours
st.markdown("""
<style>
/* Styles the input panel on the left */
[data-testid="column"]:nth-child(1) {
    background-color: #e6f0ff;
    padding: 14px;
    border-radius: 12px;
    border: 1px solid #cce0ff;
}

.main { background-color: #f8f9fa; } /* Page background */
h1, h2, h3 { color: #002366; }      /* Heading colour */

/* Styles the analyse button */
.stButton>button {
    background-color: #002366 !important;
    color: white !important;
    width: 100%;
    font-weight: bold;
}

/* Summary card styling */
.blue-report {
    background-color: #e6f0ff;
    border-left: 6px solid #002366;
    padding: 12px;
    border-radius: 8px;
}

/* Keeps metric text neat */
[data-testid="stMetricValue"] {
    font-size: 1.2rem !important;
}

[data-testid="stMetricLabel"] {
    font-size: 0.75rem !important;
}

[data-testid="stMetric"] {
    padding: 0.5rem !important;
}
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------
# Load data and clustering
# ---------------------------------------------------------
DATA_FILE = "CrimeInsights_CleanData.csv"  # Cleaned dataset file

@st.cache_data  # Prevents reloading on every interaction
def load_data_and_cluster(file_path):
    df = pd.read_csv(file_path)  # Loads the CSV
    
    # Reshapes data for clustering
    cluster_df = (
        df.groupby(['Location', 'CrimeType'])['CrimeCount']
        .sum()
        .unstack(fill_value=0)
    )

    # Scales values so no area dominates
    scaler = StandardScaler()
    scaled = scaler.fit_transform(cluster_df)

    # Groups locations into 3 clusters
    kmeans = KMeans(n_clusters=3, random_state=42, n_init='auto')
    cluster_df['Cluster'] = kmeans.fit_predict(scaled)

    # Adds clusters back to main data
    df = df.merge(cluster_df[['Cluster']], on='Location', how='left')

    return df, cluster_df, scaled, kmeans 

# Loads data when the app starts
df, cluster_df, scaled_cluster_data, kmeans_model = load_data_and_cluster(DATA_FILE)

# ---------------------------------------------------------
# User controls
# ---------------------------------------------------------
# Dropdown options from the data
LOCATIONS = sorted(df['Location'].unique())
YEARS = sorted(df['Year'].unique())
CRIME_TYPES = sorted(df['CrimeType'].unique())

# Page layout
col_input, col_display = st.columns([1.1, 3.5])

# ---------------------------------------------------------
# Inputs
# ---------------------------------------------------------
with col_input:
    st.subheader("User Inputs")

    # Choose a council area
    selected_location = st.selectbox("Location:", LOCATIONS)

    # Choose year range
    selected_min_year = st.select_slider("Start Year", YEARS, value=min(YEARS))
    selected_max_year = st.select_slider("End Year", YEARS, value=max(YEARS))

    st.markdown("---")  # Divider

    # Choose category to predict
    prediction_category = st.selectbox(
        "Predict for Category:",
        ["Total (All Crimes)"] + CRIME_TYPES
    )

    # Runs the analysis
    analyse_button = st.button("Analyse Data")

# ---------------------------------------------------------
# Output
# ---------------------------------------------------------
with col_display:

    if analyse_button:  # Runs only after clicking analyse
        # Shows current filters
        st.info(f"📍 {selected_location} | 📅 {selected_min_year}–{selected_max_year} | 🔍 {prediction_category}")
        
        # Filters the dataset
        df_filtered = df[
            (df['Location'] == selected_location) &
            (df['Year'] >= selected_min_year) &
            (df['Year'] <= selected_max_year)
        ]

        if df_filtered.empty:
            st.warning("No data available for this selection.")
        else:
            # Top-level summary metrics
            m1, m2, m3 = st.columns(3)
            m1.metric("Incidents", f"{df_filtered['CrimeCount'].sum():,}")
            m2.metric("Risk", df_filtered['CrimeRisk'].iloc[0].upper())
            m3.metric("Cluster", f"{df_filtered['Cluster'].iloc[0]}")

            # Tabs for different sections
            tab1, tab2, tab3, tab4 = st.tabs([
                "📊 Visualisations",
                "📝 Summary",
                "🔮 Forecast",
                "✅ Evaluation"
            ])

            # =================================================
            # TAB 1: VISUALISATIONS
            # =================================================
            with tab1:

                # Data for charts
                trend = df_filtered.groupby('Year')['CrimeCount'].sum().reset_index()
                top5 = (
                    df_filtered.groupby('CrimeType')['CrimeCount']
                    .sum()
                    .sort_values(ascending=False)
                    .head(5)
                )
                
                # First row of charts
                col1, col2 = st.columns(2)
                
                with col1:
                    st.markdown("##### Overall Crime Trend")
                    col1a, col1b, col1c = st.columns([1, 2, 1])
                    with col1b:
                        fig1, ax1 = plt.subplots(figsize=(3, 2), dpi=80)
                        ax1.plot(trend['Year'], trend['CrimeCount'], marker='o', markersize=2, linewidth=1)
                        ax1.set_xlabel("Year", fontsize=7)
                        ax1.set_ylabel("Total Crimes", fontsize=7)
                        ax1.tick_params(labelsize=6)
                        ax1.grid(True, linestyle='--', alpha=0.4)
                        plt.tight_layout(pad=0.5)
                        st.pyplot(fig1)
                        plt.close(fig1)

                with col2:
                    st.markdown("##### Most Common Crime Types")
                    col2a, col2b, col2c = st.columns([1, 2, 1])
                    with col2b:
                        fig2, ax2 = plt.subplots(figsize=(3, 2), dpi=80)
                        ax2.bar(range(len(top5)), top5.values, width=0.6)
                        ax2.set_xticks(range(len(top5)))
                        ax2.set_xticklabels(top5.index, rotation=45, ha='right', fontsize=6)
                        ax2.set_ylabel("Crime Count", fontsize=7)
                        ax2.tick_params(labelsize=6)
                        plt.tight_layout(pad=0.5)
                        st.pyplot(fig2)
                        plt.close(fig2)

                # Second row of charts
                col3, col4 = st.columns(2)
                
                with col3:
                    st.markdown("##### Location Grouping by Crime Profile")
                    st.caption("Areas with similar crime patterns are grouped together")
                    col3a, col3b, col3c = st.columns([1, 2, 1])
                    with col3b:
                        # Reduces data for visual display
                        pca = PCA(n_components=2)
                        reduced = pca.fit_transform(scaled_cluster_data)
                        
                        # Scatter plot for clusters
                        fig3, ax3 = plt.subplots(figsize=(3, 2), dpi=80)
                        scatter = ax3.scatter(
                            reduced[:, 0],
                            reduced[:, 1],
                            c=kmeans_model.labels_,
                            s=15,
                            alpha=0.7,
                            cmap='viridis'
                        )
                        ax3.set_xlabel("Pattern Similarity 1", fontsize=6)
                        ax3.set_ylabel("Pattern Similarity 2", fontsize=6)
                        ax3.tick_params(labelsize=5)
                        cbar = plt.colorbar(scatter, ax=ax3)
                        cbar.set_label('Cluster', fontsize=6)
                        cbar.ax.tick_params(labelsize=5)
                        plt.tight_layout(pad=0.5)
                        st.pyplot(fig3)
                        plt.close(fig3)

                with col4:
                    st.markdown("##### Crime Type Proportions")
                    col4a, col4b, col4c = st.columns([1, 2, 1])
                    with col4b:
                        fig4, ax4 = plt.subplots(figsize=(3, 2), dpi=80)
                        ax4.pie(
                            top5.values,
                            labels=top5.index,
                            autopct='%1.0f%%',
                            startangle=90,
                            textprops={'fontsize': 6}
                        )
                        ax4.axis('equal')
                        plt.tight_layout(pad=0.5)
                        st.pyplot(fig4)
                        plt.close(fig4)

            # =================================================
            # TAB 2: SUMMARY
            # =================================================
            with tab2:
                # Summary card
                st.markdown(f"""
                <div class="blue-report" style="padding: 35px 20px; min-height: 150px;">
                <b style="font-size: 1.1rem;">{selected_location}</b><br>
                {df_filtered['CrimeCount'].sum():,} crimes ({selected_min_year}–{selected_max_year})<br>
                Risk: <b>{df_filtered['CrimeRisk'].iloc[0].upper()}</b> |
                Cluster: <b>{df_filtered['Cluster'].iloc[0]}</b>
                </div>
                """, unsafe_allow_html=True)

            # =================================================
            # TAB 3: FORECAST
            # =================================================
            with tab3:
                st.markdown("##### Future Crime Prediction")

                # Gets data for prediction
                df_pred = df[df['Location'] == selected_location]
                if prediction_category != "Total (All Crimes)":
                    df_pred = df_pred[df_pred['CrimeType'] == prediction_category]

                pt = df_pred.groupby('Year')['CrimeCount'].sum().reset_index()

                if len(pt) > 1:
                    # Trains the model
                    model = LinearRegression()
                    model.fit(pt[['Year']], pt['CrimeCount'])

                    # Predicts next 4 years
                    future_years = np.array([[2025], [2026], [2027], [2028]])
                    predictions = model.predict(future_years)

                    # Shows predictions
                    c1, c2, c3, c4 = st.columns(4)
                    c1.metric("2025", f"{int(predictions[0]):,}")
                    c2.metric("2026", f"{int(predictions[1]):,}")
                    c3.metric("2027", f"{int(predictions[2]):,}")
                    c4.metric("2028", f"{int(predictions[3]):,}")

                    # Forecast chart
                    col_left, col_center, col_right = st.columns([1, 2, 1])
                    with col_center:
                        fig, ax = plt.subplots(figsize=(5, 3), dpi=80)
                        ax.plot(pt['Year'], pt['CrimeCount'], marker='o', label="Historical")
                        ax.plot(
                            [pt['Year'].iloc[-1], 2025, 2026, 2027, 2028],
                            [pt['CrimeCount'].iloc[-1], *predictions],
                            '--o',
                            label="Forecast"
                        )
                        ax.legend(fontsize=7)
                        ax.grid(True, linestyle='--', alpha=0.4)
                        ax.set_xlabel("Year", fontsize=8)
                        ax.set_ylabel("Crime Count", fontsize=8)
                        plt.tight_layout(pad=0.5)
                        st.pyplot(fig)
                        plt.close(fig)
                else:
                    st.warning("Not enough data to generate a forecast.")

            # =================================================
            # TAB 4: EVALUATION
            # =================================================
            with tab4:
                st.markdown("##### Model Evaluation")

                # Calculates total crime per area
                risk_totals = (
                    df.groupby('Location')['CrimeCount']
                    .sum()
                    .reset_index()
                )

                # Splits areas into risk levels
                risk_totals['PredictedRisk'] = pd.qcut(
                    risk_totals['CrimeCount'],
                    3,
                    labels=['Low', 'Medium', 'High']
                )

                eval_df = df.merge(
                    risk_totals[['Location', 'PredictedRisk']],
                    on='Location',
                    how='left'
                )

                # Confusion matrix
                cm = confusion_matrix(
                    eval_df['CrimeRisk'],
                    eval_df['PredictedRisk'],
                    labels=['Low', 'Medium', 'High']
                )

                # Displays evaluation chart
                fig, ax = plt.subplots(figsize=(4.5, 4), dpi=80)
                disp = ConfusionMatrixDisplay(
                    confusion_matrix=cm,
                    display_labels=['Low', 'Medium', 'High']
                )
                disp.plot(ax=ax, cmap='Blues')
                ax.set_xlabel('Predicted', fontsize=8)
                ax.set_ylabel('Actual', fontsize=8)
                ax.set_title('Risk Classification', fontsize=9)
                plt.tight_layout(pad=0.5)

                col1, col2, col3 = st.columns([1, 1.5, 1])
                with col2:
                    st.pyplot(fig)
                plt.close(fig)

    else:
        # Message shown when the app first loads
        st.info("Select options and click 'Analyse Data' to view results.")
