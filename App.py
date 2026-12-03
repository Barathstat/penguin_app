import streamlit as st
import pandas as pd
import altair as alt

# --------------------------------------------------------------------------- #
# Page setup
# --------------------------------------------------------------------------- #
st.set_page_config(
    page_title="Palmer's Penguins Explorer",
    page_icon="🐧",
    layout="wide",
)

st.title("🐧 Palmer's Penguins Explorer")
st.markdown(
    "Explore the Palmer Archipelago penguin data: filter it, visualize it, "
    "and even train a quick model to predict a penguin's species."
)

NUMERIC_COLS = ["bill_length_mm", "bill_depth_mm", "flipper_length_mm", "body_mass_g"]
REQUIRED_COLS = NUMERIC_COLS + ["species", "island", "sex"]


# --------------------------------------------------------------------------- #
# Data loading
# --------------------------------------------------------------------------- #
@st.cache_data
def load_file(penguin_file):
    """Load either an uploaded CSV or the bundled default, then clean it."""
    if penguin_file is not None:
        df = pd.read_csv(penguin_file)
    else:
        df = pd.read_csv("penguins.csv")

    missing = [c for c in REQUIRED_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"CSV is missing required columns: {', '.join(missing)}")

    # Drop rows with missing values in the columns we rely on.
    df = df.dropna(subset=REQUIRED_COLS).reset_index(drop=True)
    return df


# --------------------------------------------------------------------------- #
# Sidebar — data source + filters
# --------------------------------------------------------------------------- #
with st.sidebar:
    st.header("⚙️ Controls")

    penguin_file = st.file_uploader(
        "Upload your own penguins CSV", type="csv",
        help="Leave empty to use the bundled dataset.",
    )

    try:
        penguins_df = load_file(penguin_file)
    except ValueError as err:
        st.error(str(err))
        st.stop()

    st.subheader("Filters")
    species_opts = sorted(penguins_df["species"].unique())
    island_opts = sorted(penguins_df["island"].unique())
    sex_opts = sorted(penguins_df["sex"].unique())

    sel_species = st.multiselect("Species", species_opts, default=species_opts)
    sel_islands = st.multiselect("Island", island_opts, default=island_opts)
    sel_sex = st.multiselect("Sex", sex_opts, default=sex_opts)

    st.subheader("Chart axes")
    selected_x_var = st.selectbox("X variable", NUMERIC_COLS, index=0)
    selected_y_var = st.selectbox("Y variable", NUMERIC_COLS, index=1)
    color_by = st.selectbox("Color by", ["species", "island", "sex"], index=0)

# Apply filters.
filtered_df = penguins_df[
    penguins_df["species"].isin(sel_species)
    & penguins_df["island"].isin(sel_islands)
    & penguins_df["sex"].isin(sel_sex)
]

if selected_x_var == selected_y_var:
    st.warning("Pick two different variables for the X and Y axes to see a scatterplot.")

# --------------------------------------------------------------------------- #
# Tabs
# --------------------------------------------------------------------------- #
tab_viz, tab_data, tab_summary, tab_corr, tab_predict = st.tabs(
    ["📈 Visualize", "🗃️ Data", "📊 Summary", "🔍 Correlations", "🤖 Predict species"]
)

# ---- Visualize ------------------------------------------------------------ #
with tab_viz:
    if filtered_df.empty:
        st.info("No penguins match the current filters. Loosen them in the sidebar.")
    elif selected_x_var != selected_y_var:
        alt_chart = (
            alt.Chart(filtered_df, title="Scatterplot of Palmer's Penguins")
            .mark_circle(size=70, opacity=0.7)
            .encode(
                x=alt.X(selected_x_var, scale=alt.Scale(zero=False)),
                y=alt.Y(selected_y_var, scale=alt.Scale(zero=False)),
                color=color_by,
                tooltip=REQUIRED_COLS,
            )
            .interactive()
        )
        st.altair_chart(alt_chart, use_container_width=True)

# ---- Data ----------------------------------------------------------------- #
with tab_data:
    st.write(f"Showing **{len(filtered_df)}** of {len(penguins_df)} penguins.")
    st.dataframe(filtered_df, use_container_width=True)
    st.download_button(
        "⬇️ Download filtered data (CSV)",
        data=filtered_df.to_csv(index=False).encode("utf-8"),
        file_name="penguins_filtered.csv",
        mime="text/csv",
    )

# ---- Summary -------------------------------------------------------------- #
with tab_summary:
    if filtered_df.empty:
        st.info("No data to summarize for the current filters.")
    else:
        c1, c2, c3 = st.columns(3)
        c1.metric("Penguins", len(filtered_df))
        c2.metric("Species", filtered_df["species"].nunique())
        c3.metric("Avg body mass (g)", f"{filtered_df['body_mass_g'].mean():,.0f}")

        st.subheader("Counts by species")
        st.bar_chart(filtered_df["species"].value_counts())

        st.subheader("Numeric summary")
        st.dataframe(filtered_df[NUMERIC_COLS].describe(), use_container_width=True)

# ---- Correlations --------------------------------------------------------- #
with tab_corr:
    if filtered_df.empty or len(filtered_df) < 2:
        st.info("Not enough data for the current filters to compute correlations.")
    else:
        import matplotlib.pyplot as plt
        import seaborn as sns

        st.subheader("Correlation heatmap")
        corr = filtered_df[NUMERIC_COLS].corr()
        fig, ax = plt.subplots(figsize=(6, 4))
        sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", vmin=-1, vmax=1, ax=ax)
        st.pyplot(fig)
        plt.close(fig)

        st.subheader("Pairplot")
        st.caption("Pairwise scatterplots of all measurements, colored by species.")
        if st.checkbox("Generate pairplot (can be slow)", value=False):
            with st.spinner("Building pairplot…"):
                pair = sns.pairplot(
                    filtered_df[NUMERIC_COLS + ["species"]],
                    hue="species", corner=True,
                )
            st.pyplot(pair.figure)
            plt.close(pair.figure)

# ---- Predict -------------------------------------------------------------- #
with tab_predict:
    st.markdown(
        "Train a simple **Random Forest** classifier on the measurements above "
        "and predict a penguin's species."
    )
    try:
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.model_selection import train_test_split
        from sklearn.metrics import accuracy_score

        @st.cache_resource
        def train_model(df):
            X = df[NUMERIC_COLS]
            y = df["species"]
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=0.25, random_state=42, stratify=y
            )
            model = RandomForestClassifier(n_estimators=200, random_state=42)
            model.fit(X_train, y_train)
            acc = accuracy_score(y_test, model.predict(X_test))
            return model, acc

        model, acc = train_model(penguins_df)
        st.success(f"Model trained — test accuracy: **{acc:.1%}**")

        st.subheader("Enter measurements")
        inputs = {}
        cols = st.columns(2)
        for i, col in enumerate(NUMERIC_COLS):
            lo, hi = float(penguins_df[col].min()), float(penguins_df[col].max())
            inputs[col] = cols[i % 2].slider(
                col, lo, hi, float(penguins_df[col].mean())
            )

        if st.button("Predict species"):
            X_new = pd.DataFrame([inputs])[NUMERIC_COLS]
            pred = model.predict(X_new)[0]
            proba = model.predict_proba(X_new)[0]
            st.markdown(f"### Predicted species: **{pred}** 🐧")
            st.bar_chart(pd.Series(proba, index=model.classes_, name="probability"))
    except ModuleNotFoundError:
        st.warning(
            "scikit-learn is not installed. Run `pip install scikit-learn` "
            "(it's in requirements.txt) to enable predictions."
        )
