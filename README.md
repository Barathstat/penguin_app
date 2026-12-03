# 🐧 Palmer Penguins Classification & Exploration App

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://penguinapp-gewrpbwmx6h4rvogkzstcu.streamlit.app/)
[![Python](https://img.shields.io/badge/Python-3.11%2B-blue?logo=python)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

An interactive machine learning and data exploration application built with **Streamlit**, **scikit-learn**, and **matplotlib** to analyze morphological measurements of Palmer Archipelago penguins.

---

### 🔗 Live Deployment
Try the application live: [Palmer Penguins App on Streamlit Cloud](https://penguinapp-gewrpbwmx6h4rvogkzstcu.streamlit.app/)




# 🐧 Palmer's Penguins Explorer

An interactive Streamlit app for exploring the Palmer Archipelago penguin
dataset — filter it, visualize it, inspect correlations, and train a quick
model to predict a penguin's species.

## Features

- **Sidebar filters** — species, island, and sex, plus axis and color pickers.
- **📈 Visualize** — interactive Altair scatterplot with tooltips.
- **🗃️ Data** — filtered table with one-click CSV download.
- **📊 Summary** — metric tiles, species counts, and numeric summaries.
- **🔍 Correlations** — correlation heatmap and an optional seaborn pairplot.
- **🤖 Predict species** — a Random Forest classifier with slider inputs and
  prediction probabilities.

## Run locally

```bash
pip install -r requirements.txt
streamlit run App.py
```

The app opens at http://localhost:8501. Use the bundled `penguins.csv` or
upload your own CSV with the same columns:

```
species, island, bill_length_mm, bill_depth_mm,
flipper_length_mm, body_mass_g, sex, year
```

## Deploy to Streamlit Community Cloud

1. Push this folder to a public GitHub repository.
2. Go to https://share.streamlit.io and sign in with GitHub.
3. Create a new app pointing at your repo, branch, and `App.py`.
4. Streamlit installs `requirements.txt` automatically and deploys the app.

> Dependency versions are pinned in `requirements.txt` so the deployed app
> matches what runs locally.

## Data

`penguins.csv` is the Palmer Penguins dataset (Horst, Hill & Gorman, 2020),
a modern alternative to the Iris dataset.
