import streamlit as st
import pandas as pd
import plotly.express as px
from statsmodels.tsa.arima.model import ARIMA
from prophet import Prophet
import toml
import shutil


st.set_page_config(page_title="COVID Dashboard", layout="wide")

# Sélecteur de thème
theme_choice = st.sidebar.selectbox(
    "Choisissez un thème :",
    ["Sombre", "Clair", "Contraste"]
)

# Mapping fichier → choix
theme_files = {
    "Sombre": ".streamlit/dark.toml",
    "Clair": ".streamlit/light.toml",
    "Contraste": ".streamlit/contrast.toml"
}

# Copier le thème choisi dans config.toml
shutil.copy(theme_files[theme_choice], ".streamlit/config.toml")

st.success(f"Thème appliqué : {theme_choice}. Rechargez la page pour voir le changement.")




# -----------------------------
# Chargement + nettoyage
# -----------------------------
@st.cache_data
def load_data():
    df = pd.read_csv("data.csv")
    df = df.dropna(subset=["dateRep", "cases", "deaths", "countriesAndTerritories"])
    df["dateRep"] = pd.to_datetime(df["dateRep"], dayfirst=True, errors="coerce")
    df = df.dropna(subset=["dateRep"])

    # Empêcher les valeurs négatives
    df["cases"] = df["cases"].clip(lower=0)
    df["deaths"] = df["deaths"].clip(lower=0)
    return df

df = load_data()

st.title("📊 Tableau de bord COVID-19")
st.markdown("Analyse interactive des cas, décès, tendances et prévisions par pays.")

# -----------------------------
# Sidebar : pays + horizon de prévision
# -----------------------------
pays = st.sidebar.selectbox("🌍 Choisissez un pays :", df["countriesAndTerritories"].unique())
horizon = st.sidebar.slider("Horizon de prévision (jours)", 7, 60, 14)

data_pays = df[df["countriesAndTerritories"] == pays].sort_values("dateRep").copy()
data_pays["cases_MA7"] = data_pays["cases"].rolling(7).mean()
data_pays["deaths_MA7"] = data_pays["deaths"].rolling(7).mean()

# -----------------------------
# Graphique cas
# -----------------------------
st.subheader(f"📈 Cas en {pays}")
fig_cases = px.line(
    data_pays,
    x="dateRep",
    y=["cases", "cases_MA7"],
    labels={"value": "Cas", "dateRep": "Date"},
    title=f"Cas quotidiens et moyenne mobile (7 jours) - {pays}"
)
st.plotly_chart(fig_cases, use_container_width=True)

# -----------------------------
# Graphique décès
# -----------------------------
st.subheader(f"⚰️ Décès en {pays}")
fig_deaths = px.line(
    data_pays,
    x="dateRep",
    y=["deaths", "deaths_MA7"],
    labels={"value": "Décès", "dateRep": "Date"},
    title=f"Décès quotidiens et moyenne mobile (7 jours) - {pays}"
)
st.plotly_chart(fig_deaths, use_container_width=True)

# -----------------------------
# Comparaison entre pays
# -----------------------------
st.subheader("📊 Comparaison entre pays")
pays_compare = st.multiselect(
    "Sélectionnez plusieurs pays :",
    df["countriesAndTerritories"].unique(),
    default=[pays]
)
df_compare = df[df["countriesAndTerritories"].isin(pays_compare)].sort_values("dateRep")
fig_compare = px.line(
    df_compare,
    x="dateRep",
    y="cases",
    color="countriesAndTerritories",
    title="Comparaison des cas quotidiens entre pays"
)
st.plotly_chart(fig_compare, use_container_width=True)

# -----------------------------
# Carte interactive
# -----------------------------
st.subheader("🗺️ Carte des cas (dernier jour disponible)")
df_last = df.sort_values("dateRep").groupby("countriesAndTerritories").tail(1)
df_last["cases"] = df_last["cases"].fillna(0)

fig_map = px.choropleth(
    df_last,
    locations="countryterritoryCode",   # ISO-3
    color="cases",
    hover_name="countriesAndTerritories",
    color_continuous_scale="Reds",
    title="Cas COVID en Europe (dernier jour)",
    projection="natural earth",
    locationmode="ISO-3"
)

# 🔥 Zoom sur l'Europe
fig_map.update_geos(
    lataxis_range=[34, 72],   # latitude approx Europe
    lonaxis_range=[-25, 45],  # longitude approx Europe
    showcountries=True,
    showcoastlines=True,
    showland=True,
    landcolor="lightgray"
)

st.plotly_chart(fig_map, use_container_width=True)


# -----------------------------
# Prévisions ARIMA (rapide)
# -----------------------------
st.subheader("🔮 Prévisions ARIMA (cas)")
try:
    series = data_pays.set_index("dateRep")["cases"].asfreq("D").fillna(0)
    model = ARIMA(series, order=(2, 1, 2))
    model_fit = model.fit()
    forecast = model_fit.forecast(steps=horizon)
    df_forecast_arima = forecast.reset_index()
    df_forecast_arima.columns = ["dateRep", "forecast"]

    fig_arima = px.line(df_forecast_arima, x="dateRep", y="forecast", title=f"Prévision ARIMA sur {horizon} jours - {pays}")
    st.plotly_chart(fig_arima, use_container_width=True)
except Exception as e:
    st.info(f"ARIMA non disponible pour {pays} : {e}")

# -----------------------------
# Prévisions Prophet (plus riche)
# -----------------------------
st.subheader("🔮 Prévisions Prophet (cas)")
try:
    df_prophet = data_pays[["dateRep", "cases"]].rename(columns={"dateRep": "ds", "cases": "y"})
    m = Prophet(daily_seasonality=True)
    m.fit(df_prophet)
    future = m.make_future_dataframe(periods=horizon)
    forecast_p = m.predict(future)
    fig_prophet = px.line(
        forecast_p,
        x="ds",
        y="yhat",
        title=f"Prévision Prophet sur {horizon} jours - {pays}"
    )
    st.plotly_chart(fig_prophet, use_container_width=True)
except Exception as e:
    st.info(f"Prophet non disponible pour {pays} : {e}")

# -----------------------------
# Tableau filtrable
# -----------------------------
st.subheader("📋 Données brutes pour le pays sélectionné")
st.dataframe(data_pays)

# Dictionnaire lat/lon pour les pays européens
coords = {
    "Austria": (47.5162, 14.5501),
    "Belgium": (50.5039, 4.4699),
    "Bulgaria": (42.7339, 25.4858),
    "Croatia": (45.1000, 15.2000),
    "Cyprus": (35.1264, 33.4299),
    "Czechia": (49.8175, 15.4730),
    "Denmark": (56.2639, 9.5018),
    "Estonia": (58.5953, 25.0136),
    "Finland": (61.9241, 25.7482),
    "France": (46.2276, 2.2137),
    "Germany": (51.1657, 10.4515),
    "Greece": (39.0742, 21.8243),
    "Hungary": (47.1625, 19.5033),
    "Iceland": (64.9631, -19.0208),
    "Ireland": (53.1424, -7.6921),
    "Italy": (41.8719, 12.5674),
    "Latvia": (56.8796, 24.6032),
    "Lithuania": (55.1694, 23.8813),
    "Luxembourg": (49.8153, 6.1296),
    "Malta": (35.9375, 14.3754),
    "Netherlands": (52.1326, 5.2913),
    "Norway": (60.4720, 8.4689),
    "Poland": (51.9194, 19.1451),
    "Portugal": (39.3999, -8.2245),
    "Romania": (45.9432, 24.9668),
    "Slovakia": (48.6690, 19.6990),
    "Slovenia": (46.1512, 14.9955),
    "Spain": (40.4637, -3.7492),
    "Sweden": (60.1282, 18.6435),
    "United_Kingdom": (55.3781, -3.4360),
}

df_last["lat"] = df_last["countriesAndTerritories"].map(lambda x: coords.get(x, (0, 0))[0])
df_last["lon"] = df_last["countriesAndTerritories"].map(lambda x: coords.get(x, (0, 0))[1])

import folium
from streamlit_folium import st_folium

st.subheader("🗺️ Carte interactive Folium (Europe)")

# Carte centrée sur l'Europe
m = folium.Map(location=[54, 15], zoom_start=4, tiles="OpenStreetMap")

# Ajouter les marqueurs
for _, row in df_last.iterrows():
    folium.CircleMarker(
        location=[row["lat"], row["lon"]],
        radius=6,
        popup=f"{row['countriesAndTerritories']}<br>Cas : {row['cases']}",
        color="red",
        fill=True,
        fill_opacity=0.7
    ).add_to(m)

# Affichage dans Streamlit
st_folium(m, width=900, height=600)


df_europe = df[df["continentExp"] == "Europe"].copy()
df_europe["dateRep"] = pd.to_datetime(df_europe["dateRep"], dayfirst=True)
df_europe["cases"] = df_europe["cases"].clip(lower=0)
df_europe["deaths"] = df_europe["deaths"].clip(lower=0)

import plotly.express as px
import streamlit as st

st.subheader("🎞️ Animation synchronisée : Cas vs Décès en Europe")

# Animation des cas
fig_cases = px.choropleth(
    df_europe,
    locations="countryterritoryCode",
    color="cases",
    hover_name="countriesAndTerritories",
    animation_frame=df_europe["dateRep"].dt.strftime("%Y-%m-%d"),
    color_continuous_scale="Reds",
    range_color=[0, df_europe["cases"].max()],
    title="Cas COVID en Europe",
    locationmode="ISO-3",
    projection="natural earth"
)

# Animation des décès
fig_deaths = px.choropleth(
    df_europe,
    locations="countryterritoryCode",
    color="deaths",
    hover_name="countriesAndTerritories",
    animation_frame=df_europe["dateRep"].dt.strftime("%Y-%m-%d"),
    color_continuous_scale="Blues",
    range_color=[0, df_europe["deaths"].max()],
    title="Décès COVID en Europe",
    locationmode="ISO-3",
    projection="natural earth"
)

# Zoom Europe
for fig in [fig_cases, fig_deaths]:
    fig.update_geos(
        lataxis_range=[34, 72],
        lonaxis_range=[-25, 45],
        showcountries=True,
        showcoastlines=True
    )

col1, col2 = st.columns(2)

with col1:
    st.plotly_chart(fig_cases, use_container_width=True)

with col2:
    st.plotly_chart(fig_deaths, use_container_width=True)
