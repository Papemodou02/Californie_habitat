# streamlit_app_optimized.py
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import joblib
import os
import traceback

# -------------------------
# Page config & CSS simple
# -------------------------
st.set_page_config(page_title="California Housing - Optimized", page_icon="🏡", layout="wide")
st.markdown("""
<style>
[data-testid="stSidebar"] {background-color: #0f1720;}
.header {font-size:28px; font-weight:800; color:#00d5c0; margin-bottom:6px;}
.card {background: rgba(255,255,255,0.03); padding:12px; border-radius:8px;}
</style>
""", unsafe_allow_html=True)

st.markdown("<div class='header'>🏡 California Housing — Dashboard & Predict (Optimized)</div>", unsafe_allow_html=True)
st.write("Chargement optimisé du modèle — si MemoryError survient, options de secours proposées en bas.")

# -------------------------
# Paths (ajuste si besoin)
# -------------------------
MODEL_JOBLIB = "best_model.joblib"
SCALER_JOBLIB = "scaler.joblib"
# Fallbacks (si tu as des versions plus petites)
SMALL_MODEL_JOBLIB = "small_model.joblib"
SMALL_SCALER_JOBLIB = "small_scaler.joblib"
DATA_CSV = "housing.csv"

# -------------------------
# Load dataset (for visuals / defaults)
# -------------------------
@st.cache_data(ttl=600)
def load_df(path=DATA_CSV):
    return pd.read_csv(path)

try:
    df = load_df()
except Exception as e:
    st.error(f"Erreur en chargeant {DATA_CSV}: {e}")
    st.stop()

# -------------------------
# UTIL: charger modèle + scaler de façon sécurisée
# -------------------------
@st.cache_resource(ttl=3600)
def load_artifacts(model_path=MODEL_JOBLIB, scaler_path=SCALER_JOBLIB):
    """Charge model + scaler via joblib. Essaie pickle fallback si joblib absent.
       Lève MemoryError si echec d'allocation."""
    # choix de fichier
    if os.path.exists(model_path) and os.path.exists(scaler_path):
        try:
            model = joblib.load(model_path)
            scaler = joblib.load(scaler_path)
            return model, scaler, model_path
        except MemoryError:
            raise
        except Exception as e:
            # tentative fallback vers pickle si jamais
            try:
                import pickle
                with open(model_path.replace(".joblib", ".pkl"), "rb") as f:
                    model = pickle.load(f)
                with open(scaler_path.replace(".joblib", ".pkl"), "rb") as f:
                    scaler = pickle.load(f)
                return model, scaler, model_path
            except Exception:
                raise RuntimeError(f"Impossible de charger {model_path} ({e})")
    else:
        raise FileNotFoundError(f"Model/scaler non trouvés: {model_path}, {scaler_path}")

# Charge modèle (gestion d'erreurs mémoire)
model = None
scaler = None
model_file_used = None
try:
    model, scaler, model_file_used = load_artifacts()
except MemoryError:
    st.error("MemoryError lors du chargement du modèle principal. Tentative de charger un modèle plus petit si disponible.")
    if os.path.exists(SMALL_MODEL_JOBLIB) and os.path.exists(SMALL_SCALER_JOBLIB):
        try:
            model = joblib.load(SMALL_MODEL_JOBLIB)
            scaler = joblib.load(SMALL_SCALER_JOBLIB)
            model_file_used = SMALL_MODEL_JOBLIB
            st.warning(f"Modèle plus petit chargé : {SMALL_MODEL_JOBLIB}")
        except Exception as e:
            st.error("Échec du chargement du modèle de secours. Voir trace ci-dessous.")
            st.text(traceback.format_exc())
            st.stop()
    else:
        st.error("Aucun modèle de secours trouvé. Re-entraine un modèle plus léger (ex: n_estimators=100, max_depth=20) et sauvegarde-le sous small_model.joblib.")
        st.stop()
except Exception as e:
    st.error(f"Erreur au chargement du modèle : {e}")
    st.text(traceback.format_exc())
    st.stop()

# Info about model
st.write(f"✅ Modèle chargé depuis : **{os.path.basename(model_file_used)}**")
try:
    n_in = scaler.n_features_in_
    st.info(f"🔢 Le scaler attend {n_in} features en entrée.")
except Exception:
    pass

# -------------------------
# Sidebar navigation
# -------------------------
page = st.sidebar.radio("Navigation", ["Dashboard", "Prediction", "Batch Predict (CSV)"])

# -------------------------
# Helper: create user input dataframe aligned with training features
# -------------------------
def build_user_df(user_dict, df_reference):
    """Construire un DataFrame d'une ligne aligné sur df_reference dummy columns."""
    user = pd.DataFrame([user_dict])
    # One-hot encode ocean_proximity as in training via get_dummies
    user = pd.get_dummies(user, columns=[col for col in user.columns if user[col].dtype == object], drop_first=False)
    # reference dummies from training (df_reference might be raw)
    train_dummies = pd.get_dummies(df_reference, columns=["ocean_proximity"], drop_first=False)
    train_features = train_dummies.drop(columns=["median_house_value"]).columns
    # add missing cols
    for c in train_features:
        if c not in user.columns:
            user[c] = 0
    # keep only train order
    user = user[train_features]
    return user

# -------------------------
# PAGE: Dashboard
# -------------------------
if page == "Dashboard":
    st.header("📊 Vue d'ensemble")
    st.subheader("Aperçu du dataset")
    st.dataframe(df.head())

    st.subheader("Statistiques descriptives")
    st.write(df.describe())

    st.subheader("Matrice de corrélation")
    corr = df.corr(numeric_only=True)
    fig_corr = px.imshow(corr, text_auto=False, title="Corrélation (numériques)")
    st.plotly_chart(fig_corr, use_container_width=True)

    st.subheader("Carte — prix et densité")
    fig_map = px.scatter_mapbox(df, lat="latitude", lon="longitude",
                                color="median_house_value", size="population",
                                hover_data=["median_income","housing_median_age"],
                                mapbox_style="open-street-map", zoom=5, height=600)
    st.plotly_chart(fig_map, use_container_width=True)

    st.subheader("Feature importances (modèle chargé)")
    try:
        feat_names = pd.get_dummies(df, columns=["ocean_proximity"], drop_first=False).drop(columns=["median_house_value"]).columns
        fi = model.feature_importances_
        fi_df = pd.DataFrame({"feature": feat_names, "importance": fi}).sort_values("importance", ascending=False)
        st.bar_chart(fi_df.set_index("feature"))
        st.write(fi_df.head(10))
    except Exception as e:
        st.warning("Impossible d'afficher feature_importances_: " + str(e))

# -------------------------
# PAGE: Prediction individuelle
# -------------------------
elif page == "Prediction":
    st.header("🔮 Prédiction individuelle")
    st.info("Remplis les champs puis clique sur 'Prédire'.")

    # default values from data
    col1, col2, col3 = st.columns(3)
    with col1:
        longitude = st.number_input("Longitude", float(df.longitude.min()), float(df.longitude.max()), float(df.longitude.mean()))
        latitude = st.number_input("Latitude", float(df.latitude.min()), float(df.latitude.max()), float(df.latitude.mean()))
        housing_median_age = st.slider("Housing median age", int(df.housing_median_age.min()), int(df.housing_median_age.max()), int(df.housing_median_age.median()))
    with col2:
        total_rooms = st.number_input("Total rooms", int(df.total_rooms.min()), int(df.total_rooms.max()), int(df.total_rooms.median()))
        total_bedrooms = st.number_input("Total bedrooms", int(df.total_bedrooms.min()), int(df.total_bedrooms.max()), int(df.total_bedrooms.median()))
        population = st.number_input("Population", int(df.population.min()), int(df.population.max()), int(df.population.median()))
    with col3:
        households = st.number_input("Households", int(df.households.min()), int(df.households.max()), int(df.households.median()))
        median_income = st.number_input("Median income", float(df.median_income.min()), float(df.median_income.max()), float(df.median_income.median()))
        ocean = st.selectbox("Ocean proximity", df.ocean_proximity.unique())

    # prepare input dict
    user_dict = {
        "longitude": longitude, "latitude": latitude, "housing_median_age": housing_median_age,
        "total_rooms": total_rooms, "total_bedrooms": total_bedrooms, "population": population,
        "households": households, "median_income": median_income, "ocean_proximity": ocean
    }

    # Build aligned user dataframe
    try:
        user_df = build_user_df(user_dict, df)
    except Exception as e:
        st.error(f"Erreur en préparant l'entrée utilisateur: {e}")
        st.stop()

    # check dims vs scaler
    try:
        if hasattr(scaler, "n_features_in_") and scaler.n_features_in_ != user_df.shape[1]:
            st.warning(f"Le scaler attend {scaler.n_features_in_} features mais l'entrée a {user_df.shape[1]}.")
            st.info("Si les nombres diffèrent, réentraîne le modèle avec la même préparation (OneHot pour ocean_proximity).")
        input_scaled = scaler.transform(user_df)
    except Exception as e:
        st.error(f"Erreur lors de la transformation (scaler.transform): {e}")
        st.text(traceback.format_exc())
        st.stop()

    if st.button("Prédire"):
        try:
            pred = model.predict(input_scaled)[0]
            st.success(f"🏠 Prix estimé : **{pred:,.2f} $**")
        except Exception as e:
            st.error(f"Erreur lors de la prédiction: {e}")
            st.text(traceback.format_exc())

# -------------------------
# PAGE: Batch predict via CSV
# -------------------------
elif page == "Batch Predict (CSV)":
    st.header("📁 Prédiction sur fichier CSV (même colonnes que training)")

    uploaded = st.file_uploader("Uploader un CSV", type=["csv"])
    if uploaded is not None:
        try:
            data = pd.read_csv(uploaded)
            st.write("Aperçu du fichier uploadé")
            st.dataframe(data.head())

            # Build dummies and align
            data_dummies = pd.get_dummies(data, columns=["ocean_proximity"], drop_first=False)
            train_dummies = pd.get_dummies(df, columns=["ocean_proximity"], drop_first=False)
            train_features = train_dummies.drop(columns=["median_house_value"]).columns

            # ensure all columns exist
            for c in train_features:
                if c not in data_dummies.columns:
                    data_dummies[c] = 0
            data_dummies = data_dummies[train_features]

            # scale and predict
            data_scaled = scaler.transform(data_dummies)
            preds = model.predict(data_scaled)
            data["prediction_price"] = preds

            st.write(data.head())
            csv = data.to_csv(index=False)
            st.download_button("Télécharger résultats", csv, "predictions.csv")
        except Exception as e:
            st.error("Erreur lors du traitement du fichier : " + str(e))
            st.text(traceback.format_exc())

# -------------------------
# Footer: conseils si MemoryError persiste
# -------------------------
st.write("---")
st.write("Conseils si tu as encore MemoryError :")
st.write("- Réentraîner un modèle plus léger : `n_estimators=100, max_depth=20, min_samples_leaf=2`")
st.write("- Utiliser `joblib.dump(model, 'small_model.joblib')` et `joblib.dump(scaler,'small_scaler.joblib')` puis placer ces fichiers à la racine")
st.write("- Si machine limitée : exécuter le training sur une machine cloud (Colab / Kaggle) et récupérer les artefacts")

