import streamlit as st
import pandas as pd
import pickle

# =========================
# PAGE CONFIG
# =========================

st.set_page_config(
    page_title="Spotify Hit Song Predictor",
    page_icon="🎵",
    layout="wide"
)

# =========================
# LOAD MODEL
# =========================

with open("spotify_hit_model.pkl", "rb") as file:
    model = pickle.load(file)

# =========================
# CUSTOM CSS
# =========================

st.markdown("""
<style>

[data-testid="stSidebar"] {
    background-color: #121212;
}

.main {
    background-color: #0E1117;
}

.result-card {
    padding: 25px;
    border-radius: 15px;
    text-align: center;
    margin-top: 15px;
}

.metric-container {
    padding: 10px;
    border-radius: 10px;
}

</style>
""", unsafe_allow_html=True)

# =========================
# HEADER
# =========================

st.title("🎵 Spotify Hit Song Predictor")

st.markdown("""
Predict whether a song is likely to become a **Spotify Hit Song**
using audio features and a Machine Learning model.
""")

st.markdown("---")

# =========================
# TOP METRICS
# =========================

m1, m2, m3 = st.columns(3)

m1.metric(
    "Model",
    "Random Forest"
)

m2.metric(
    "Accuracy",
    "98%"
)

m3.metric(
    "Dataset Size",
    "113K Songs"
)

st.markdown("---")

# =========================
# SIDEBAR INPUTS
# =========================

st.sidebar.header("🎚 Song Features")

duration_ms = st.sidebar.number_input(
    "Duration (ms)",
    min_value=10000,
    max_value=1000000,
    value=200000
)

explicit = st.sidebar.selectbox(
    "Explicit Lyrics",
    [False, True]
)

danceability = st.sidebar.slider(
    "Danceability",
    0.0,
    1.0,
    0.5
)

energy = st.sidebar.slider(
    "Energy",
    0.0,
    1.0,
    0.5
)

key = st.sidebar.number_input(
    "Key",
    min_value=-1,
    max_value=11,
    value=5
)

loudness = st.sidebar.number_input(
    "Loudness",
    value=-5.0
)

mode = st.sidebar.selectbox(
    "Mode",
    [0, 1]
)

speechiness = st.sidebar.slider(
    "Speechiness",
    0.0,
    1.0,
    0.1
)

acousticness = st.sidebar.slider(
    "Acousticness",
    0.0,
    1.0,
    0.3
)

instrumentalness = st.sidebar.slider(
    "Instrumentalness",
    0.0,
    1.0,
    0.0
)

liveness = st.sidebar.slider(
    "Liveness",
    0.0,
    1.0,
    0.2
)

valence = st.sidebar.slider(
    "Valence",
    0.0,
    1.0,
    0.5
)

tempo = st.sidebar.number_input(
    "Tempo",
    value=120.0
)

time_signature = st.sidebar.number_input(
    "Time Signature",
    min_value=1,
    max_value=7,
    value=4
)

predict_btn = st.sidebar.button(
    "🚀 Predict Song",
    use_container_width=True
)

# =========================
# MAIN DASHBOARD
# =========================

left, right = st.columns([2, 1])

with left:

    st.subheader("🎧 Audio Feature Overview")

    st.write("Danceability")
    st.progress(danceability)

    st.write("Energy")
    st.progress(energy)

    st.write("Valence")
    st.progress(valence)

    st.write("Acousticness")
    st.progress(acousticness)

    st.write("Speechiness")
    st.progress(speechiness)

with right:

    st.subheader("📋 Song Summary")

    st.write(f"**Duration:** {duration_ms:,} ms")
    st.write(f"**Tempo:** {tempo}")
    st.write(f"**Loudness:** {loudness}")
    st.write(f"**Key:** {key}")
    st.write(f"**Explicit:** {explicit}")

# =========================
# PREDICTION
# =========================

if predict_btn:

    input_data = pd.DataFrame([[
        duration_ms,
        explicit,
        danceability,
        energy,
        key,
        loudness,
        mode,
        speechiness,
        acousticness,
        instrumentalness,
        liveness,
        valence,
        tempo,
        time_signature
    ]], columns=[
        'duration_ms',
        'explicit',
        'danceability',
        'energy',
        'key',
        'loudness',
        'mode',
        'speechiness',
        'acousticness',
        'instrumentalness',
        'liveness',
        'valence',
        'tempo',
        'time_signature'
    ])

    prediction = model.predict(input_data)[0]
    probability = model.predict_proba(input_data)[0]

    st.markdown("---")
    st.subheader("🎯 Prediction Result")

    if prediction == 1:

        confidence = probability[1] * 100

        st.markdown(
            f"""
            <div class="result-card"
            style="background-color:#1DB954;color:white;">
                <h1>🔥 HIT SONG</h1>
                <h2>{confidence:.2f}% Confidence</h2>
            </div>
            """,
            unsafe_allow_html=True
        )

        st.progress(float(confidence) / 100)

    else:

        confidence = probability[0] * 100

        st.markdown(
            f"""
            <div class="result-card"
            style="background-color:#E53935;color:white;">
                <h1>🎵 NON-HIT SONG</h1>
                <h2>{confidence:.2f}% Confidence</h2>
            </div>
            """,
            unsafe_allow_html=True
        )

        st.progress(float(confidence) / 100)

    st.markdown("---")

    st.subheader("📊 Input Feature Snapshot")

    feature_df = pd.DataFrame({
        "Feature": [
            "Danceability",
            "Energy",
            "Speechiness",
            "Acousticness",
            "Liveness",
            "Valence"
        ],
        "Value": [
            danceability,
            energy,
            speechiness,
            acousticness,
            liveness,
            valence
        ]
    })

    st.dataframe(
        feature_df,
        use_container_width=True
    )

    st.success(
        "Prediction completed successfully."
    )

