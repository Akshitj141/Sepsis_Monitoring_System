import streamlit as st
import pandas as pd
import pickle
import matplotlib.pyplot as plt

from src.preprocess import clean_data
from src.feature_engineering import extract_features


# CONFIG

st.set_page_config(page_title="Sepsis Monitor", layout="wide")

@st.cache_resource
def load_model():
    return pickle.load(open("model.pkl", "rb"))

model = load_model()


# HEADER

st.title("🧠 Sepsis Monitoring System")
st.markdown("Track **sepsis risk progression for a single patient**")

st.divider()


# SIDEBAR

st.sidebar.header("📂 Upload Patient History")

uploaded_files = st.sidebar.file_uploader(
    "Upload patient files (chronological order)",
    type=["psv"],
    accept_multiple_files=True
)

threshold = st.sidebar.slider("Risk Threshold", 0.1, 0.5, 0.25)


# MAIN

if not uploaded_files:
    st.info("⬅️ Upload patient files to begin")
else:
    risks = []
    dfs = []

    
    # PROCESS FILES
   
    for file in uploaded_files:
        df = pd.read_csv(file, sep="|")
        df_clean = clean_data(df)

        features, _ = extract_features(df_clean)
        X = pd.DataFrame([features])

        prob = model.predict_proba(X)[0][1]

        risks.append(prob)
        dfs.append(df)

    latest_prob = risks[-1]
    latest_df = dfs[-1]
    pred = int(latest_prob >= threshold)


    # TOP SUMMARY
 
    st.subheader("📊 Current Patient Status")

    c1, c2, c3 = st.columns(3)

    with c1:
        st.metric("Current Risk", f"{latest_prob*100:.2f}%")

    with c2:
        st.metric("Threshold", threshold)

    with c3:
        st.metric("Status", "HIGH RISK" if pred else "LOW RISK")

    st.progress(float(latest_prob))

 
    # ALERT

    if pred:
        st.error("🚨 High Risk — Immediate Attention Required")
    else:
        st.success("✅ Patient Stable")

   
    # RISK TREND
  
    if len(risks) > 1:
        st.subheader("📈 Risk Progression")

        fig, ax = plt.subplots()
        ax.plot(risks, marker='o')
        ax.set_title("Sepsis Risk Over Time")
        ax.set_xlabel("Timepoint")
        ax.set_ylabel("Risk")

        st.pyplot(fig)

        # Insight
        if risks[-1] > risks[0]:
            st.warning("⚠️ Risk increasing over time")
        else:
            st.success("✅ Risk stable or decreasing")

    
    # VITALS (LATEST ONLY)
    
    st.subheader("📈 Current Vitals")

    vitals = ["HR", "O2Sat", "Temp", "SBP"]
    grid = st.columns(2)

    for i, vital in enumerate(vitals):
        if vital in latest_df.columns:
            with grid[i % 2]:
                fig, ax = plt.subplots()
                ax.plot(latest_df[vital])

                if vital == "HR":
                    ax.axhline(100, linestyle="--")
                if vital == "Temp":
                    ax.axhline(38, linestyle="--")

                ax.set_title(vital)
                st.pyplot(fig)

    
    # ADVICE
    
    st.subheader("🩺 Clinical Recommendation")

    if latest_prob >= 0.75:
        st.error("""
🚨 Critical Risk  
- Immediate ICU intervention  
- Start sepsis protocol  
""")
    elif latest_prob >= 0.5:
        st.warning("""
⚠️ High Risk  
- Monitor closely  
- Repeat tests  
""")
    elif latest_prob >= 0.25:
        st.info("""
🟡 Moderate Risk  
- Regular monitoring  
- Hydration  
""")
    else:
        st.success("""
🟢 Low Risk  
- Stable  
- Maintain precautions  
""")

    
    # RAW DATA
    
    with st.expander("📄 View Latest File Data"):
        st.dataframe(latest_df)

st.divider()
st.caption("Sepsis Monitoring System | Hackathon Final")