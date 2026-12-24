import streamlit as st
import pandas as pd
import plotly.express as px

from engine import (
    analyze_audio,
    analyze_image,
    fuse,
    demo_samples,
    cluster
)
from storage import Store

st.set_page_config(
    page_title="BioDiscover AI",
    page_icon="🌿",
    layout="wide"
)

st.title("🌿 BioDiscover AI")
st.subheader("Intelligent Biodiversity Discovery Platform")

@st.cache_resource
def get_store():
    return Store()

db = get_store()

pages = [
    "Home",
    "Intelligence Dashboard",
    "Audio Analysis",
    "Image Analysis",
    "Multimodal Analysis",
    "Unknown Pattern Discovery",
    "Research Investigation Centre",
    "Biodiversity Analytics",
    "Observation History"
]

with st.sidebar:
    st.title("🌿 BioDiscover AI")
    page = st.radio("Navigation", pages)

    if st.button("Load demo observations"):
        for r in demo_samples():
            db.save(r, demo=True)
        st.success("Demo observations loaded.")

    if st.button("Clear demo records"):
        db.clear_demo()
        st.success("Demo records cleared.")


def show_result(r):
    st.subheader("Analysis Result")

    a, b, c = st.columns(3)

    a.metric("Status", r["status"])
    b.metric("Novelty Score", r["novelty"])
    c.metric("Research Priority", r["priority"])

    st.write(r["explanation"])


def save_result(r, location):
    r = dict(r, location=location)
    db.save(r)
    st.success("Observation saved successfully.")


def chart_counts(df, col, title):
    if not df.empty:
        counts = (
            df[col]
            .value_counts()
            .rename_axis(col)
            .reset_index(name="count")
        )

        st.plotly_chart(
            px.bar(counts, x=col, y="count", title=title),
            use_container_width=True
        )


if page == "Home":

    st.header("Welcome to BioDiscover AI")

    st.write(
        "An intelligent biodiversity discovery platform "
        "for exploring wildlife audio and images."
    )

    st.info(
        "Upload wildlife recordings and camera-trap images "
        "to explore AI predictions and observation patterns."
    )

    st.markdown("### Main Features")

    c1, c2, c3 = st.columns(3)

    c1.write("🎵 Audio Analysis")
    c2.write("📷 AI Image Analysis")
    c3.write("🔍 Unknown Pattern Discovery")

    st.markdown("### Discovery Pipeline")
    st.write(
        "Input → Feature Extraction → AI Screening "
        "→ Evidence Fusion → Research Review"
    )


elif page == "Intelligence Dashboard":

    st.header("Intelligence Dashboard")

    df = db.all()

    if df.empty:
        st.info("Load demo observations or analyze a file first.")

    else:
        a, b, c, d = st.columns(4)

        a.metric("Observations", len(df))
        b.metric("Flagged", int((df.status == "Unfamiliar").sum()))
        c.metric("Noise", int((df.status == "Noise").sum()))
        d.metric("Priority ≥ 60", int((df.priority >= 60).sum()))

        chart_counts(df, "status", "Observation Status")

        st.dataframe(
            df.drop(columns=["embedding"]),
            use_container_width=True
        )


elif page in ["Audio Analysis", "Image Analysis"]:

    audio = page == "Audio Analysis"

    st.header(page)

    location = st.text_input(
        "Monitoring Station",
        "Ooty Forest"
    )

    uploaded = st.file_uploader(
        "Upload your file",
        type=["wav", "mp3", "flac", "ogg"]
        if audio else ["jpg", "jpeg", "png"]
    )

    if uploaded:

        if audio:
            st.audio(uploaded.getvalue())
        else:
            st.image(uploaded.getvalue(), width=400)

        if st.button("Analyze", type="primary"):

            try:
                with st.spinner("Analyzing..."):

                    if audio:
                        r = analyze_audio(
                            uploaded.getvalue(),
                            uploaded.name
                        )
                    else:
                        r = analyze_image(
                            uploaded.getvalue(),
                            uploaded.name
                        )

                st.session_state[page] = r

            except Exception as e:
                st.error(f"Analysis failed: {e}")

        if page in st.session_state:

            r = st.session_state[page]

            show_result(r)

            if st.button("Save observation"):
                save_result(r, location)


elif page == "Multimodal Analysis":

    st.header("Multimodal Analysis")

    a = st.session_state.get("Audio Analysis")
    b = st.session_state.get("Image Analysis")

    if a and b:

        if st.button("Fuse Evidence", type="primary"):
            st.session_state["fusion"] = fuse(a, b)

        if "fusion" in st.session_state:

            r = st.session_state["fusion"]

            show_result(r)

            location = st.text_input(
                "Monitoring Station",
                "Ooty Forest"
            )

            if st.button("Save fused observation"):
                save_result(r, location)

    else:
        st.info(
            "Complete Audio Analysis and Image Analysis first."
        )


elif page == "Unknown Pattern Discovery":

    st.header("Unknown Pattern Discovery")

    df = db.all()

    if df.empty:
        st.info("No observations available.")

    else:
        eps = st.slider(
            "Clustering Radius",
            0.1, 2.0, 0.6, 0.1
        )

        if st.button("Run DBSCAN"):

            out = cluster(df, eps)

            if out.empty:
                st.info("No compatible observations found.")
            else:
                st.dataframe(out, use_container_width=True)

            st.caption(
                "Clusters are similarity groups, not species identifications."
            )


elif page == "Research Investigation Centre":

    st.header("Research Investigation Centre")

    df = db.all()

    if df.empty:
        st.info("No observations available.")

    else:
        df = df.sort_values("priority", ascending=False)

        st.dataframe(
            df[[
                "id", "name", "modality",
                "status", "priority", "source", "review"
            ]],
            use_container_width=True
        )

        oid = st.selectbox("Observation ID", df.id.tolist())

        status = st.selectbox(
            "Review Status",
            ["Pending Review", "Investigating", "Reviewed", "Dismissed"]
        )

        if st.button("Update Review"):
            db.review(oid, status)
            st.success("Review updated.")


elif page == "Biodiversity Analytics":

    st.header("Biodiversity Analytics")

    df = db.all()

    if df.empty:
        st.info("No observations available.")

    else:
        chart_counts(df, "modality", "Observations by Modality")
        chart_counts(df, "location", "Monitoring Stations")
        chart_counts(df, "status", "Screening Outcomes")

        st.plotly_chart(
            px.scatter(
                df,
                x="novelty",
                y="priority",
                color="status",
                hover_name="name"
            ),
            use_container_width=True
        )


else:

    st.header("Observation History")

    df = db.all()

    if df.empty:
        st.info("No observations available.")

    else:
        view = df.drop(columns=["embedding"])

        st.dataframe(
            view,
            use_container_width=True
        )

        st.download_button(
            "Download CSV",
            view.to_csv(index=False).encode(),
            "observations.csv",
            "text/csv"
        )