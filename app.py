"""Streamlit web app for the AI-Based Career Recommendation System."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import List

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from recommender import (
    DEFAULT_COHERENCE_THRESHOLD,
    CareerRecommendation,
    CareerRecommender,
    audit_dataset,
    benchmark_models,
    extract_vocab,
    load_dataset,
    parse_semicolon_list,
    parse_user_list,
)

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_DATASET_PATH = BASE_DIR / "career_dataset.csv"

st.set_page_config(
    page_title="AI Career Recommendation System",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Subtle, theme-friendly styling (works nicely in both light and dark modes).
st.markdown(
    """
    <style>
    .hero-box {
        padding: 1.25rem 1.5rem;
        border-radius: 14px;
        background: linear-gradient(135deg, rgba(79, 70, 229, 0.14), rgba(14, 165, 233, 0.10));
        border: 1px solid rgba(99, 102, 241, 0.28);
        margin-bottom: 1.2rem;
    }
    .hero-title {
        font-size: 1.75rem;
        font-weight: 700;
        margin: 0 0 0.25rem 0;
    }
    .hero-subtitle {
        font-size: 0.96rem;
        opacity: 0.85;
        margin: 0;
    }
    .career-card {
        padding: 1rem 1.2rem;
        border-radius: 12px;
        border: 1px solid rgba(128, 128, 128, 0.25);
        background: rgba(128, 128, 128, 0.05);
        margin-bottom: 0.75rem;
    }
    .career-rank {
        display: inline-block;
        padding: 0.15rem 0.55rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
        background: rgba(79, 70, 229, 0.18);
        color: #6366f1;
        margin-right: 0.5rem;
    }
    .career-name {
        font-size: 1.18rem;
        font-weight: 700;
    }
    .score-pill {
        float: right;
        padding: 0.2rem 0.65rem;
        border-radius: 999px;
        font-weight: 700;
        font-size: 0.9rem;
        background: rgba(16, 185, 129, 0.16);
        color: #10b981;
    }
    .badge-match {
        display: inline-block;
        padding: 0.16rem 0.55rem;
        margin: 0.18rem 0.22rem 0 0;
        border-radius: 999px;
        font-size: 0.78rem;
        background: rgba(16, 185, 129, 0.16);
        border: 1px solid rgba(16, 185, 129, 0.35);
    }
    .badge-gap {
        display: inline-block;
        padding: 0.16rem 0.55rem;
        margin: 0.18rem 0.22rem 0 0;
        border-radius: 999px;
        font-size: 0.78rem;
        background: rgba(245, 158, 11, 0.16);
        border: 1px solid rgba(245, 158, 11, 0.35);
    }
    .badge-interest {
        display: inline-block;
        padding: 0.16rem 0.55rem;
        margin: 0.18rem 0.22rem 0 0;
        border-radius: 999px;
        font-size: 0.78rem;
        background: rgba(14, 165, 233, 0.16);
        border: 1px solid rgba(14, 165, 233, 0.35);
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(show_spinner=False)
def _load_default_dataset() -> pd.DataFrame:
    return load_dataset(DEFAULT_DATASET_PATH)


@st.cache_data(show_spinner=False)
def _audit_cached(df: pd.DataFrame, threshold: float) -> dict:
    return audit_dataset(df, threshold=threshold)


@st.cache_resource(show_spinner=False)
def _build_engine(df_key: str, df: pd.DataFrame) -> CareerRecommender:
    # df_key ensures cache invalidation whenever data source or filter changes.
    _ = df_key
    return CareerRecommender(df)


@st.cache_data(show_spinner=False)
def _run_benchmark_cached(df_key: str, df: pd.DataFrame) -> pd.DataFrame:
    _ = df_key
    return benchmark_models(df)


def _badges_html(items: List[str], css_class: str, empty_text: str) -> str:
    if not items:
        return f"<span style='opacity:0.65;font-size:0.84rem;'>{empty_text}</span>"
    return "".join(f"<span class='{css_class}'>{item}</span>" for item in items)


def _recs_to_dataframe(recs: List[CareerRecommendation]) -> pd.DataFrame:
    rows = []
    for rank, r in enumerate(recs, start=1):
        rows.append(
            {
                "Rank": rank,
                "Recommended Career": r.career,
                "Match Score (%)": r.final_score,
                "Content Similarity (%)": r.content_score,
                "ML Probability Score (%)": r.ml_score,
                "Education Fit (%)": r.education_score,
                "Matching Skills": "; ".join(r.matching_skills),
                "Skill Gaps to Learn": "; ".join(r.missing_skills),
                "Matching Interests": "; ".join(r.matching_interests),
                "Typical Education": "; ".join(r.typical_education),
                "Dataset Avg Score": r.avg_dataset_score,
                "Explanation": r.explanation,
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    st.markdown(
        """
        <div class="hero-box">
            <div class="hero-title">🎯 AI-Based Career Recommendation System</div>
            <p class="hero-subtitle">
                Hybrid TF-IDF cosine similarity + supervised ML ranking with automated data-quality auditing,
                skill-gap analysis, and peer candidate matching.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # ---- Sidebar configuration ----
    with st.sidebar:
        st.header("⚙️ Configuration")

        data_source = st.radio(
            "Dataset Source",
            ["Built-in Dataset (career_dataset.csv)", "Upload Custom CSV"],
            help="Use the provided 200-row dataset or upload your own CSV with the same columns.",
        )

        uploaded_file = None
        if data_source == "Upload Custom CSV":
            uploaded_file = st.file_uploader("Upload CSV", type=["csv"])
            if uploaded_file is not None:
                try:
                    raw_df = load_dataset(uploaded_file)
                    source_tag = f"upload:{uploaded_file.name}:{uploaded_file.size}"
                except Exception as exc:
                    st.error(f"Could not load CSV: {exc}")
                    st.stop()
            else:
                st.info("Upload a CSV file or switch back to the built-in dataset.")
                raw_df = _load_default_dataset()
                source_tag = "default"
        else:
            raw_df = _load_default_dataset()
            source_tag = "default"

        st.divider()
        st.subheader("Data Quality Filter")
        training_scope = st.radio(
            "Training Data Mode",
            [
                "Curated Coherent Subset (Recommended)",
                "Full Raw Dataset (All Rows)",
                "Custom Coherence Threshold",
            ],
            help=(
                "The built-in dataset contains coherent career labels in its core rows and "
                "shuffled/inconsistent labels in later rows. Filtering improves recommendation quality."
            ),
        )

        coherence_threshold = DEFAULT_COHERENCE_THRESHOLD
        if training_scope == "Custom Coherence Threshold":
            coherence_threshold = st.slider(
                "Minimum Coherence Score",
                min_value=0.0,
                max_value=0.60,
                value=DEFAULT_COHERENCE_THRESHOLD,
                step=0.02,
            )

        audit = _audit_cached(raw_df, threshold=coherence_threshold)
        annotated_df: pd.DataFrame = audit["annotated_df"]

        if training_scope == "Full Raw Dataset (All Rows)":
            active_df = annotated_df.copy()
            scope_label = f"Full ({len(active_df)} rows)"
        else:
            filtered = annotated_df[annotated_df["Is_Coherent"]].copy()
            if len(filtered) >= 10:
                active_df = filtered.reset_index(drop=True)
                scope_label = f"Coherent ({len(active_df)}/{len(annotated_df)} rows)"
            else:
                active_df = annotated_df.copy()
                scope_label = f"Full fallback ({len(active_df)} rows)"
                st.warning("Too few rows met the threshold; using the full dataset.")

        st.caption(
            f"Active training set: **{scope_label}** · "
            f"**{active_df['Recommended_Career'].nunique()}** careers"
        )

        st.divider()
        st.subheader("Recommendation Engine")
        mode = st.selectbox(
            "Ranking Mode",
            [
                "Hybrid AI",
                "Content-Based (TF-IDF Cosine)",
                "ML Classifier (Logistic Regression)",
            ],
        )
        top_k = st.slider("Top Recommendations", min_value=3, max_value=10, value=5)

        content_weight = 0.65
        if mode == "Hybrid AI":
            content_weight = st.slider(
                "Content Similarity vs. ML Weight",
                min_value=0.0,
                max_value=1.0,
                value=0.65,
                step=0.05,
                help="Higher values favor TF-IDF skill/interest similarity; lower values favor ML probabilities.",
            )
        edu_weight = st.slider(
            "Education Alignment Bonus",
            min_value=0.0,
            max_value=0.30,
            value=0.10,
            step=0.05,
        )

        st.divider()
        st.subheader("Quick Sample Profile")
        sample_options = ["(Custom Input)"] + [
            f"#{int(r['CandidateID'])} {r['Name']} — {r['Recommended_Career']}"
            for _, r in active_df.head(30).iterrows()
        ]
        chosen_sample = st.selectbox("Load a sample candidate", sample_options)

    # Build engine & vocab.
    engine_key = f"{source_tag}|{training_scope}|{coherence_threshold:.2f}|{len(active_df)}"
    engine = _build_engine(engine_key, active_df)
    all_skills, all_interests, edu_levels = extract_vocab(active_df)

    # Resolve defaults from sample profile if selected.
    default_skills = ["Python", "Machine Learning", "Data Analysis"]
    default_interests = ["Technology", "Data Science"]
    default_edu = edu_levels[0] if edu_levels else "Bachelor's"
    default_age = 26

    if chosen_sample != "(Custom Input)":
        sample_id = int(chosen_sample.split()[0].lstrip("#"))
        sample_row = active_df[active_df["CandidateID"] == sample_id]
        if not sample_row.empty:
            sr = sample_row.iloc[0]
            default_skills = [s for s in parse_semicolon_list(sr["Skills"]) if s in all_skills]
            default_interests = [i for i in parse_semicolon_list(sr["Interests"]) if i in all_interests]
            if sr["Education"] in edu_levels:
                default_edu = sr["Education"]
            default_age = int(sr["Age"])

    # Keep only valid defaults.
    default_skills = [s for s in default_skills if s in all_skills]
    default_interests = [i for i in default_interests if i in all_interests]

    # Show subtle data quality alert banner if flagged rows are excluded.
    if audit["flagged_rows"] > 0 and training_scope != "Full Raw Dataset (All Rows)":
        st.info(
            f"**Data Quality Audit:** Detected **{audit['coherent_rows']} coherent** profiles "
            f"and **{audit['flagged_rows']} inconsistent/noisy** rows (coherence < {coherence_threshold:.2f}). "
            f"Using the coherent subset for reliable AI matching. You can inspect both in **Dataset & Analytics** "
            f"or toggle back to all rows in the sidebar.",
            icon="🛡️",
        )
    elif audit["flagged_rows"] > 0 and training_scope == "Full Raw Dataset (All Rows)":
        st.warning(
            f"**Notice:** Full raw dataset includes **{audit['flagged_rows']} low-coherence rows**, "
            f"which may reduce recommendation accuracy. Switch to **Curated Coherent Subset** in the sidebar to filter them out.",
            icon="⚠️",
        )

    tab_rec, tab_data, tab_model = st.tabs(
        ["🎯 Career Recommender", "📊 Dataset & Analytics", "🤖 Model Insights"]
    )

    # =========================================================================
    # TAB 1: CAREER RECOMMENDER
    # =========================================================================
    with tab_rec:
        st.subheader("Build Your Candidate Profile")

        col1, col2 = st.columns([1.35, 1.0])
        with col1:
            selected_skills = st.multiselect(
                "Select Your Skills",
                options=all_skills,
                default=default_skills,
                placeholder="Choose one or more skills...",
                key=f"skills_{chosen_sample}",
            )
            extra_skills = st.text_input(
                "Add Custom Skills (comma or semicolon separated)",
                placeholder="e.g., PyTorch, Docker, Power BI",
                key=f"extra_skills_{chosen_sample}",
            )

        with col2:
            selected_interests = st.multiselect(
                "Select Your Interests",
                options=all_interests,
                default=default_interests,
                placeholder="Choose one or more interests...",
                key=f"interests_{chosen_sample}",
            )
            extra_interests = st.text_input(
                "Add Custom Interests (comma or semicolon separated)",
                placeholder="e.g., FinTech, Robotics, Healthcare",
                key=f"extra_interests_{chosen_sample}",
            )

        c_edu, c_age, c_btn = st.columns([1.0, 1.0, 1.0])
        with c_edu:
            edu_index = edu_levels.index(default_edu) if default_edu in edu_levels else 0
            education = st.selectbox(
                "Highest Education Level",
                options=edu_levels,
                index=edu_index,
                key=f"edu_{chosen_sample}",
            )
        with c_age:
            age = st.slider(
                "Age",
                min_value=18,
                max_value=65,
                value=max(18, min(65, default_age)),
                key=f"age_{chosen_sample}",
            )
        with c_btn:
            st.markdown("<div style='height:1.65rem;'></div>", unsafe_allow_html=True)
            _ = st.button("🚀 Generate Recommendations", type="primary", use_container_width=True)

        user_skills = parse_user_list(selected_skills, extra_skills)
        user_interests = parse_user_list(selected_interests, extra_interests)

        if not user_skills and not user_interests:
            st.warning("Please select or enter at least one skill or interest to get recommendations.")
        else:
            recs = engine.recommend(
                skills=user_skills,
                interests=user_interests,
                education=education,
                age=age,
                top_k=top_k,
                mode=mode,
                content_weight=content_weight,
                education_weight=edu_weight,
            )

            st.divider()
            top_rec = recs[0]
            k1, k2, k3, k4 = st.columns(4)
            k1.metric("Top Career Match", top_rec.career)
            k2.metric("Overall Match Score", f"{top_rec.final_score:.1f}%")
            k3.metric("Skills Matched (Top Role)", f"{len(top_rec.matching_skills)}")
            k4.metric("Ranking Mode", mode.split(" (")[0])

            chart_col, list_col = st.columns([1.05, 1.35])

            with chart_col:
                st.markdown("#### Score Comparison")
                chart_df = pd.DataFrame(
                    {
                        "Career": [r.career for r in recs][::-1],
                        "Final Match": [r.final_score for r in recs][::-1],
                        "Content Sim": [r.content_score for r in recs][::-1],
                        "ML Prob (Scaled)": [r.ml_score for r in recs][::-1],
                    }
                )
                fig = go.Figure()
                fig.add_trace(
                    go.Bar(
                        y=chart_df["Career"],
                        x=chart_df["Final Match"],
                        orientation="h",
                        name="Final Match %",
                        marker_color="#6366f1",
                        text=[f"{v:.1f}%" for v in chart_df["Final Match"]],
                        textposition="auto",
                    )
                )
                fig.update_layout(
                    xaxis=dict(title="Match Score (%)", range=[0, 105]),
                    yaxis=dict(title=""),
                    height=max(320, 62 * len(recs)),
                    margin=dict(l=10, r=15, t=15, b=35),
                    showlegend=False,
                )
                st.plotly_chart(fig, use_container_width=True)

                st.markdown("#### Component Breakdown")
                comp_df = chart_df.melt(
                    id_vars="Career",
                    value_vars=["Content Sim", "ML Prob (Scaled)"],
                    var_name="Component",
                    value_name="Score (%)",
                )
                fig_comp = px.bar(
                    comp_df,
                    x="Score (%)",
                    y="Career",
                    color="Component",
                    barmode="group",
                    orientation="h",
                    color_discrete_map={
                        "Content Sim": "#0ea5e9",
                        "ML Prob (Scaled)": "#10b981",
                    },
                )
                fig_comp.update_layout(
                    height=max(290, 56 * len(recs)),
                    margin=dict(l=10, r=15, t=10, b=30),
                    legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
                    xaxis=dict(range=[0, 105]),
                    yaxis=dict(title=""),
                )
                st.plotly_chart(fig_comp, use_container_width=True)

            with list_col:
                st.markdown(f"#### Top {len(recs)} Career Matches")
                for rank, r in enumerate(recs, start=1):
                    st.markdown(
                        f"""
                        <div class="career-card">
                            <div>
                                <span class="career-rank">#{rank}</span>
                                <span class="career-name">{r.career}</span>
                                <span class="score-pill">{r.final_score:.1f}% Match</span>
                            </div>
                            <div style="font-size:0.86rem;opacity:0.82;margin:0.45rem 0;">
                                {r.explanation}
                            </div>
                            <div style="font-size:0.8rem;margin-top:0.4rem;">
                                <strong>Matching Skills:</strong><br/>
                                {_badges_html(r.matching_skills, "badge-match", "No direct skill match — explore gaps below")}
                            </div>
                            <div style="font-size:0.8rem;margin-top:0.45rem;">
                                <strong>Suggested Skills to Learn:</strong><br/>
                                {_badges_html(r.missing_skills, "badge-gap", "You already cover this role's core skills!")}
                            </div>
                            <div style="font-size:0.8rem;margin-top:0.45rem;">
                                <strong>Matching Interests:</strong>
                                {_badges_html(r.matching_interests, "badge-interest", "Broad match")}
                            </div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                    with st.expander(
                        f"Details & Similar Candidates for {r.career} "
                        f"(Content {r.content_score:.1f}% · ML {r.ml_score:.1f}% · Edu {r.education_score:.1f}%)"
                    ):
                        st.caption(
                            f"Dataset benchmark avg score: **{r.avg_dataset_score:.2f}** · "
                            f"Based on **{r.sample_count}** profile(s) · "
                            f"Typical degrees: **{', '.join(r.typical_education)}**"
                        )
                        if r.top_peers:
                            st.dataframe(
                                pd.DataFrame(r.top_peers),
                                use_container_width=True,
                                hide_index=True,
                            )

            # Export controls.
            st.divider()
            export_df = _recs_to_dataframe(recs)
            exp1, exp2, _ = st.columns([1, 1, 3])
            with exp1:
                st.download_button(
                    "⬇️ Download Report (CSV)",
                    data=export_df.to_csv(index=False).encode("utf-8"),
                    file_name="career_recommendations.csv",
                    mime="text/csv",
                    use_container_width=True,
                )
            with exp2:
                payload = {
                    "profile": {
                        "skills": user_skills,
                        "interests": user_interests,
                        "education": education,
                        "age": age,
                    },
                    "settings": {
                        "mode": mode,
                        "training_scope": training_scope,
                        "content_weight": content_weight,
                        "education_weight": edu_weight,
                    },
                    "recommendations": export_df.to_dict(orient="records"),
                }
                st.download_button(
                    "⬇️ Download Report (JSON)",
                    data=json.dumps(payload, indent=2).encode("utf-8"),
                    file_name="career_recommendations.json",
                    mime="application/json",
                    use_container_width=True,
                )

    # =========================================================================
    # TAB 2: DATASET & ANALYTICS
    # =========================================================================
    with tab_data:
        st.subheader("Dataset Overview & Quality Audit")

        m1, m2, m3, m4, m5, m6 = st.columns(6)
        m1.metric("Total Candidates", audit["total_rows"])
        m2.metric("Coherent Profiles", f"{audit['coherent_rows']} ({audit['coherent_pct']}%)")
        m3.metric("Unique Careers", audit["total_careers"])
        m4.metric("Unique Skills", len(extract_vocab(raw_df)[0]))
        m5.metric("Unique Interests", len(extract_vocab(raw_df)[1]))
        m6.metric("Avg Rec. Score", f"{raw_df['Recommendation_Score'].mean():.3f}")

        st.markdown("#### Data Quality Audit: Label Coherence Across Candidate IDs")
        st.caption(
            "Skills-gated peer Jaccard similarity measures how consistently each candidate's skills and "
            "interests match other candidates assigned the same career. Low scores expose shuffled/noisy labels."
        )
        fig_audit = px.scatter(
            annotated_df,
            x="CandidateID",
            y="Coherence_Score",
            color="Is_Coherent",
            color_discrete_map={True: "#10b981", False: "#ef4444"},
            hover_data=["Name", "Recommended_Career", "Skills", "Interests"],
            labels={
                "CandidateID": "Candidate ID",
                "Coherence_Score": "Coherence Score (0–1)",
                "Is_Coherent": "Passes Threshold",
            },
        )
        fig_audit.add_hline(
            y=coherence_threshold,
            line_dash="dash",
            line_color="#f59e0b",
            annotation_text=f"Threshold = {coherence_threshold:.2f}",
            annotation_position="top right",
        )
        fig_audit.update_layout(height=320, margin=dict(l=10, r=10, t=20, b=30))
        st.plotly_chart(fig_audit, use_container_width=True)

        view_choice = st.radio(
            "Analytics Subset",
            ["Active Training Set", "Full Raw Dataset"],
            horizontal=True,
        )
        viz_df = active_df if view_choice == "Active Training Set" else annotated_df

        v1, v2 = st.columns(2)
        with v1:
            career_counts = (
                viz_df["Recommended_Career"]
                .value_counts()
                .head(15)
                .reset_index()
            )
            career_counts.columns = ["Career", "Count"]
            fig_careers = px.bar(
                career_counts.iloc[::-1],
                x="Count",
                y="Career",
                orientation="h",
                title="Top 15 Careers by Candidate Count",
                color="Count",
                color_continuous_scale="Purples",
            )
            fig_careers.update_layout(
                height=420, margin=dict(l=10, r=10, t=40, b=20), coloraxis_showscale=False
            )
            st.plotly_chart(fig_careers, use_container_width=True)

        with v2:
            edu_counts = viz_df["Education"].value_counts().reset_index()
            edu_counts.columns = ["Education", "Count"]
            fig_edu = px.pie(
                edu_counts,
                names="Education",
                values="Count",
                hole=0.45,
                title="Education Level Distribution",
                color_discrete_sequence=["#6366f1", "#0ea5e9", "#10b981", "#f59e0b"],
            )
            fig_edu.update_layout(height=420, margin=dict(l=10, r=10, t=40, b=20))
            st.plotly_chart(fig_edu, use_container_width=True)

        v3, v4 = st.columns(2)
        with v3:
            skill_counter = Counter(
                s for val in viz_df["Skills"] for s in parse_semicolon_list(val)
            )
            skill_df = pd.DataFrame(skill_counter.most_common(15), columns=["Skill", "Count"])
            fig_skills = px.bar(
                skill_df.iloc[::-1],
                x="Count",
                y="Skill",
                orientation="h",
                title="Top 15 Most Common Skills",
                color_discrete_sequence=["#0ea5e9"],
            )
            fig_skills.update_layout(height=400, margin=dict(l=10, r=10, t=40, b=20))
            st.plotly_chart(fig_skills, use_container_width=True)

        with v4:
            interest_counter = Counter(
                i for val in viz_df["Interests"] for i in parse_semicolon_list(val)
            )
            int_df = pd.DataFrame(interest_counter.most_common(12), columns=["Interest", "Count"])
            fig_int = px.bar(
                int_df.iloc[::-1],
                x="Count",
                y="Interest",
                orientation="h",
                title="Top 12 Most Common Interests",
                color_discrete_sequence=["#10b981"],
            )
            fig_int.update_layout(height=400, margin=dict(l=10, r=10, t=40, b=20))
            st.plotly_chart(fig_int, use_container_width=True)

        v5, v6 = st.columns(2)
        with v5:
            fig_score = px.histogram(
                viz_df,
                x="Recommendation_Score",
                nbins=11,
                title="Recommendation Score Distribution",
                color_discrete_sequence=["#6366f1"],
            )
            fig_score.update_layout(height=300, margin=dict(l=10, r=10, t=40, b=20))
            st.plotly_chart(fig_score, use_container_width=True)

        with v6:
            fig_age = px.histogram(
                viz_df,
                x="Age",
                color="Education",
                nbins=12,
                title="Candidate Age Distribution by Education",
                barmode="stack",
            )
            fig_age.update_layout(height=300, margin=dict(l=10, r=10, t=40, b=20))
            st.plotly_chart(fig_age, use_container_width=True)

        st.divider()
        st.markdown("#### Interactive Dataset Explorer")
        f1, f2, f3 = st.columns([1.2, 1.0, 1.0])
        with f1:
            search_q = st.text_input("Search Name, Skills, or Interests", placeholder="e.g., Python, SEO, John")
        with f2:
            career_filter = st.multiselect(
                "Filter by Career", sorted(annotated_df["Recommended_Career"].unique())
            )
        with f3:
            edu_filter = st.multiselect(
                "Filter by Education", sorted(annotated_df["Education"].unique())
            )

        table_df = annotated_df.copy()
        if search_q.strip():
            q = search_q.strip().lower()
            mask = (
                table_df["Name"].str.lower().str.contains(q, na=False)
                | table_df["Skills"].str.lower().str.contains(q, na=False)
                | table_df["Interests"].str.lower().str.contains(q, na=False)
                | table_df["Recommended_Career"].str.lower().str.contains(q, na=False)
            )
            table_df = table_df[mask]
        if career_filter:
            table_df = table_df[table_df["Recommended_Career"].isin(career_filter)]
        if edu_filter:
            table_df = table_df[table_df["Education"].isin(edu_filter)]

        st.caption(f"Showing **{len(table_df)}** of **{len(annotated_df)}** rows")
        st.dataframe(table_df, use_container_width=True, hide_index=True)

    # =========================================================================
    # TAB 3: MODEL INSIGHTS
    # =========================================================================
    with tab_model:
        st.subheader("Supervised ML Cross-Validation Benchmark")
        st.caption(
            "Comparing classifiers side-by-side on the **Coherent Subset** vs. the **Full Raw Dataset** "
            "(evaluated with Stratified K-Fold CV across careers with ≥ 2 samples)."
        )

        coherent_df = annotated_df[annotated_df["Is_Coherent"]].reset_index(drop=True)
        bench_coherent = _run_benchmark_cached(
            f"{source_tag}|coherent|{coherence_threshold:.2f}|{len(coherent_df)}",
            coherent_df,
        )
        bench_full = _run_benchmark_cached(
            f"{source_tag}|full|{len(annotated_df)}",
            annotated_df,
        )

        b1, b2 = st.columns(2)
        with b1:
            st.markdown(f"##### ✅ Coherent Subset ({len(coherent_df)} rows)")
            if not bench_coherent.empty:
                st.dataframe(bench_coherent, use_container_width=True, hide_index=True)
            else:
                st.info("Not enough multi-sample careers to run CV on this subset.")
        with b2:
            st.markdown(f"##### 🗂️ Full Raw Dataset ({len(annotated_df)} rows)")
            if not bench_full.empty:
                st.dataframe(bench_full, use_container_width=True, hide_index=True)
            else:
                st.info("Not enough multi-sample careers to run CV on the full dataset.")

        if not bench_coherent.empty and not bench_full.empty:
            comp_rows = []
            for _, row in bench_coherent.iterrows():
                comp_rows.append(
                    {
                        "Model": row["Model"],
                        "Dataset": "Coherent Subset",
                        "CV Accuracy (%)": row["CV Accuracy (%)"],
                        "Macro F1 (%)": row["Macro F1 (%)"],
                    }
                )
            for _, row in bench_full.iterrows():
                comp_rows.append(
                    {
                        "Model": row["Model"],
                        "Dataset": "Full Raw Dataset",
                        "CV Accuracy (%)": row["CV Accuracy (%)"],
                        "Macro F1 (%)": row["Macro F1 (%)"],
                    }
                )
            bench_plot_df = pd.DataFrame(comp_rows)

            fig_bench = px.bar(
                bench_plot_df,
                x="Model",
                y="CV Accuracy (%)",
                color="Dataset",
                barmode="group",
                text="CV Accuracy (%)",
                title="Impact of Data Quality on Cross-Validation Accuracy",
                color_discrete_map={
                    "Coherent Subset": "#10b981",
                    "Full Raw Dataset": "#ef4444",
                },
            )
            fig_bench.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
            fig_bench.update_layout(
                height=380,
                yaxis=dict(range=[0, 112]),
                margin=dict(l=10, r=10, t=50, b=30),
            )
            st.plotly_chart(fig_bench, use_container_width=True)

        st.divider()
        st.markdown("#### How the AI Recommendation Engine Works")
        a1, a2, a3 = st.columns(3)
        with a1:
            st.markdown(
                """
                **1. Phrase-Preserving NLP**
                - Custom tokenizer retains technical terms like `C++`, `C#`, `.NET`, `R`, `AI`, and `UI/UX`
                  that default regex tokenizers drop.
                - Normalizes aliases (`ML` → `Machine Learning`, `NLP` → `Natural Language Processing`,
                  `UX/UI` → `UI/UX`, `JS` → `JavaScript`).
                - Skills carry ~2× the weight of interests.
                """
            )
        with a2:
            st.markdown(
                """
                **2. Hybrid Ranking Formula**
                - **Content-Based**: TF-IDF cosine similarity against score-weighted career prototypes
                  (65%) blended with closest peer match (35%).
                - **Supervised ML**: Regularized Logistic Regression over TF-IDF + One-Hot Education.
                - **Education Alignment**: Configurable mild boost for degree match.
                """
            )
        with a3:
            st.markdown(
                """
                **3. Explainability & Audits**
                - **Skill-Gap Analysis**: Lists exact matching skills vs. high-frequency missing skills to learn.
                - **Peer Retrieval**: Shows the top matching real profiles inside each recommended role.
                - **Automated Audit**: Flags low-coherence rows before training so noisy labels do not corrupt rankings.
                """
            )


if __name__ == "__main__":
    main()
