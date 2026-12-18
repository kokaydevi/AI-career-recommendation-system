"""Streamlit Web Application for the AI-Based Career Recommendation System."""

from __future__ import annotations

import os
import tempfile

os.environ.setdefault("MPLCONFIGDIR", os.path.join(tempfile.gettempdir(), "mplconfig"))

import matplotlib.pyplot as plt
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import seaborn as sns
import streamlit as st

from recommender import (
    CareerRecommendation,
    CareerRecommenderEngine,
    UserProfile,
    load_career_dataset,
    parse_freeform_tokens,
)

st.set_page_config(
    page_title="AI Career Recommendation System",
    page_icon="🧭",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
    .block-container {
        padding-top: 1.4rem;
        padding-bottom: 2rem;
    }
    .hero-banner {
        background: linear-gradient(120deg, #0f172a 0%, #1e3a8a 60%, #0284c7 100%);
        color: #ffffff;
        padding: 1.35rem 1.6rem;
        border-radius: 14px;
        margin-bottom: 1.2rem;
        box-shadow: 0 8px 24px rgba(15, 23, 42, 0.14);
    }
    .hero-banner h1 {
        margin: 0;
        font-size: 1.85rem;
        font-weight: 700;
        color: #ffffff;
    }
    .hero-banner p {
        margin: 0.4rem 0 0 0;
        font-size: 0.98rem;
        color: #e0f2fe;
    }
    .badge-match {
        display: inline-block;
        background: #dcfce7;
        color: #166534;
        border: 1px solid #86efac;
        border-radius: 999px;
        padding: 2px 10px;
        margin: 2px 4px 2px 0;
        font-size: 0.82rem;
        font-weight: 600;
    }
    .badge-gap {
        display: inline-block;
        background: #fef3c7;
        color: #92400e;
        border: 1px solid #fcd34d;
        border-radius: 999px;
        padding: 2px 10px;
        margin: 2px 4px 2px 0;
        font-size: 0.82rem;
        font-weight: 600;
    }
    .career-card {
        border: 1px solid #e2e8f0;
        border-radius: 12px;
        padding: 1rem 1.2rem;
        margin-bottom: 0.85rem;
        background: #ffffff;
    }
    [data-testid="stMetricValue"] {
        font-size: 1.45rem;
    }
</style>
"""

PRESET_PROFILES: dict[str, dict[str, object]] = {
    "AI & ML Student": {
        "skills": ["Python", "Pandas", "NumPy", "Scikit-learn", "SQL", "Statistics"],
        "interests": ["Artificial Intelligence", "Mathematics", "Research", "Automation"],
        "education": "Bachelor's",
        "work_style": "Building & Engineering",
        "experience_level": "Mid Level",
    },
    "Data & Business Analytics": {
        "skills": ["SQL", "Excel", "Python", "Pandas", "Power BI", "Tableau"],
        "interests": ["Data Analysis", "Business Insights", "Visualization", "Storytelling with Data"],
        "education": "Bachelor's",
        "work_style": "Analytical & Research",
        "experience_level": "Entry Level",
    },
    "Cybersecurity & Cloud": {
        "skills": ["Linux", "Network Security", "Python", "AWS", "Docker", "Incident Response"],
        "interests": ["Security & Privacy", "Cloud Infrastructure", "Troubleshooting"],
        "education": "Bachelor's",
        "work_style": "Security & Operations",
        "experience_level": "Entry Level",
    },
    "Full Stack & Product": {
        "skills": ["JavaScript", "TypeScript", "React", "Python", "SQL", "Git"],
        "interests": ["Product Building", "Web Technologies", "User Experience"],
        "education": "Bachelor's",
        "work_style": "Building & Engineering",
        "experience_level": "Entry Level",
    },
    "Custom Blank Profile": {
        "skills": [],
        "interests": [],
        "education": "Bachelor's",
        "work_style": "Any",
        "experience_level": "Any",
    },
}


@st.cache_resource
def get_engine() -> CareerRecommenderEngine:
    """Load the dataset and initialize the AI engine once per session."""
    df = load_career_dataset()
    return CareerRecommenderEngine(df=df, n_clusters=6)


def format_action_plan_markdown(
    profile: UserProfile, recommendations: list[CareerRecommendation]
) -> str:
    """Generate a downloadable Markdown report of the personalized recommendations."""
    lines = [
        "# AI-Based Career Recommendation Report",
        "",
        "## Candidate Profile",
        f"- **Education:** {profile.education}",
        f"- **Preferred Work Style:** {profile.work_style}",
        f"- **Target Experience Level:** {profile.experience_level}",
        f"- **Skills:** {', '.join(profile.skills) if profile.skills else 'None specified'}",
        f"- **Interests:** {', '.join(profile.interests) if profile.interests else 'None specified'}",
        "",
        "## Top Recommended Careers",
    ]
    for rank, rec in enumerate(recommendations, start=1):
        lines.extend(
            [
                f"### {rank}. {rec.career_title} ({rec.overall_score:.1f}% Match)",
                f"- **Domain:** {rec.domain}",
                f"- **Average Salary:** ${rec.avg_salary_usd:,} | **Projected Growth:** +{rec.demand_growth_pct}%",
                f"- **Matched Skills:** {', '.join(rec.matched_skills) if rec.matched_skills else 'None yet'}",
                f"- **Skills to Learn:** {', '.join(rec.missing_skills) if rec.missing_skills else 'All core skills covered'}",
                f"- **Recommended Certifications:** {', '.join(rec.recommended_certifications)}",
                "- **Learning Roadmap:**",
            ]
        )
        for step_idx, step in enumerate(rec.learning_roadmap, start=1):
            lines.append(f"  {step_idx}. {step}")
        lines.append("")
    return "\n".join(lines)


def render_recommendation_card(
    rank: int, rec: CareerRecommendation, engine: CareerRecommenderEngine
) -> None:
    """Render an individual career match card with skill badges and learning roadmap."""
    with st.expander(
        f"#{rank}  {rec.career_title}  —  {rec.overall_score:.1f}% Match  |  {rec.domain}  |  ${rec.avg_salary_usd:,}/yr",
        expanded=(rank <= 2),
    ):
        col_left, col_right = st.columns([2.2, 1.0])
        with col_left:
            st.markdown(f"**Role Summary:** {rec.description}")
            st.markdown(
                f"**Education:** `{rec.min_education}` &nbsp;|&nbsp; "
                f"**Level:** `{rec.experience_level}` &nbsp;|&nbsp; "
                f"**Work Style:** `{rec.work_style}` &nbsp;|&nbsp; "
                f"**Remote:** `{rec.remote_friendly}`"
            )

            matched_html = (
                "".join(f'<span class="badge-match">✓ {s}</span>' for s in rec.matched_skills)
                if rec.matched_skills
                else '<span style="color:#64748b;">No direct skill matches yet</span>'
            )
            missing_html = (
                "".join(f'<span class="badge-gap">+ {s}</span>' for s in rec.missing_skills)
                if rec.missing_skills
                else '<span class="badge-match">All core required skills matched!</span>'
            )

            st.markdown(f"**Matched Skills:**<br>{matched_html}", unsafe_allow_html=True)
            st.markdown(f"**Skill Gap (Next to Learn):**<br>{missing_html}", unsafe_allow_html=True)

        with col_right:
            st.metric("Overall Match", f"{rec.overall_score:.1f}%")
            st.progress(min(100, int(round(rec.overall_score))) / 100)
            st.caption(
                f"Skills: {rec.skill_score:.1f}% • Interests: {rec.interest_score:.1f}% • Fit: {rec.profile_fit_score:.1f}%"
            )
            st.metric("Market Growth", f"+{rec.demand_growth_pct}%", help="Projected job demand growth")

        road_col, cert_col = st.columns(2)
        with road_col:
            st.markdown("**4-Step Learning Roadmap**")
            for step_num, step in enumerate(rec.learning_roadmap, start=1):
                st.markdown(f"{step_num}. {step}")
        with cert_col:
            st.markdown("**Recommended Certifications**")
            for cert in rec.recommended_certifications:
                st.markdown(f"- {cert}")
            peers = engine.get_cluster_peers(rec.career_id, limit=3)
            if not peers.empty:
                peer_names = ", ".join(peers["career_title"].tolist())
                st.info(f"**Related Careers (AI Cluster #{rec.cluster_id}):** {peer_names}")


def render_recommendations_tab(
    engine: CareerRecommenderEngine,
    profile: UserProfile,
    top_k: int,
    domain_filter: str,
) -> None:
    """Render Tab 1: AI Career Recommendations, charts, and skill gap analysis."""
    if not profile.skills and not profile.interests:
        st.info(
            "Select at least one skill or interest in the sidebar (or choose a Sample Persona) to generate personalized career recommendations."
        )
        return

    recommendations = engine.recommend(profile=profile, top_k=top_k, domain_filter=domain_filter)
    if not recommendations:
        st.warning(
            "No careers matched your strict filters. Try lowering the minimum salary filter or setting Domain to 'All'."
        )
        return

    best = recommendations[0]
    avg_salary_top = int(sum(r.avg_salary_usd for r in recommendations) / len(recommendations))

    m1, m2 = st.columns(2)
    m1.metric("Top Career Match", best.career_title)
    m2.metric("Best Match Score", f"{best.overall_score:.1f}%")
    m3, m4 = st.columns(2)
    m3.metric("Top Matches Avg Salary", f"${avg_salary_top:,}")
    m4.metric("Top Match Demand Growth", f"+{best.demand_growth_pct}%")

    chart_col1, chart_col2 = st.columns([1.25, 1.0])
    with chart_col1:
        chart_df = pd.DataFrame(
            [
                {
                    "Career": r.career_title,
                    "Overall Match %": r.overall_score,
                    "Skill Score %": r.skill_score,
                    "Interest Score %": r.interest_score,
                    "Profile Fit %": r.profile_fit_score,
                }
                for r in recommendations
            ]
        ).sort_values("Overall Match %", ascending=True)

        fig_bar = px.bar(
            chart_df,
            x="Overall Match %",
            y="Career",
            orientation="h",
            color="Overall Match %",
            color_continuous_scale="Blues",
            text="Overall Match %",
            title="Top Career Match Ranking",
            hover_data=["Skill Score %", "Interest Score %", "Profile Fit %"],
        )
        fig_bar.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
        fig_bar.update_layout(
            height=360,
            margin=dict(l=10, r=55, t=44, b=15),
            xaxis_range=[0, 118],
            coloraxis_showscale=False,
        )
        st.plotly_chart(fig_bar, use_container_width=True)

    with chart_col2:
        categories = [
            "Skills",
            "Interests",
            "Profile Fit",
            "Growth",
            "Overall",
        ]
        growth_index = min(100.0, best.demand_growth_pct * 2.4)
        values = [
            best.skill_score,
            best.interest_score,
            best.profile_fit_score,
            growth_index,
            best.overall_score,
        ]
        fig_radar = go.Figure(
            data=[
                go.Scatterpolar(
                    r=values + [values[0]],
                    theta=categories + [categories[0]],
                    fill="toself",
                    fillcolor="rgba(37, 99, 235, 0.25)",
                    line=dict(color="#3b82f6", width=2.5),
                    name=best.career_title,
                )
            ]
        )
        fig_radar.update_layout(
            polar=dict(radialaxis=dict(visible=True, range=[0, 100], tickfont=dict(size=10))),
            showlegend=False,
            title=f"Fit Radar: {best.career_title}",
            height=360,
            margin=dict(l=55, r=55, t=48, b=30),
        )
        st.plotly_chart(fig_radar, use_container_width=True)

    st.subheader("Detailed Career Recommendations & Skill Gap Roadmaps")
    for idx, rec in enumerate(recommendations, start=1):
        render_recommendation_card(idx, rec, engine)

    # Export action plan
    action_md = format_action_plan_markdown(profile, recommendations)
    summary_csv = pd.DataFrame(
        [
            {
                "Rank": i,
                "Career": r.career_title,
                "Domain": r.domain,
                "Overall_Match_%": r.overall_score,
                "Skill_Score_%": r.skill_score,
                "Interest_Score_%": r.interest_score,
                "Profile_Fit_%": r.profile_fit_score,
                "Avg_Salary_USD": r.avg_salary_usd,
                "Growth_%": r.demand_growth_pct,
                "Missing_Skills": "; ".join(r.missing_skills),
            }
            for i, r in enumerate(recommendations, start=1)
        ]
    ).to_csv(index=False)

    dl1, dl2 = st.columns(2)
    with dl1:
        st.download_button(
            label="Download Career Action Plan (.md)",
            data=action_md,
            file_name="career_action_plan.md",
            mime="text/markdown",
            use_container_width=True,
        )
    with dl2:
        st.download_button(
            label="Download Match Results (.csv)",
            data=summary_csv,
            file_name="career_recommendations.csv",
            mime="text/csv",
            use_container_width=True,
        )


def render_eda_tab(engine: CareerRecommenderEngine) -> None:
    """Render Tab 2: Dataset Insights, Matplotlib/Seaborn charts, and K-Means Clusters."""
    df = engine.df

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Total Career Roles", len(df))
    k2.metric("Industry Domains", df["domain"].nunique())
    k3.metric("Mean Annual Salary", f"${int(df['avg_salary_usd'].mean()):,}")
    k4.metric("Avg Growth Outlook", f"+{df['demand_growth_pct'].mean():.1f}%")

    c1, c2 = st.columns(2)
    with c1:
        fig_scatter = px.scatter(
            df,
            x="demand_growth_pct",
            y="avg_salary_usd",
            color="domain",
            size="avg_salary_usd",
            hover_name="career_title",
            hover_data=["min_education", "experience_level", "remote_friendly"],
            title="Career Market Landscape: Salary vs. Demand Growth",
            labels={
                "demand_growth_pct": "Projected Demand Growth (%)",
                "avg_salary_usd": "Average Salary (USD)",
            },
        )
        fig_scatter.update_layout(height=400, margin=dict(l=10, r=10, t=45, b=10))
        st.plotly_chart(fig_scatter, use_container_width=True)

    with c2:
        cluster_df = df.copy()
        cluster_df["Cluster"] = "Cluster " + cluster_df["cluster_id"].astype(str)
        fig_pca = px.scatter(
            cluster_df,
            x="pca_x",
            y="pca_y",
            color="Cluster",
            symbol="domain",
            hover_name="career_title",
            title="AI K-Means Career Clusters (2D PCA of TF-IDF Features)",
            labels={"pca_x": "PCA Component 1", "pca_y": "PCA Component 2"},
        )
        fig_pca.update_traces(marker=dict(size=10, opacity=0.88))
        fig_pca.update_layout(height=400, margin=dict(l=10, r=10, t=45, b=10))
        st.plotly_chart(fig_pca, use_container_width=True)

    s1, s2 = st.columns(2)
    with s1:
        top_skills = engine.get_top_skill_counts(top_n=12).sort_values("Career Count", ascending=True)
        sns.set_theme(style="whitegrid")
        fig_mpl, ax = plt.subplots(figsize=(7, 4.4))
        colors = sns.color_palette("Blues_d", n_colors=len(top_skills))
        ax.barh(top_skills["Skill"], top_skills["Career Count"], color=colors)
        ax.set_title("Top 12 Most In-Demand Skills Across Careers", fontsize=12, fontweight="bold")
        ax.set_xlabel("Number of Career Roles")
        fig_mpl.tight_layout()
        st.pyplot(fig_mpl)
        plt.close(fig_mpl)

    with s2:
        domain_salary = (
            df.groupby("domain", as_index=False)["avg_salary_usd"]
            .mean()
            .sort_values("avg_salary_usd", ascending=True)
        )
        fig_dom = px.bar(
            domain_salary,
            x="avg_salary_usd",
            y="domain",
            orientation="h",
            color="avg_salary_usd",
            color_continuous_scale="Teal",
            title="Average Salary by Industry Domain (USD)",
            labels={"avg_salary_usd": "Average Salary (USD)", "domain": "Domain"},
        )
        fig_dom.update_layout(height=390, margin=dict(l=10, r=10, t=45, b=10), coloraxis_showscale=False)
        st.plotly_chart(fig_dom, use_container_width=True)

    st.subheader("Explore Complete Career Dataset")
    search_query = st.text_input("Filter careers by keyword, skill, or domain", "")
    display_cols = [
        "career_id",
        "career_title",
        "domain",
        "min_education",
        "experience_level",
        "work_style",
        "avg_salary_usd",
        "demand_growth_pct",
        "required_skills",
    ]
    filtered = df[display_cols]
    if search_query.strip():
        mask = filtered.apply(
            lambda row: search_query.lower() in " ".join(row.astype(str)).lower(), axis=1
        )
        filtered = filtered[mask]
    st.dataframe(filtered, use_container_width=True, hide_index=True)


def render_architecture_tab() -> None:
    """Render Tab 3: Transparent AI explanation for evaluation and learning."""
    st.subheader("How the AI Recommendation Engine Works")
    st.markdown(
        """
This system uses a **Hybrid Content-Based & Unsupervised Machine Learning Pipeline** built with Python, Pandas, NumPy, and Scikit-learn:

1. **Feature Engineering & Text Vectorization (`TfidfVectorizer`)**
   - Career skills, interests, domains, and role descriptions are transformed into numerical TF-IDF n-gram vectors.
   - User-selected and custom-entered skills/interests are projected into the same vector space.

2. **Semantic Similarity & Exact Skill Gap Detection (`cosine_similarity`)**
   - **Cosine Similarity** measures semantic closeness between your profile and every career role.
   - **Token Overlap Engine** compares your exact skills against each role's `required_skills` to compute **Matched Skills** and **Missing Skills (Skill Gaps)**.

3. **Profile Eligibility & Preference Alignment**
   - Evaluates education level compatibility, preferred work style, target experience level, and salary expectations.

4. **Explainable Weighted Hybrid Scoring**
   - Combines **Skill Score**, **Interest Score**, and **Profile Fit Score** using the interactive weights from the sidebar:
   $$\\text{Overall Score} = w_s \\cdot \\text{Skill} + w_i \\cdot \\text{Interest} + w_f \\cdot \\text{Profile Fit}$$

5. **Career Clustering & Discovery (`KMeans` + `PCA`)**
   - Groups all 42 careers into 6 AI-discovered clusters and projects them onto 2D space using Principal Component Analysis (PCA) to recommend related alternative career paths.
        """
    )


def main() -> None:
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)
    engine = get_engine()
    vocab = engine.get_vocabulary()

    st.markdown(
        """
        <div class="hero-banner">
            <h1>🧭 AI-Based Career Recommendation System</h1>
            <p>Discover personalized career paths, quantify skill gaps, explore salary & growth trends, and generate a tailored learning roadmap using Scikit-learn & Streamlit.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.sidebar:
        st.header("Candidate Profile")
        preset_name = st.selectbox(
            "Load Sample Persona",
            options=list(PRESET_PROFILES.keys()),
            index=0,
            help="Quickly test the AI engine with realistic student profiles or build your own.",
        )
        preset = PRESET_PROFILES[preset_name]

        selected_skills = st.multiselect(
            "Technical & Core Skills",
            options=vocab["skills"],
            default=[s for s in preset["skills"] if s in vocab["skills"]],
        )
        custom_skills_text = st.text_input(
            "Additional Skills (comma-separated)",
            placeholder="e.g., FastAPI, LangChain, Communication",
        )

        selected_interests = st.multiselect(
            "Interests & Career Themes",
            options=vocab["interests"],
            default=[i for i in preset["interests"] if i in vocab["interests"]],
        )
        custom_interests_text = st.text_input(
            "Additional Interests (comma-separated)",
            placeholder="e.g., Healthcare, Generative AI",
        )

        education = st.selectbox(
            "Highest / Current Education",
            options=vocab["education_levels"],
            index=vocab["education_levels"].index(str(preset["education"])),
        )
        work_style_options = ["Any"] + vocab["work_styles"]
        work_style = st.selectbox(
            "Preferred Work Style",
            options=work_style_options,
            index=work_style_options.index(str(preset["work_style"]))
            if str(preset["work_style"]) in work_style_options
            else 0,
        )
        exp_options = ["Any"] + vocab["experience_levels"]
        experience_level = st.selectbox(
            "Target Experience Level",
            options=exp_options,
            index=exp_options.index(str(preset["experience_level"]))
            if str(preset["experience_level"]) in exp_options
            else 0,
        )

        st.divider()
        st.subheader("Filters & AI Weights")
        domain_filter = st.selectbox("Industry Domain Filter", options=["All"] + vocab["domains"])
        min_salary = st.slider("Minimum Target Salary (USD)", 0, 160000, 0, step=10000)
        strict_salary = st.checkbox("Strictly hide roles below target salary", value=False)
        top_k = st.slider("Number of Recommendations", 3, 10, 5)

        with st.expander("Customize AI Scoring Weights"):
            w_skill = st.slider("Skills Weight", 0.0, 1.0, 0.50, 0.05)
            w_interest = st.slider("Interests Weight", 0.0, 1.0, 0.30, 0.05)
            w_fit = st.slider("Education & Fit Weight", 0.0, 1.0, 0.20, 0.05)

    combined_skills = list(dict.fromkeys(selected_skills + parse_freeform_tokens(custom_skills_text)))
    combined_interests = list(
        dict.fromkeys(selected_interests + parse_freeform_tokens(custom_interests_text))
    )

    profile = UserProfile(
        skills=combined_skills,
        interests=combined_interests,
        education=education,
        work_style=work_style,
        experience_level=experience_level,
        min_salary_usd=min_salary,
        strict_salary_filter=strict_salary,
        skills_weight=w_skill,
        interests_weight=w_interest,
        profile_fit_weight=w_fit,
    )

    tab_rec, tab_eda, tab_arch = st.tabs(
        ["🎯 Career Recommendations", "📊 Dataset & Market Insights", "🧠 AI Architecture"]
    )
    with tab_rec:
        render_recommendations_tab(engine, profile, top_k=top_k, domain_filter=domain_filter)
    with tab_eda:
        render_eda_tab(engine)
    with tab_arch:
        render_architecture_tab()


if __name__ == "__main__":
    main()
