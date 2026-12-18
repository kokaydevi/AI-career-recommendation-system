"""Unit tests for the AI-Based Career Recommendation System."""

from recommender import (
    CareerRecommenderEngine,
    UserProfile,
    load_career_dataset,
    parse_freeform_tokens,
)


def test_dataset_loads_with_expected_shape():
    df = load_career_dataset()
    assert len(df) >= 40
    assert "career_title" in df.columns
    assert df["skills_list"].apply(len).min() >= 1


def test_ai_ml_profile_ranks_ml_roles_at_top():
    engine = CareerRecommenderEngine(load_career_dataset())
    profile = UserProfile(
        skills=["Python", "Scikit-learn", "TensorFlow", "PyTorch", "SQL", "Statistics"],
        interests=["Artificial Intelligence", "Mathematics", "Research"],
        education="Bachelor's",
        work_style="Building & Engineering",
        experience_level="Mid Level",
    )
    recs = engine.recommend(profile, top_k=5)
    assert len(recs) == 5
    top_titles = [r.career_title for r in recs[:3]]
    assert any("Machine Learning" in t or "Data Scientist" in t or "AI" in t for t in top_titles)
    assert recs[0].overall_score >= recs[1].overall_score


def test_skill_gap_and_cluster_peers():
    engine = CareerRecommenderEngine(load_career_dataset())
    profile = UserProfile(skills=["Python", "SQL"], interests=["Data Analysis"])
    recs = engine.recommend(profile, top_k=3)
    assert recs
    best = recs[0]
    assert len(best.learning_roadmap) >= 3
    peers = engine.get_cluster_peers(best.career_id, limit=3)
    assert not peers.empty


def test_parse_freeform_tokens_deduplicates():
    tokens = parse_freeform_tokens("Python, python; Docker,  SQL ")
    assert tokens == ["Python", "Docker", "SQL"]
