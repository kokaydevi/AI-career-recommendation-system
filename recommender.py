"""Core AI-Based Career Recommendation Engine.

Combines TF-IDF vectorization, cosine similarity, K-Means career clustering,
PCA 2D projection, and explainable hybrid scoring (skills, interests, education,
work style, and experience fit) over a structured career dataset.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
import math
from pathlib import Path
import re
from typing import Any

import numpy as np
import pandas as pd

try:
    from sklearn.cluster import KMeans as _SklearnKMeans
    from sklearn.decomposition import PCA as _SklearnPCA
    from sklearn.feature_extraction.text import TfidfVectorizer as _SklearnTfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity as _sklearn_cosine_similarity

    SKLEARN_AVAILABLE = True
except (ImportError, OSError):
    SKLEARN_AVAILABLE = False


_STOP_WORDS = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has", "he",
        "in", "is", "it", "its", "of", "on", "that", "the", "to", "was", "were",
        "will", "with", "into", "using", "across", "their", "them", "this", "or",
    }
)


class _NumpyTfidfVectorizer:
    """Lightweight TF-IDF (1-2 gram) fallback when scikit-learn DLLs are blocked."""

    def __init__(self, ngram_range: tuple[int, int] = (1, 2), stop_words: str | None = "english") -> None:
        self.ngram_range = ngram_range
        self.stop_words = _STOP_WORDS if stop_words == "english" else frozenset()
        self.vocab: dict[str, int] = {}
        self.idf: np.ndarray = np.array([])

    def _tokenize(self, text: str) -> list[str]:
        words = [w for w in re.findall(r"[a-z0-9+#]+", text.lower()) if w not in self.stop_words]
        tokens: list[str] = []
        min_n, max_n = self.ngram_range
        for n in range(min_n, max_n + 1):
            for i in range(len(words) - n + 1):
                tokens.append(" ".join(words[i : i + n]))
        return tokens

    def fit_transform(self, documents: Any) -> np.ndarray:
        docs = [self._tokenize(str(d)) for d in documents]
        df_counts: Counter[str] = Counter()
        for toks in docs:
            df_counts.update(set(toks))
        sorted_terms = sorted(df_counts.keys())
        self.vocab = {term: idx for idx, term in enumerate(sorted_terms)}
        n_docs = len(docs)
        self.idf = np.array(
            [math.log((1 + n_docs) / (1 + df_counts[t])) + 1.0 for t in sorted_terms],
            dtype=float,
        )
        return self.transform(documents)

    def transform(self, documents: Any) -> np.ndarray:
        matrix = np.zeros((len(documents), len(self.vocab)), dtype=float)
        for row_idx, doc in enumerate(documents):
            counts = Counter(self._tokenize(str(doc)))
            for term, freq in counts.items():
                col_idx = self.vocab.get(term)
                if col_idx is not None:
                    matrix[row_idx, col_idx] = freq * self.idf[col_idx]
            norm = np.linalg.norm(matrix[row_idx])
            if norm > 0:
                matrix[row_idx] /= norm
        return matrix


def _numpy_cosine_similarity(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a_norm = np.linalg.norm(a, axis=1, keepdims=True)
    b_norm = np.linalg.norm(b, axis=1, keepdims=True)
    a_safe = np.divide(a, np.where(a_norm == 0, 1.0, a_norm))
    b_safe = np.divide(b, np.where(b_norm == 0, 1.0, b_norm))
    return a_safe @ b_safe.T


class _NumpyKMeans:
    """Lightweight K-Means clustering fallback using Lloyd's algorithm."""

    def __init__(self, n_clusters: int = 6, random_state: int = 42, n_init: int = 10) -> None:
        self.n_clusters = n_clusters
        self.random_state = random_state

    def fit_predict(self, matrix: Any) -> np.ndarray:
        x = matrix.toarray() if hasattr(matrix, "toarray") else np.asarray(matrix, dtype=float)
        rng = np.random.default_rng(self.random_state)
        indices = rng.choice(len(x), size=min(self.n_clusters, len(x)), replace=False)
        centroids = x[indices].copy()
        labels = np.zeros(len(x), dtype=int)
        for _ in range(30):
            dists = np.linalg.norm(x[:, None, :] - centroids[None, :, :], axis=2)
            new_labels = np.argmin(dists, axis=1)
            if np.array_equal(new_labels, labels):
                break
            labels = new_labels
            for k in range(len(centroids)):
                members = x[labels == k]
                if len(members) > 0:
                    centroids[k] = members.mean(axis=0)
        return labels


class _NumpyPCA:
    """Lightweight 2D PCA fallback via SVD."""

    def __init__(self, n_components: int = 2, random_state: int = 42) -> None:
        self.n_components = n_components

    def fit_transform(self, x: np.ndarray) -> np.ndarray:
        centered = x - x.mean(axis=0, keepdims=True)
        _, _, vt = np.linalg.svd(centered, full_matrices=False)
        return centered @ vt[: self.n_components].T


def _create_vectorizer() -> Any:
    if SKLEARN_AVAILABLE:
        return _SklearnTfidfVectorizer(ngram_range=(1, 2), stop_words="english")
    return _NumpyTfidfVectorizer(ngram_range=(1, 2), stop_words="english")


def _compute_cosine(user_vec: Any, matrix: Any) -> np.ndarray:
    if SKLEARN_AVAILABLE:
        return _sklearn_cosine_similarity(user_vec, matrix).flatten()
    return _numpy_cosine_similarity(user_vec, matrix).flatten()

EDUCATION_RANK: dict[str, int] = {
    "High School / Diploma": 1,
    "Diploma/Bootcamp": 1,
    "Bachelor's": 2,
    "Master's": 3,
    "PhD": 4,
    "PhD/Master's": 3,
}

EXPERIENCE_RANK: dict[str, int] = {
    "Entry Level": 1,
    "Mid Level": 2,
    "Senior Level": 3,
}

DEFAULT_DATASET_PATH = Path(__file__).resolve().parent / "career_dataset.csv"


def split_semicolon_field(value: Any) -> list[str]:
    """Split a semicolon-delimited cell into stripped non-empty items."""
    if pd.isna(value):
        return []
    return [item.strip() for item in str(value).split(";") if item.strip()]


def parse_freeform_tokens(raw_text: str) -> list[str]:
    """Parse comma- or semicolon-separated user input into unique clean tokens."""
    if not raw_text:
        return []
    normalized = raw_text.replace(";", ",").replace("\n", ",")
    seen: set[str] = set()
    tokens: list[str] = []
    for part in normalized.split(","):
        cleaned = part.strip()
        lowered = cleaned.lower()
        if cleaned and lowered not in seen:
            seen.add(lowered)
            tokens.append(cleaned)
    return tokens


@dataclass
class UserProfile:
    """Represents a student or candidate profile used for recommendations."""

    skills: list[str] = field(default_factory=list)
    interests: list[str] = field(default_factory=list)
    education: str = "Bachelor's"
    work_style: str = "Any"
    experience_level: str = "Any"
    min_salary_usd: int = 0
    strict_salary_filter: bool = False
    skills_weight: float = 0.50
    interests_weight: float = 0.30
    profile_fit_weight: float = 0.20


@dataclass
class CareerRecommendation:
    """Structured recommendation output with explainable score components."""

    career_id: str
    career_title: str
    domain: str
    description: str
    overall_score: float
    skill_score: float
    interest_score: float
    profile_fit_score: float
    matched_skills: list[str]
    missing_skills: list[str]
    matched_interests: list[str]
    min_education: str
    experience_level: str
    work_style: str
    avg_salary_usd: int
    demand_growth_pct: int
    remote_friendly: str
    recommended_certifications: list[str]
    learning_roadmap: list[str]
    cluster_id: int


def load_career_dataset(dataset_path: Path | str = DEFAULT_DATASET_PATH) -> pd.DataFrame:
    """Load and validate the career dataset CSV."""
    path = Path(dataset_path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset file not found at: {path}")

    df = pd.read_csv(path)
    required_columns = {
        "career_id",
        "career_title",
        "domain",
        "required_skills",
        "preferred_interests",
        "min_education",
        "experience_level",
        "work_style",
        "avg_salary_usd",
        "demand_growth_pct",
        "remote_friendly",
        "recommended_certifications",
        "learning_roadmap",
        "description",
    }
    missing = required_columns - set(df.columns)
    if missing:
        raise ValueError(f"Dataset is missing required columns: {sorted(missing)}")

    df["skills_list"] = df["required_skills"].apply(split_semicolon_field)
    df["interests_list"] = df["preferred_interests"].apply(split_semicolon_field)
    df["certifications_list"] = df["recommended_certifications"].apply(split_semicolon_field)
    df["roadmap_list"] = df["learning_roadmap"].apply(
        lambda val: [step.strip() for step in str(val).split("|") if step.strip()]
        if not pd.isna(val)
        else []
    )
    return df


class CareerRecommenderEngine:
    """Hybrid AI Career Recommendation Engine powered by TF-IDF, Cosine Similarity, and K-Means."""

    def __init__(self, df: pd.DataFrame, n_clusters: int = 6) -> None:
        self.df = df.copy()
        self.n_clusters = min(n_clusters, len(self.df))

        # Build text corpora for semantic matching
        self.df["skills_corpus"] = self.df.apply(
            lambda row: f"{' '.join(row['skills_list'])} {row['career_title']} {row['description']}",
            axis=1,
        )
        self.df["interests_corpus"] = self.df.apply(
            lambda row: f"{' '.join(row['interests_list'])} {row['domain']} {row['work_style']} {row['description']}",
            axis=1,
        )
        self.df["combined_corpus"] = (
            self.df["skills_corpus"] + " " + self.df["interests_corpus"]
        )

        self.skill_vectorizer = _create_vectorizer()
        self.interest_vectorizer = _create_vectorizer()
        self.cluster_vectorizer = _create_vectorizer()

        self.skill_matrix = self.skill_vectorizer.fit_transform(self.df["skills_corpus"])
        self.interest_matrix = self.interest_vectorizer.fit_transform(self.df["interests_corpus"])
        self.combined_matrix = self.cluster_vectorizer.fit_transform(self.df["combined_corpus"])

        kmeans_cls = _SklearnKMeans if SKLEARN_AVAILABLE else _NumpyKMeans
        self.kmeans = kmeans_cls(n_clusters=self.n_clusters, random_state=42, n_init=10)
        self.df["cluster_id"] = self.kmeans.fit_predict(self.combined_matrix)

        # 2D PCA projection for visual exploration of career clusters
        dense_vectors = (
            self.combined_matrix.toarray()
            if hasattr(self.combined_matrix, "toarray")
            else np.asarray(self.combined_matrix)
        )
        if len(dense_vectors) >= 2:
            pca_cls = _SklearnPCA if SKLEARN_AVAILABLE else _NumpyPCA
            pca = pca_cls(n_components=2, random_state=42)
            coords = pca.fit_transform(dense_vectors)
            self.df["pca_x"] = coords[:, 0]
            self.df["pca_y"] = coords[:, 1]
        else:
            self.df["pca_x"] = 0.0
            self.df["pca_y"] = 0.0

    def get_vocabulary(self) -> dict[str, list[str]]:
        """Return sorted unique values for UI filters and selectors."""
        all_skills = sorted({s for skills in self.df["skills_list"] for s in skills})
        all_interests = sorted({i for ints in self.df["interests_list"] for i in ints})
        return {
            "skills": all_skills,
            "interests": all_interests,
            "domains": sorted(self.df["domain"].unique().tolist()),
            "work_styles": sorted(self.df["work_style"].unique().tolist()),
            "experience_levels": ["Entry Level", "Mid Level", "Senior Level"],
            "education_levels": ["High School / Diploma", "Bachelor's", "Master's", "PhD"],
        }

    def get_top_skill_counts(self, top_n: int = 15) -> pd.DataFrame:
        """Count the most frequently required skills across all career roles."""
        counter = Counter(skill for skills in self.df["skills_list"] for skill in skills)
        top_items = counter.most_common(top_n)
        return pd.DataFrame(top_items, columns=["Skill", "Career Count"])

    @staticmethod
    def _token_overlap(user_items: list[str], target_items: list[str]) -> tuple[list[str], list[str], float]:
        """Match user tokens against target tokens using case-insensitive exact and substring matching."""
        user_lower = [u.strip().lower() for u in user_items if u.strip()]
        if not target_items:
            return [], [], 0.0
        if not user_lower:
            return [], list(target_items), 0.0

        matched: list[str] = []
        missing: list[str] = []
        for target in target_items:
            t_low = target.lower()
            is_match = any(
                u == t_low or (len(u) >= 3 and (u in t_low or t_low in u))
                for u in user_lower
            )
            if is_match:
                matched.append(target)
            else:
                missing.append(target)

        ratio = len(matched) / len(target_items)
        return matched, missing, ratio

    @staticmethod
    def _compute_profile_fit(profile: UserProfile, row: pd.Series) -> float:
        """Compute eligibility and preference alignment score (0-100)."""
        user_edu = EDUCATION_RANK.get(profile.education, 2)
        req_edu = EDUCATION_RANK.get(str(row["min_education"]), 2)
        if user_edu >= req_edu:
            edu_score = 100.0
        elif req_edu - user_edu == 1:
            edu_score = 65.0
        else:
            edu_score = 35.0

        if profile.work_style == "Any" or profile.work_style == row["work_style"]:
            style_score = 100.0
        else:
            style_score = 50.0

        if profile.experience_level == "Any":
            exp_score = 100.0
        else:
            user_exp = EXPERIENCE_RANK.get(profile.experience_level, 1)
            role_exp = EXPERIENCE_RANK.get(str(row["experience_level"]), 2)
            diff = abs(user_exp - role_exp)
            exp_score = 100.0 if diff == 0 else (72.0 if diff == 1 else 45.0)

        salary_score = 100.0
        if profile.min_salary_usd > 0 and row["avg_salary_usd"] < profile.min_salary_usd:
            salary_score = max(30.0, 100.0 * (row["avg_salary_usd"] / profile.min_salary_usd))

        return round(0.35 * edu_score + 0.30 * style_score + 0.20 * exp_score + 0.15 * salary_score, 1)

    def recommend(
        self,
        profile: UserProfile,
        top_k: int = 5,
        domain_filter: str = "All",
    ) -> list[CareerRecommendation]:
        """Rank careers for the given user profile and return top_k recommendations."""
        candidates = self.df
        candidate_indices = candidates.index.tolist()

        if domain_filter != "All":
            candidates = candidates[candidates["domain"] == domain_filter]
        if profile.strict_salary_filter and profile.min_salary_usd > 0:
            candidates = candidates[candidates["avg_salary_usd"] >= profile.min_salary_usd]

        if candidates.empty:
            return []

        candidate_indices = candidates.index.tolist()

        # Normalize weights safely
        total_w = profile.skills_weight + profile.interests_weight + profile.profile_fit_weight
        if total_w <= 0:
            w_skill, w_interest, w_fit = 0.50, 0.30, 0.20
        else:
            w_skill = profile.skills_weight / total_w
            w_interest = profile.interests_weight / total_w
            w_fit = profile.profile_fit_weight / total_w

        # TF-IDF cosine similarities
        skills_text = " ".join(profile.skills).strip()
        if skills_text:
            user_skill_vec = self.skill_vectorizer.transform([skills_text])
            skill_cosines = _compute_cosine(user_skill_vec, self.skill_matrix)
        else:
            skill_cosines = np.zeros(len(self.df))

        interests_text = " ".join(profile.interests).strip()
        if interests_text:
            user_interest_vec = self.interest_vectorizer.transform([interests_text])
            interest_cosines = _compute_cosine(user_interest_vec, self.interest_matrix)
        else:
            interest_cosines = np.zeros(len(self.df))

        recommendations: list[CareerRecommendation] = []
        for idx in candidate_indices:
            row = self.df.loc[idx]
            matched_skills, missing_skills, exact_skill_ratio = self._token_overlap(
                profile.skills, row["skills_list"]
            )
            matched_interests, _, exact_interest_ratio = self._token_overlap(
                profile.interests, row["interests_list"]
            )

            # Blend exact coverage with TF-IDF semantic similarity for robust matching
            tfidf_skill_pct = float(min(100.0, skill_cosines[idx] * 165.0))
            skill_score = round(100.0 * (0.68 * exact_skill_ratio) + 0.32 * tfidf_skill_pct, 1)
            skill_score = min(100.0, skill_score)

            tfidf_interest_pct = float(min(100.0, interest_cosines[idx] * 170.0))
            interest_score = round(100.0 * (0.65 * exact_interest_ratio) + 0.35 * tfidf_interest_pct, 1)
            interest_score = min(100.0, interest_score)

            fit_score = self._compute_profile_fit(profile, row)

            overall = round(w_skill * skill_score + w_interest * interest_score + w_fit * fit_score, 1)

            recommendations.append(
                CareerRecommendation(
                    career_id=str(row["career_id"]),
                    career_title=str(row["career_title"]),
                    domain=str(row["domain"]),
                    description=str(row["description"]),
                    overall_score=overall,
                    skill_score=skill_score,
                    interest_score=interest_score,
                    profile_fit_score=fit_score,
                    matched_skills=matched_skills,
                    missing_skills=missing_skills,
                    matched_interests=matched_interests,
                    min_education=str(row["min_education"]),
                    experience_level=str(row["experience_level"]),
                    work_style=str(row["work_style"]),
                    avg_salary_usd=int(row["avg_salary_usd"]),
                    demand_growth_pct=int(row["demand_growth_pct"]),
                    remote_friendly=str(row["remote_friendly"]),
                    recommended_certifications=list(row["certifications_list"]),
                    learning_roadmap=list(row["roadmap_list"]),
                    cluster_id=int(row["cluster_id"]),
                )
            )

        recommendations.sort(key=lambda r: (r.overall_score, r.skill_score, r.demand_growth_pct), reverse=True)
        return recommendations[:top_k]

    def get_cluster_peers(self, career_id: str, limit: int = 4) -> pd.DataFrame:
        """Return related careers belonging to the same K-Means cluster."""
        match = self.df[self.df["career_id"] == career_id]
        if match.empty:
            return pd.DataFrame()
        cluster_id = int(match.iloc[0]["cluster_id"])
        peers = self.df[(self.df["cluster_id"] == cluster_id) & (self.df["career_id"] != career_id)]
        return peers[["career_id", "career_title", "domain", "avg_salary_usd", "demand_growth_pct"]].head(limit)
