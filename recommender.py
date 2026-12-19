"""Core AI-based career recommendation engine.

Provides:
- Dataset loading, validation, and phrase-preserving tokenization (keeps tokens
  such as ``C++``, ``C#``, ``.NET``, ``R``, ``AI``, and ``UI/UX`` intact).
- Automated data-quality auditing via leave-one-out peer skill coherence.
- Hybrid recommendation combining TF-IDF cosine similarity, supervised ML
  classification (Logistic Regression), and optional education alignment.
- Skill-gap analysis, peer-candidate retrieval, and cross-validation benchmarks.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple
import re

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import StratifiedKFold
from sklearn.naive_bayes import ComplementNB
from sklearn.pipeline import FeatureUnion
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestClassifier


REQUIRED_COLUMNS = (
    "CandidateID",
    "Name",
    "Age",
    "Education",
    "Skills",
    "Interests",
    "Recommended_Career",
    "Recommendation_Score",
)

# Normalize common abbreviations / variant spellings when matching skills.
SKILL_ALIASES: Dict[str, str] = {
    "ml": "machine learning",
    "dl": "deep learning",
    "nlp": "natural language processing",
    "ux/ui": "ui/ux",
    "ui design": "ui/ux",
    "ux": "ux design",
    "js": "javascript",
    "node": "node.js",
    "nodejs": "node.js",
    "photoshop": "adobe photoshop",
    "illustrator": "adobe illustrator",
    "data analytics": "data analysis",
    "analytics": "data analysis",
    "content": "content creation",
    "stats": "statistics",
    "statistical analysis": "statistics",
}

INTEREST_ALIASES: Dict[str, str] = {
    "ml": "machine learning",
    "data analytics": "analytics",
    "user experience": "design",
    "media": "digital media",
    "security": "cybersecurity",
    "software engineering": "software development",
    "web design": "web development",
}

EDUCATION_ORDER = {
    "high school": 0,
    "associate's": 1,
    "bachelor's": 2,
    "master's": 3,
    "phd": 4,
}


def parse_semicolon_list(value: object) -> List[str]:
    """Split a semicolon- (or comma-) separated cell into clean unique items."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return []
    raw = str(value).strip()
    if not raw:
        return []
    parts = re.split(r"[;|]", raw)
    seen = set()
    items: List[str] = []
    for part in parts:
        cleaned = part.strip()
        key = cleaned.lower()
        if cleaned and key not in seen:
            seen.add(key)
            items.append(cleaned)
    return items


def parse_user_list(values: Iterable[str], extra_text: str = "") -> List[str]:
    """Combine selected items with free-form comma/semicolon-separated entries."""
    combined: List[str] = []
    seen = set()
    for item in values:
        cleaned = str(item).strip()
        key = cleaned.lower()
        if cleaned and key not in seen:
            seen.add(key)
            combined.append(cleaned)
    if extra_text.strip():
        for part in re.split(r"[,;|\n]+", extra_text):
            cleaned = part.strip()
            key = cleaned.lower()
            if cleaned and key not in seen:
                seen.add(key)
                combined.append(cleaned)
    return combined


def normalize_phrase(phrase: str, aliases: Optional[Dict[str, str]] = None) -> str:
    """Lowercase and canonicalize a skill/interest phrase without stripping symbols."""
    cleaned = re.sub(r"\s+", " ", phrase.strip().lower())
    if aliases and cleaned in aliases:
        return aliases[cleaned]
    return cleaned


def _phrase_tokenizer(text: str) -> List[str]:
    """Tokenize semicolon-delimited tagged phrases AND meaningful word subtokens.

    Preserves technical names like ``C++``, ``C#``, ``.NET``, ``R``, ``AI``,
    and ``UI/UX`` that scikit-learn's default regex drops.
    """
    tokens: List[str] = []
    for chunk in text.split(";"):
        phrase = chunk.strip()
        if not phrase:
            continue
        # Keep the full phrase as a strong feature.
        tokens.append(f"p::{phrase}")
        # Add subtokens for partial overlap (e.g., "ux design" <-> "ui/ux").
        for word in re.split(r"[\s/]+", phrase):
            w = word.strip(" ,.")
            if w:
                tokens.append(f"w::{w}")
    return tokens


def load_dataset(source: Path | str | object) -> pd.DataFrame:
    """Load and validate the career recommendation CSV dataset."""
    df = pd.read_csv(source)
    df.columns = [c.strip() for c in df.columns]

    missing = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(f"Dataset is missing required columns: {', '.join(missing)}")

    df = df.copy()
    df["CandidateID"] = pd.to_numeric(df["CandidateID"], errors="coerce").fillna(
        pd.Series(range(1, len(df) + 1), index=df.index)
    ).astype(int)
    df["Name"] = df["Name"].fillna("Unknown").astype(str).str.strip()
    df["Age"] = pd.to_numeric(df["Age"], errors="coerce").fillna(0).astype(int)
    df["Education"] = df["Education"].fillna("Bachelor's").astype(str).str.strip()
    df["Skills"] = df["Skills"].fillna("").astype(str).str.strip()
    df["Interests"] = df["Interests"].fillna("").astype(str).str.strip()
    df["Recommended_Career"] = (
        df["Recommended_Career"].fillna("").astype(str).str.strip()
    )
    df["Recommendation_Score"] = pd.to_numeric(
        df["Recommendation_Score"], errors="coerce"
    ).fillna(0.85)

    # Drop rows with no target career.
    df = df[df["Recommended_Career"] != ""].reset_index(drop=True)
    return df


DEFAULT_COHERENCE_THRESHOLD = 0.15


def compute_coherence_scores(df: pd.DataFrame) -> pd.Series:
    """Compute single-pass, skills-gated peer Jaccard coherence per candidate.

    For each candidate, measures the mean similarity to all other candidates
    assigned the same ``Recommended_Career``:

        pair_sim = skill_jaccard * (0.65 + 0.35 * interest_jaccard)

    Gating by ``skill_jaccard`` prevents shuffled rows with zero skill overlap
    from passing on generic interest matches alone, while averaging over all
    peers prevents small groups of duplicated noisy rows from validating each
    other. Unique-career rows (no peers) default to 1.0.
    """
    skill_sets = [
        {normalize_phrase(s, SKILL_ALIASES) for s in parse_semicolon_list(v)}
        for v in df["Skills"]
    ]
    interest_sets = [
        {normalize_phrase(i, INTEREST_ALIASES) for i in parse_semicolon_list(v)}
        for v in df["Interests"]
    ]
    careers = df["Recommended_Career"].tolist()

    career_indices: Dict[str, List[int]] = {}
    for idx, c in enumerate(careers):
        career_indices.setdefault(c, []).append(idx)

    scores: List[float] = []
    for i, c in enumerate(careers):
        peers = [j for j in career_indices[c] if j != i]
        if not peers:
            scores.append(1.0)
            continue

        s_i = skill_sets[i]
        int_i = interest_sets[i]
        sims: List[float] = []
        for j in peers:
            s_j = skill_sets[j]
            s_union = len(s_i | s_j)
            s_jac = len(s_i & s_j) / s_union if s_union else 0.0

            int_j = interest_sets[j]
            i_union = len(int_i | int_j)
            i_jac = len(int_i & int_j) / i_union if i_union else 0.0

            sims.append(s_jac * (0.65 + 0.35 * i_jac))

        scores.append(round(sum(sims) / len(sims), 4))

    return pd.Series(scores, index=df.index, name="Coherence_Score")


def audit_dataset(
    df: pd.DataFrame, threshold: float = DEFAULT_COHERENCE_THRESHOLD
) -> Dict[str, object]:
    """Return data-quality summary metrics and an annotated copy of ``df``."""
    annotated = df.copy()
    annotated["Coherence_Score"] = compute_coherence_scores(annotated)
    annotated["Is_Coherent"] = annotated["Coherence_Score"] >= threshold
    total = len(annotated)
    coherent_count = int(annotated["Is_Coherent"].sum())

    all_careers = set(df["Recommended_Career"].unique())
    coherent_careers = set(
        annotated.loc[annotated["Is_Coherent"], "Recommended_Career"].unique()
    )

    return {
        "annotated_df": annotated,
        "total_rows": total,
        "coherent_rows": coherent_count,
        "flagged_rows": total - coherent_count,
        "coherent_pct": round(100.0 * coherent_count / total, 1) if total else 0.0,
        "avg_coherence": round(float(annotated["Coherence_Score"].mean()), 3),
        "total_careers": len(all_careers),
        "coherent_careers": len(coherent_careers),
        "missing_careers": sorted(all_careers - coherent_careers),
    }


def extract_vocab(df: pd.DataFrame) -> Tuple[List[str], List[str], List[str]]:
    """Return sorted unique skills, interests, and education levels."""
    skills = Counter()
    interests = Counter()
    for val in df["Skills"]:
        for s in parse_semicolon_list(val):
            skills[s] += 1
    for val in df["Interests"]:
        for i in parse_semicolon_list(val):
            interests[i] += 1

    edu_levels = sorted(
        df["Education"].dropna().unique().tolist(),
        key=lambda x: (EDUCATION_ORDER.get(x.lower(), 99), x),
    )
    sorted_skills = sorted(skills.keys(), key=lambda x: (-skills[x], x.lower()))
    sorted_interests = sorted(interests.keys(), key=lambda x: (-interests[x], x.lower()))
    return sorted_skills, sorted_interests, edu_levels


@dataclass
class CareerRecommendation:
    """Single ranked career recommendation with explanation details."""

    career: str
    final_score: float
    content_score: float
    ml_score: float
    education_score: float
    matching_skills: List[str] = field(default_factory=list)
    missing_skills: List[str] = field(default_factory=list)
    matching_interests: List[str] = field(default_factory=list)
    typical_education: List[str] = field(default_factory=list)
    avg_dataset_score: float = 0.0
    sample_count: int = 0
    explanation: str = ""
    top_peers: List[Dict[str, object]] = field(default_factory=list)


class CareerRecommender:
    """Hybrid AI Career Recommendation Engine.

    Combines:
    1. Content-Based Similarity: TF-IDF cosine similarity against each career's
       score-weighted prototype profile (skills weighted higher than interests).
    2. Supervised ML Classifier: Logistic Regression predicting class
       probabilities over the combined skills + interests + education features.
    3. Education Alignment: Mild boost when candidate education matches or
       exceeds the typical degree level observed for that career.
    """

    def __init__(self, df: pd.DataFrame):
        if df.empty:
            raise ValueError("Cannot train CareerRecommender on an empty dataset.")
        self.df = df.reset_index(drop=True).copy()
        self.careers: List[str] = sorted(self.df["Recommended_Career"].unique().tolist())

        # Pre-compute normalized text columns for vectorized fitting.
        self.df["_skills_norm"] = self.df["Skills"].apply(self._build_skills_doc)
        self.df["_interests_norm"] = self.df["Interests"].apply(self._build_interests_doc)
        self.df["_combined_doc"] = self.df.apply(
            lambda r: self._build_combined_doc(
                r["_skills_norm"], r["_interests_norm"]
            ),
            axis=1,
        )

        # Phrase-preserving TF-IDF vectorizer (separate weights applied in doc string).
        self.vectorizer = TfidfVectorizer(
            tokenizer=_phrase_tokenizer,
            token_pattern=None,
            lowercase=False,
            sublinear_tf=True,
        )
        self.row_tfidf = self.vectorizer.fit_transform(self.df["_combined_doc"])

        # Build score-weighted prototype vector per career.
        self.career_prototypes: Dict[str, np.ndarray] = {}
        self.career_profiles: Dict[str, Dict[str, object]] = {}
        prototype_rows = []
        for career in self.careers:
            mask = self.df["Recommended_Career"] == career
            sub = self.df[mask]
            idxs = np.where(mask.to_numpy())[0]
            weights = sub["Recommendation_Score"].to_numpy(dtype=float)
            weights = np.clip(weights, 0.1, None)
            weights = weights / weights.sum()

            proto = np.asarray(self.row_tfidf[idxs].T.dot(weights)).ravel()
            norm = np.linalg.norm(proto)
            if norm > 0:
                proto = proto / norm
            self.career_prototypes[career] = proto
            prototype_rows.append(proto)

            skill_counter: Counter = Counter()
            skill_display: Dict[str, str] = {}
            interest_counter: Counter = Counter()
            interest_display: Dict[str, str] = {}
            edu_counter: Counter = Counter()

            for _, row in sub.iterrows():
                for s in parse_semicolon_list(row["Skills"]):
                    key = normalize_phrase(s, SKILL_ALIASES)
                    skill_counter[key] += 1
                    skill_display.setdefault(key, s)
                for it in parse_semicolon_list(row["Interests"]):
                    key = normalize_phrase(it, INTEREST_ALIASES)
                    interest_counter[key] += 1
                    interest_display.setdefault(key, it)
                edu_counter[row["Education"]] += 1

            self.career_profiles[career] = {
                "skill_counter": skill_counter,
                "skill_display": skill_display,
                "interest_counter": interest_counter,
                "interest_display": interest_display,
                "edu_counter": edu_counter,
                "typical_education": [e for e, _ in edu_counter.most_common()],
                "avg_score": float(sub["Recommendation_Score"].mean()),
                "sample_count": int(len(sub)),
                "indices": idxs,
            }

        self.prototype_matrix = np.vstack(prototype_rows)

        # Fit supervised ML classifier (TF-IDF + One-Hot Education).
        self.edu_encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=True)
        edu_encoded = self.edu_encoder.fit_transform(self.df[["Education"]])
        from scipy.sparse import hstack

        self.ml_features = hstack([self.row_tfidf, edu_encoded * 0.35])
        self.classifier = LogisticRegression(
            C=4.0,
            max_iter=1000,
            random_state=42,
        )
        self.has_ml = len(self.careers) >= 2
        if self.has_ml:
            self.classifier.fit(self.ml_features, self.df["Recommended_Career"])
            self.ml_classes = list(self.classifier.classes_)
        else:
            self.ml_classes = self.careers

    @staticmethod
    def _build_skills_doc(skills_text: str) -> str:
        items = [
            normalize_phrase(s, SKILL_ALIASES)
            for s in parse_semicolon_list(skills_text)
        ]
        return ";".join(items)

    @staticmethod
    def _build_interests_doc(interests_text: str) -> str:
        items = [
            normalize_phrase(i, INTEREST_ALIASES)
            for i in parse_semicolon_list(interests_text)
        ]
        return ";".join(items)

    @staticmethod
    def _build_combined_doc(skills_doc: str, interests_doc: str) -> str:
        # Repeat skills twice so technical skills carry ~2x the weight of interests.
        parts = []
        if skills_doc:
            parts.extend([skills_doc, skills_doc])
        if interests_doc:
            parts.append(interests_doc)
        return ";".join(parts)

    def _education_fit_score(self, user_edu: str, career: str) -> float:
        profile = self.career_profiles[career]
        edu_counter: Counter = profile["edu_counter"]  # type: ignore[assignment]
        total = sum(edu_counter.values())
        if total == 0:
            return 0.5
        if edu_counter.get(user_edu, 0) > 0:
            # Direct match in dataset for this career.
            return 0.8 + 0.2 * (edu_counter[user_edu] / total)

        user_rank = EDUCATION_ORDER.get(user_edu.lower(), 2)
        min_rank = min(
            (EDUCATION_ORDER.get(e.lower(), 2) for e in edu_counter.keys()),
            default=2,
        )
        if user_rank >= min_rank:
            return 0.72
        return 0.35

    def recommend(
        self,
        skills: Sequence[str],
        interests: Sequence[str],
        education: str = "Bachelor's",
        age: Optional[int] = None,
        top_k: int = 5,
        mode: str = "Hybrid AI",
        content_weight: float = 0.65,
        education_weight: float = 0.10,
    ) -> List[CareerRecommendation]:
        """Rank careers for the given user profile."""
        user_skills_norm = [
            normalize_phrase(s, SKILL_ALIASES) for s in skills if s.strip()
        ]
        user_interests_norm = [
            normalize_phrase(i, INTEREST_ALIASES) for i in interests if i.strip()
        ]

        if not user_skills_norm and not user_interests_norm:
            return []

        skills_doc = ";".join(user_skills_norm)
        interests_doc = ";".join(user_interests_norm)
        combined_doc = self._build_combined_doc(skills_doc, interests_doc)

        user_tfidf = self.vectorizer.transform([combined_doc])

        # 1. Content-Based Similarity against career prototypes.
        content_sims = cosine_similarity(user_tfidf, self.prototype_matrix).ravel()
        # Combine with max peer similarity so rare/specific matches shine too.
        row_sims = cosine_similarity(user_tfidf, self.row_tfidf).ravel()
        max_peer_sims = np.zeros(len(self.careers), dtype=float)
        for idx, career in enumerate(self.careers):
            peer_idxs = self.career_profiles[career]["indices"]
            max_peer_sims[idx] = float(np.max(row_sims[peer_idxs]))
        raw_content = 0.65 * content_sims + 0.35 * max_peer_sims

        # 2. Supervised ML Probability.
        ml_scores = np.zeros(len(self.careers), dtype=float)
        if self.has_ml:
            from scipy.sparse import hstack

            edu_df = pd.DataFrame({"Education": [education]})
            edu_enc = self.edu_encoder.transform(edu_df)
            user_ml_vec = hstack([user_tfidf, edu_enc * 0.35])
            probs = self.classifier.predict_proba(user_ml_vec).ravel()
            prob_map = dict(zip(self.ml_classes, probs))
            for idx, career in enumerate(self.careers):
                ml_scores[idx] = float(prob_map.get(career, 0.0))

        # Relative scaling of ML probability so top class is intuitive alongside cosine sim.
        ml_max = float(ml_scores.max()) if ml_scores.size else 0.0
        ml_display = (ml_scores / ml_max) if ml_max > 0 else ml_scores

        # 3. Education Alignment.
        edu_scores = np.array(
            [self._education_fit_score(education, c) for c in self.careers],
            dtype=float,
        )

        # Blend according to selected mode.
        if mode == "Content-Based (TF-IDF Cosine)":
            w_content, w_ml = 1.0 - education_weight, 0.0
        elif mode == "ML Classifier (Logistic Regression)":
            w_content, w_ml = 0.0, 1.0 - education_weight
        else:
            remaining = max(0.0, 1.0 - education_weight)
            w_content = remaining * content_weight
            w_ml = remaining * (1.0 - content_weight)

        final_scores = (
            w_content * raw_content
            + w_ml * ml_display
            + education_weight * edu_scores
        )

        ranked_indices = np.argsort(-final_scores)[:top_k]
        user_skill_set = set(user_skills_norm)
        user_interest_set = set(user_interests_norm)

        results: List[CareerRecommendation] = []
        for idx in ranked_indices:
            career = self.careers[idx]
            profile = self.career_profiles[career]
            skill_counter: Counter = profile["skill_counter"]  # type: ignore[assignment]
            skill_display: Dict[str, str] = profile["skill_display"]  # type: ignore[assignment]
            interest_counter: Counter = profile["interest_counter"]  # type: ignore[assignment]
            interest_display: Dict[str, str] = profile["interest_display"]  # type: ignore[assignment]

            # Match and gap analysis against canonical skills for this career.
            ordered_skills = [k for k, _ in skill_counter.most_common()]
            matching_skills = [
                skill_display[k] for k in ordered_skills if k in user_skill_set
            ]
            missing_skills = [
                skill_display[k] for k in ordered_skills if k not in user_skill_set
            ][:6]
            matching_interests = [
                interest_display[k]
                for k, _ in interest_counter.most_common()
                if k in user_interest_set
            ]

            # Top matching peers in the dataset for this career.
            peer_idxs = profile["indices"]
            peer_order = sorted(
                peer_idxs, key=lambda r_i: float(row_sims[r_i]), reverse=True
            )[:3]
            top_peers = []
            for p_i in peer_order:
                r = self.df.iloc[p_i]
                top_peers.append(
                    {
                        "CandidateID": int(r["CandidateID"]),
                        "Name": str(r["Name"]),
                        "Education": str(r["Education"]),
                        "Age": int(r["Age"]),
                        "Skills": str(r["Skills"]).replace(";", ", "),
                        "Interests": str(r["Interests"]).replace(";", ", "),
                        "Score": float(r["Recommendation_Score"]),
                        "Similarity": round(float(row_sims[p_i]) * 100.0, 1),
                    }
                )

            explanation = self._build_explanation(
                career=career,
                matching_skills=matching_skills,
                missing_skills=missing_skills,
                matching_interests=matching_interests,
                education=education,
                typical_education=profile["typical_education"],  # type: ignore[arg-type]
                age=age,
            )

            results.append(
                CareerRecommendation(
                    career=career,
                    final_score=round(float(np.clip(final_scores[idx], 0.0, 1.0)) * 100.0, 1),
                    content_score=round(float(np.clip(raw_content[idx], 0.0, 1.0)) * 100.0, 1),
                    ml_score=round(float(np.clip(ml_display[idx], 0.0, 1.0)) * 100.0, 1),
                    education_score=round(float(edu_scores[idx]) * 100.0, 1),
                    matching_skills=matching_skills,
                    missing_skills=missing_skills,
                    matching_interests=matching_interests,
                    typical_education=list(profile["typical_education"]),  # type: ignore[arg-type]
                    avg_dataset_score=round(float(profile["avg_score"]), 2),
                    sample_count=int(profile["sample_count"]),
                    explanation=explanation,
                    top_peers=top_peers,
                )
            )
        return results

    @staticmethod
    def _build_explanation(
        career: str,
        matching_skills: List[str],
        missing_skills: List[str],
        matching_interests: List[str],
        education: str,
        typical_education: List[str],
        age: Optional[int],
    ) -> str:
        bits: List[str] = []
        if matching_skills:
            bits.append(f"Strong skill overlap in {', '.join(matching_skills[:4])}.")
        else:
            bits.append("Matched through broader semantic/interest similarity.")
        if matching_interests:
            bits.append(f"Aligns with your interest in {', '.join(matching_interests[:3])}.")
        if typical_education:
            if education in typical_education:
                bits.append(f"Your {education} degree fits typical {career} profiles.")
            else:
                bits.append(
                    f"Typical dataset profiles hold {', '.join(typical_education[:2])}."
                )
        if missing_skills:
            bits.append(f"Key next skill(s) to add: {', '.join(missing_skills[:3])}.")
        return " ".join(bits)


def benchmark_models(df: pd.DataFrame, max_splits: int = 3) -> pd.DataFrame:
    """Evaluate multiple ML classifiers with stratified cross-validation.

    Filters to classes with at least 2 examples so stratified CV is valid on
    small career datasets, and clearly reports how many classes/rows are tested.
    """
    counts = df["Recommended_Career"].value_counts()
    valid_careers = counts[counts >= 2].index
    eval_df = df[df["Recommended_Career"].isin(valid_careers)].reset_index(drop=True)
    if len(eval_df) < 6 or eval_df["Recommended_Career"].nunique() < 2:
        return pd.DataFrame(
            columns=[
                "Model",
                "CV Accuracy (%)",
                "Macro F1 (%)",
                "Folds",
                "Rows Evaluated",
                "Careers Evaluated",
            ]
        )

    min_class_count = int(eval_df["Recommended_Career"].value_counts().min())
    n_splits = max(2, min(max_splits, min_class_count))

    docs = [
        CareerRecommender._build_combined_doc(
            CareerRecommender._build_skills_doc(s),
            CareerRecommender._build_interests_doc(i),
        )
        for s, i in zip(eval_df["Skills"], eval_df["Interests"])
    ]
    y = eval_df["Recommended_Career"].to_numpy()
    edu_vals = eval_df[["Education"]]

    models = {
        "Logistic Regression": LogisticRegression(C=4.0, max_iter=1000, random_state=42),
        "Complement Naive Bayes": ComplementNB(alpha=0.5),
        "Random Forest": RandomForestClassifier(
            n_estimators=200, random_state=42, n_jobs=1
        ),
    }

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    records = []

    from scipy.sparse import hstack

    for name, clf in models.items():
        accs = []
        f1s = []
        for train_idx, test_idx in skf.split(docs, y):
            vec = TfidfVectorizer(
                tokenizer=_phrase_tokenizer,
                token_pattern=None,
                lowercase=False,
                sublinear_tf=True,
            )
            X_tr_txt = vec.fit_transform([docs[i] for i in train_idx])
            X_te_txt = vec.transform([docs[i] for i in test_idx])

            enc = OneHotEncoder(handle_unknown="ignore", sparse_output=True)
            X_tr_edu = enc.fit_transform(edu_vals.iloc[train_idx])
            X_te_edu = enc.transform(edu_vals.iloc[test_idx])

            X_tr = hstack([X_tr_txt, X_tr_edu * 0.35])
            X_te = hstack([X_te_txt, X_te_edu * 0.35])

            clf.fit(X_tr, y[train_idx])
            preds = clf.predict(X_te)
            accs.append(accuracy_score(y[test_idx], preds))
            f1s.append(f1_score(y[test_idx], preds, average="macro", zero_division=0))

        records.append(
            {
                "Model": name,
                "CV Accuracy (%)": round(float(np.mean(accs)) * 100.0, 1),
                "Macro F1 (%)": round(float(np.mean(f1s)) * 100.0, 1),
                "Folds": n_splits,
                "Rows Evaluated": int(len(eval_df)),
                "Careers Evaluated": int(eval_df["Recommended_Career"].nunique()),
            }
        )

    return pd.DataFrame(records).sort_values("CV Accuracy (%)", ascending=False).reset_index(drop=True)
