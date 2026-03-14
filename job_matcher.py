import collections
import json
from typing import List, Dict, Any, Optional, Tuple

import chromadb
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer


def get_embedding_model(model_name: str = "sentence-transformers/all-MiniLM-L6-v2") -> SentenceTransformer:
    return SentenceTransformer(model_name)


def get_chroma_client(persist_directory: str = "chroma_store") -> chromadb.Client:
    return chromadb.Client(Settings(is_persistent=True, persist_directory=persist_directory))


def normalize_skill(s: str) -> str:
    return s.strip().lower()


def extract_keywords_from_jd(job_description: str, critical_skills: Optional[List[str]] = None) -> List[str]:
    """
    Very simple keyword extractor for JD.
    You can replace this with a better NLP-based extractor later.
    """
    base = set()
    if critical_skills:
        base.update(normalize_skill(s) for s in critical_skills)
    # Fallback: treat capitalized tokens as potential skills (e.g., Python, Django)
    for token in job_description.split():
        token_clean = "".join(ch for ch in token if ch.isalnum() or ch in {"+", "#"})
        if len(token_clean) > 1 and token_clean[0].isupper():
            base.add(normalize_skill(token_clean))
    return sorted(base)


def aggregate_results_by_candidate(
    ids: List[str],
    distances: List[float],
    documents: List[str],
    metadatas: List[Dict[str, Any]],
) -> Dict[str, Dict[str, Any]]:
    """
    Aggregate chunk-level results into candidate-level scores.
    """
    agg: Dict[str, Dict[str, Any]] = {}
    for idx, (cid, dist, doc, meta) in enumerate(zip(ids, distances, documents, metadatas)):
        candidate_name = meta.get("candidate_name", "Unknown")
        resume_path = meta.get("resume_path", "")
        key = f"{candidate_name}::{resume_path}"
        score = 1.0 - dist  # Chroma returns distance; convert to similarity-like score

        if key not in agg:
            raw_skills = meta.get("skills")
            if isinstance(raw_skills, str):
                skills_list = [s.strip() for s in raw_skills.split(",") if s.strip()]
            else:
                skills_list = raw_skills or []
            agg[key] = {
                "candidate_name": candidate_name,
                "resume_path": resume_path,
                "scores": [],
                "chunks": [],
                "skills": skills_list,
                "years_experience": meta.get("years_experience"),
                "education": meta.get("education"),
            }
        agg[key]["scores"].append(score)
        agg[key]["chunks"].append(
            {
                "section": meta.get("section", "general"),
                "text": doc,
                "score": score,
            }
        )
    return agg


def compute_candidate_score(
    base_score: float,
    matched_critical_skills: List[str],
    total_critical_skills: int,
    years_experience: Optional[float],
    min_years_required: Optional[float],
) -> float:
    """
    Combine semantic score with keyword and experience constraints into 0-100.
    """
    # Normalize base_score from [0,1] to [0, 80]
    semantic_component = max(0.0, min(base_score, 1.0)) * 80.0

    # Critical skills component: up to 15 points
    if total_critical_skills > 0:
        skills_ratio = len(matched_critical_skills) / total_critical_skills
    else:
        skills_ratio = 0.0
    skills_component = skills_ratio * 15.0

    # Experience alignment: up to 5 points
    exp_component = 0.0
    if min_years_required is not None and years_experience is not None:
        if years_experience >= min_years_required:
            exp_component = 5.0
        else:
            # Penalize if under requirement
            shortfall_ratio = max(0.0, (min_years_required - years_experience) / max(min_years_required, 1.0))
            exp_component = max(0.0, 5.0 * (1.0 - shortfall_ratio))

    return round(semantic_component + skills_component + exp_component, 2)


def match_job_description(
    job_description: str,
    top_k: int = 10,
    persist_directory: str = "chroma_store",
    collection_name: str = "resumes",
    model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
    critical_skills: Optional[List[str]] = None,
    min_years_experience: Optional[float] = None,
) -> Dict[str, Any]:
    """
    Perform semantic + keyword-based hybrid search to find top matching resumes.
    """
    model = get_embedding_model(model_name)
    client = get_chroma_client(persist_directory)
    collection = client.get_collection(collection_name)

    jd_embedding = model.encode(job_description, convert_to_numpy=True)
    # Retrieve more than top_k at chunk level, then aggregate
    raw_top_k = max(top_k * 5, 50)
    res = collection.query(
        query_embeddings=[jd_embedding.tolist()],
        n_results=raw_top_k,
        include=["distances", "documents", "metadatas"],
    )

    ids = res["ids"][0]
    distances = res["distances"][0]
    documents = res["documents"][0]
    metadatas = res["metadatas"][0]

    candidate_map = aggregate_results_by_candidate(ids, distances, documents, metadatas)

    critical_skills_norm = [normalize_skill(s) for s in (critical_skills or [])]

    scored_candidates: List[Tuple[float, Dict[str, Any]]] = []
    for _, info in candidate_map.items():
        base_score = sum(info["scores"]) / max(len(info["scores"]), 1)

        candidate_skills_norm = [normalize_skill(s) for s in (info.get("skills") or [])]
        matched_critical = sorted(
            {s for s in candidate_skills_norm if s in critical_skills_norm}
        ) if critical_skills_norm else []

        total_critical = len(critical_skills_norm)
        score_0_100 = compute_candidate_score(
            base_score=base_score,
            matched_critical_skills=matched_critical,
            total_critical_skills=total_critical,
            years_experience=info.get("years_experience"),
            min_years_required=min_years_experience,
        )

        # Filter hard constraints: must have all critical skills and min years, if specified
        if critical_skills_norm and len(matched_critical) < total_critical:
            continue
        if (
            min_years_experience is not None
            and info.get("years_experience") is not None
            and info["years_experience"] < min_years_experience
        ):
            continue

        # Reasoning: top chunks + skill / experience rationale
        top_chunks = sorted(info["chunks"], key=lambda c: c["score"], reverse=True)[:3]
        relevant_excerpts = [c["text"] for c in top_chunks]
        matched_skills_human = [s for s in (info.get("skills") or []) if normalize_skill(s) in matched_critical]

        reasoning_parts = []
        if matched_skills_human:
            reasoning_parts.append(f"Matches critical skills: {', '.join(matched_skills_human)}.")
        if info.get("years_experience") is not None:
            reasoning_parts.append(f"Has {info['years_experience']} years of experience.")
        if not reasoning_parts:
            reasoning_parts.append("High semantic similarity between job description and resume content.")

        scored_candidates.append(
            (
                score_0_100,
                {
                    "candidate_name": info["candidate_name"],
                    "resume_path": info["resume_path"],
                    "match_score": score_0_100,
                    "matched_skills": matched_skills_human,
                    "relevant_excerpts": relevant_excerpts,
                    "reasoning": " ".join(reasoning_parts),
                },
            )
        )

    scored_candidates.sort(key=lambda x: x[0], reverse=True)
    top_matches = [c for _, c in scored_candidates[:top_k]]

    return {
        "job_description": job_description,
        "top_matches": top_matches,
    }


def main():
    import argparse
    import sys

    parser = argparse.ArgumentParser(description="Match job descriptions to resumes using a RAG pipeline.")
    parser.add_argument("--job_description_file", type=str, help="Path to a text file containing the job description.")
    parser.add_argument("--job_description", type=str, help="Job description provided directly as a string.")
    parser.add_argument("--top_k", type=int, default=10, help="Number of top candidates to return.")
    parser.add_argument(
        "--critical_skills",
        type=str,
        nargs="*",
        default=None,
        help='Critical skills (must-have). Example: --critical_skills "Python" "Machine Learning"',
    )
    parser.add_argument(
        "--min_years_experience",
        type=float,
        default=None,
        help='Minimum required years of experience (e.g., 5 for "5+ years Python").',
    )
    parser.add_argument(
        "--persist_directory",
        type=str,
        default="chroma_store",
        help="Directory where ChromaDB index is stored.",
    )
    parser.add_argument(
        "--collection_name",
        type=str,
        default="resumes",
        help="ChromaDB collection name for resumes.",
    )
    parser.add_argument(
        "--model_name",
        type=str,
        default="sentence-transformers/all-MiniLM-L6-v2",
        help="SentenceTransformer model name.",
    )

    args = parser.parse_args()

    if args.job_description:
        job_desc = args.job_description
    elif args.job_description_file:
        with open(args.job_description_file, "r", encoding="utf-8", errors="ignore") as f:
            job_desc = f.read()
    else:
        print("Error: Provide either --job_description or --job_description_file.", file=sys.stderr)
        sys.exit(1)

    result = match_job_description(
        job_description=job_desc,
        top_k=args.top_k,
        persist_directory=args.persist_directory,
        collection_name=args.collection_name,
        model_name=args.model_name,
        critical_skills=args.critical_skills,
        min_years_experience=args.min_years_experience,
    )

    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

