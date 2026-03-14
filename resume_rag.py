import os
import re
import uuid
from dataclasses import dataclass, asdict
from typing import List, Dict, Any, Optional, Tuple

import chromadb
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer
from pypdf import PdfReader


SECTION_HEADERS = [
    "summary",
    "professional summary",
    "profile",
    "experience",
    "work experience",
    "professional experience",
    "employment history",
    "projects",
    "skills",
    "technical skills",
    "education",
    "certifications",
    "achievements",
]


@dataclass
class ResumeChunk:
    id: str
    candidate_name: str
    resume_path: str
    section: str
    text: str
    skills: List[str]
    years_experience: Optional[float]
    education: Optional[str]


def load_text_from_file(path: str) -> str:
    ext = os.path.splitext(path)[1].lower()
    if ext == ".pdf":
        reader = PdfReader(path)
        return "\n".join(page.extract_text() or "" for page in reader.pages)
    elif ext in {".txt", ".md"}:
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            return f.read()
    else:
        raise ValueError(f"Unsupported file type for resume: {path}")


def heuristic_extract_name(text: str) -> str:
    # Assume first non-empty line that is not a header like "Resume" is the name
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        if len(line.split()) <= 5 and not line.lower().startswith("resume"):
            return line
    return "Unknown"


def heuristic_extract_skills(text: str) -> List[str]:
    """
    Heuristic skills extractor that supports both:
    - Inline formats: "Skills: Python, SQL, AWS"
    - Block formats:
        Skills:
        Python
        SQL
        AWS
    """
    skills: List[str] = []
    lines = text.splitlines()

    # Regex to detect the start of a skills section
    header_pattern = re.compile(r"^\s*(skills|technical skills)\s*:?\s*(.*)$", re.IGNORECASE)
    in_skills_block = False

    for raw_line in lines:
        line = raw_line.strip()

        # Detect the header line
        m = header_pattern.match(line)
        if m:
            in_skills_block = True
            tail = m.group(2)
            if tail:
                # Inline skills on the same line as the header
                parts = re.split(r"[,/|;]", tail)
                skills.extend(p.strip() for p in parts if p.strip())
            # Move to next line to possibly read block items
            continue

        if in_skills_block:
            # Stop the block if we hit an empty line or a likely new section header
            if not line:
                in_skills_block = False
                continue
            if line.endswith(":") and len(line.split()) <= 4:
                # Likely a new section like "Experience:", "Education:", etc.
                in_skills_block = False
                continue

            # Treat the whole line as one or more skills (comma / slash / pipe separated)
            parts = re.split(r"[,/|;]", line)
            skills.extend(p.strip() for p in parts if p.strip())

    # Deduplicate and normalize casing, but keep original text form where possible
    normalized = {}
    for s in skills:
        key = s.lower()
        if key and key not in normalized:
            normalized[key] = s.strip()
    return sorted(normalized.values())


def heuristic_extract_years_experience(text: str) -> Optional[float]:
    # Look for patterns like "X years of experience"
    pattern = re.compile(r"(\d+(\.\d+)?)\s*\+?\s*years? of experience", re.IGNORECASE)
    matches = pattern.findall(text)
    if not matches:
        return None
    nums = [float(m[0]) for m in matches]
    return max(nums) if nums else None


def heuristic_extract_education(text: str) -> Optional[str]:
    edu_pattern = re.compile(
        r"(Bachelor|Master|B\.Tech|M\.Tech|BSc|MSc|B\.Sc|M\.Sc|PhD|B\.E\.|M\.E\.)[^,\n]*",
        re.IGNORECASE,
    )
    m = edu_pattern.search(text)
    if m:
        return m.group(0).strip()
    return None


def split_into_sections(text: str) -> List[Tuple[str, str]]:
    """
    Split resume into sections based on common headers.
    Returns list of (section_name, section_text).
    """
    lines = text.splitlines()
    sections: List[Tuple[str, str]] = []
    current_header = "general"
    current_lines: List[str] = []

    header_pattern = re.compile(r"^\s*(.+?)\s*$")

    def flush_section():
        nonlocal current_header, current_lines
        if current_lines:
            sections.append((current_header, "\n".join(current_lines).strip()))
            current_lines = []

    for line in lines:
        candidate = line.strip()
        if not candidate:
            current_lines.append(line)
            continue

        m = header_pattern.match(line)
        header = m.group(1).strip() if m else candidate
        header_lower = header.lower().rstrip(":")
        if header_lower in SECTION_HEADERS:
            flush_section()
            current_header = header_lower
            continue

        current_lines.append(line)

    flush_section()
    return sections


def chunk_section_text(section_name: str, text: str, max_tokens: int = 256) -> List[str]:
    """
    Basic length-based chunking within a section.
    Uses number of words as a proxy for tokens.
    """
    words = text.split()
    if not words:
        return []

    chunks: List[str] = []
    current: List[str] = []
    for w in words:
        current.append(w)
        if len(current) >= max_tokens:
            chunks.append(" ".join(current))
            current = []
    if current:
        chunks.append(" ".join(current))
    return chunks


def extract_metadata(full_text: str) -> Dict[str, Any]:
    name = heuristic_extract_name(full_text)
    skills = heuristic_extract_skills(full_text)
    years = heuristic_extract_years_experience(full_text)
    edu = heuristic_extract_education(full_text)
    return {
        "candidate_name": name,
        "skills": skills,
        "years_experience": years,
        "education": edu,
    }


def build_chunks_for_resume(path: str) -> List[ResumeChunk]:
    text = load_text_from_file(path)
    meta = extract_metadata(text)
    sections = split_into_sections(text)

    chunks: List[ResumeChunk] = []
    for section_name, section_text in sections:
        for chunk_text in chunk_section_text(section_name, section_text):
            chunks.append(
                ResumeChunk(
                    id=str(uuid.uuid4()),
                    candidate_name=meta["candidate_name"],
                    resume_path=path,
                    section=section_name,
                    text=chunk_text,
                    skills=meta["skills"],
                    years_experience=meta["years_experience"],
                    education=meta["education"],
                )
            )
    # Fallback if no sections were detected
    if not chunks:
        chunks.append(
            ResumeChunk(
                id=str(uuid.uuid4()),
                candidate_name=meta["candidate_name"],
                resume_path=path,
                section="general",
                text=text,
                skills=meta["skills"],
                years_experience=meta["years_experience"],
                education=meta["education"],
            )
        )
    return chunks


def get_embedding_model(model_name: str = "sentence-transformers/all-MiniLM-L6-v2") -> SentenceTransformer:
    return SentenceTransformer(model_name)


def get_chroma_client(persist_directory: str = "chroma_store") -> chromadb.Client:
    return chromadb.Client(Settings(is_persistent=True, persist_directory=persist_directory))


def index_resumes(
    resumes_dir: str,
    persist_directory: str = "chroma_store",
    collection_name: str = "resumes",
    model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
) -> None:
    """
    Build / update a Chroma collection from resumes in a directory.
    Supported formats: .pdf, .txt
    """
    model = get_embedding_model(model_name)
    client = get_chroma_client(persist_directory)
    collection = client.get_or_create_collection(collection_name)

    resume_paths: List[str] = []
    for root, _, files in os.walk(resumes_dir):
        for fname in files:
            if os.path.splitext(fname)[1].lower() in {".pdf", ".txt"}:
                resume_paths.append(os.path.join(root, fname))

    all_chunks: List[ResumeChunk] = []
    for path in resume_paths:
        try:
            chunks = build_chunks_for_resume(path)
            all_chunks.extend(chunks)
        except Exception as e:
            print(f"Failed to process {path}: {e}")

    if not all_chunks:
        print("No chunks generated; nothing to index.")
        return

    # Embed in batches to avoid memory issues
    batch_size = 64
    for i in range(0, len(all_chunks), batch_size):
        batch = all_chunks[i : i + batch_size]
        texts = [c.text for c in batch]
        embeddings = model.encode(texts, show_progress_bar=False, convert_to_numpy=True)

        # Chroma metadata must use simple JSON-serializable scalar types.
        # To be safe across versions, store everything as strings.
        metadatas = []
        for c in batch:
            skills_str = ", ".join(c.skills) if isinstance(c.skills, list) else ""
            meta: Dict[str, Any] = {
                "candidate_name": str(c.candidate_name),
                "resume_path": str(c.resume_path),
                "section": str(c.section),
            }
            if skills_str:
                meta["skills"] = skills_str
            if c.years_experience is not None:
                meta["years_experience"] = str(c.years_experience)
            if c.education is not None:
                meta["education"] = str(c.education)
            metadatas.append(meta)

        collection.add(
            ids=[c.id for c in batch],
            documents=texts,
            embeddings=embeddings.tolist(),
            metadatas=metadatas,
        )

    print(f"Indexed {len(all_chunks)} chunks from {len(resume_paths)} resumes into collection '{collection_name}'.")


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Build a RAG index over resumes.")
    parser.add_argument("--resumes_dir", type=str, required=True, help="Path to directory containing resumes.")
    parser.add_argument(
        "--persist_directory",
        type=str,
        default="chroma_store",
        help="Directory where ChromaDB will persist the index.",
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
    index_resumes(
        resumes_dir=args.resumes_dir,
        persist_directory=args.persist_directory,
        collection_name=args.collection_name,
        model_name=args.model_name,
    )


if __name__ == "__main__":
    main()

