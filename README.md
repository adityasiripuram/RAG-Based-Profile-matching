### RAG-Based Resume–Job Matching

This project implements a Retrieval-Augmented Generation (RAG) style pipeline to match job descriptions to candidate resumes using semantic search, metadata extraction, and a simple scoring engine.

The system:

- Indexes resumes into a vector database (ChromaDB).
- Extracts metadata like name, skills, years of experience, and education.
- Embeds job descriptions and retrieves the most relevant resumes.
- Scores candidates on a 0–100 scale and provides human-readable reasoning.

---

### Project Structure

- `resume_rag.py`  
  Document processing pipeline for resumes:
  - Loads PDF / TXT resumes from `resumes/`
  - Splits documents into section-aware chunks (e.g., Skills, Experience, Education)
  - Extracts metadata (name, skills, years of experience, education)
  - Generates embeddings with a SentenceTransformers model
  - Stores vectors + metadata in a ChromaDB collection

- `job_matcher.py`  
  Job–resume matching engine:
  - Accepts a job description (string or file)
  - Embeds the job description
  - Retrieves top‑K similar resume chunks from ChromaDB
  - Aggregates chunk scores per candidate
  - Supports must‑have `critical_skills` and `min_years_experience`
  - Produces ranked matches with explanations

- `experiments.ipynb`  
  Jupyter notebook for:
  - Indexing resumes
  - Running matching experiments for multiple job descriptions
  - Evaluating retrieval with precision@K / recall@K
  - Measuring indexing and query latency
  - Summarizing results and observations

- `resumes/`  
  Synthetic dataset of 30+ diverse resumes in `.txt` format.

- `job_descriptions/`  
  5+ job descriptions in `.txt` format used for evaluation.

- `jd_ground_truth.csv`  
  Ground-truth mapping from job descriptions to expected best-match resumes, used for computing precision@10 and recall@10.

---

### Requirements

- Python 3.10+ (tested on Windows)
- Key libraries:
  - `chromadb`
  - `sentence-transformers`
  - `torch`
  - `transformers`
  - `pypdf`
  - `numpy`
  - `pandas`
  - `jupyter`

Install dependencies to Run in terminal:

-`Create and activate virtual environment (recommended)`
python -m venv .venv
.\.venv\Scripts\activate

-`Install Python dependencies`
pip install -r requirements.txt

-`Indexing resumes (build the vector DB) `
python resume_rag.py --resumes_dir resumes

-`Providing the job description inline`
python job_matcher.py --job_description "We need a Python engineer with 3+ years of experience in ML and APIs" --critical_skills "Python" "Machine Learning" --min_years_experience 3 --top_k 10

or

python job_matcher.py --job_description_file job_descriptions\job_description_01.txt --critical_skills "Python" "Machine Learning" --min_years_experience 3 --top_k 10

