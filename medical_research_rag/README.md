# AI-Powered Medical Research Abstract Finder

This project is a clean, local-first demo of a Retrieval Augmented Generation (RAG) workflow for medical research abstracts. It uses PubMed-style paper records, FAISS semantic retrieval, FastAPI for the backend, Streamlit for the frontend, and OpenAI `gpt-4o-mini` for synthesis.

## Project Overview

The application lets a user submit a medical research question, retrieve the most relevant research abstracts, apply metadata filters, and generate a structured research summary with citations.

Core demo capabilities:

- Semantic search over PubMed abstracts
- Metadata filtering by publication year and MeSH term
- RAG summarization across retrieved papers
- Lightweight multi-agent analysis simulation
- FastAPI endpoint for programmatic access
- Streamlit UI for interactive use

## Architecture

```text
User Question
    |
    v
Streamlit / FastAPI
    |
    v
Embedding Model (all-MiniLM-L6-v2)
    |
    v
FAISS Vector Search
    |
    v
Metadata Filtering
    |
    v
OpenAI Summarization + Analysis Agents
```

Project layout:

```text
medical_research_rag/
├── requirements.txt
├── README.md
├── .env.example
├── data/
│   └── pubmed_sample.json
├── scripts/
│   ├── download_dataset.py
│   └── prepare_dataset.py
├── src/
│   ├── config/settings.py
│   ├── ingestion/
│   ├── embeddings/
│   ├── vectorstore/
│   ├── retrieval/
│   ├── rag/
│   ├── agents/
│   ├── api/
│   ├── evaluation/
│   └── frontend/
└── tests/
    └── test_retrieval.py
```

## Setup Instructions

1. Create a virtual environment.
2. Install dependencies.
3. Copy `.env.example` to `.env`.
4. Add your OpenAI API key if you want LLM summarization.

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env
```

## Recommended First Run

Build the FAISS index once before launching the UI:

```bash
python scripts/build_index.py
```

This avoids a long first request timeout while the API tries to embed and index all 10,000 abstracts on demand.

## Dataset Preparation

This repo now includes a cleaned 10,000-record dataset at `data/pubmed_abstracts_clean.json`.

To prepare a larger demo dataset from Kaggle:

1. Download the dataset from `https://www.kaggle.com/datasets/bonhart/pubmed-abstracts`
2. Extract the raw file locally
3. Run:

```bash
python scripts/prepare_dataset.py --input data/raw/pubmed.csv --output data/pubmed_abstracts_clean.json --limit 10000
```

Expected cleaned JSON schema:

```json
{
  "pmid": "12345",
  "title": "Paper title",
  "abstract": "Abstract text",
  "year": 2024,
  "publication_date": "2024-01-15",
  "authors": ["Author A", "Author B"],
  "mesh_terms": ["Pancreatic Neoplasms"],
  "keywords": ["pancreatic cancer", "adjuvant therapy"]
}
```

### Focused Oncology Dataset From Official PubMed API

For a stronger demo, fetch a focused oncology subset directly from PubMed using official NCBI E-utilities:

```bash
python scripts/fetch_pubmed_oncology.py --retmax 2000 --mindate 2020 --output data/pubmed_oncology_subset.json
```

This script uses:

- `esearch.fcgi` to find PMIDs
- `efetch.fcgi` to fetch abstracts and metadata

After the dataset is created, update `.env`:

```env
DATA_JSON_PATH=data/pubmed_oncology_subset.json
```

Then rebuild the index:

```bash
python scripts/build_index.py
```

Example targeted query:

```bash
python scripts/fetch_pubmed_oncology.py --term "\"pancreatic neoplasms\"[MeSH Terms] AND english[Language] AND hasabstract[text]" --retmax 1000 --mindate 2021
```

## Running the API

From the project root:

```bash
uvicorn src.api.main:app --reload
```

API endpoints:

- `GET /health`
- `POST /query`

Example request:

```json
{
  "question": "Latest treatments for early-stage pancreatic cancer",
  "year_filter": 2022,
  "mesh_filter": "Pancreatic Neoplasms"
}
```

## Running the Streamlit UI

In a second terminal:

```bash
streamlit run src/frontend/streamlit_app.py
```

The UI sends requests to `http://127.0.0.1:8000/query` by default.

## Example Query

Use this sample query:

`Latest treatments for early-stage pancreatic cancer`

Expected demo behavior:

- Retrieve the most relevant pancreatic cancer abstracts
- Show metadata including PMID and year
- Generate a structured summary with findings and citations

## Notes

- The FAISS index is created automatically on first API query if it does not already exist.
- If `OPENAI_API_KEY` is missing, retrieval still works and the summary section returns a helpful fallback message.
- The uploaded `pubmed_abstracts.csv` file in this workspace is a topic-organized PubMed abstract export, not a full metadata export, so records include PMID/title/abstract/link and topic-derived keywords, but `year`, `authors`, and `mesh_terms` may be empty.
- This implementation is intentionally lightweight to keep the demo reliable and easy to run in VSCode.
