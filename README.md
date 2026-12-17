# Model Tenancy Act, 2021 — Hybrid RAG Pipeline

A local Retrieval-Augmented Generation (RAG) notebook (`index.ipynb`) for querying **The Model Tenancy Act, 2021** (`Tenancy.pdf`) using **Docling**, **Qdrant** (hybrid dense + sparse search), **Cross-Encoder reranking**, **MMR**, and **Gemini**.

## Features

- **Structure-Aware Chunking:** Uses `DoclingLoader` with `HybridChunker` (`BAAI/bge-small-en-v1.5` tokenizer, `max_tokens=200`, `merge_peers=True`) to preserve legal hierarchy across Chapters, Sections, and Schedules.
- **Hybrid Vector Search:** Combines dense semantic embeddings (`BAAI/bge-small-en-v1.5`, 384-dim, cosine similarity) with sparse lexical embeddings (`Qdrant/bm25` with IDF) in a local persistent Qdrant database (`./Tenancy_qdrant.db`).
- **Advanced Retrieval Pipeline:**
  1. **Query Rewriting** via Gemini (`google_genai:gemini-3.5-flash-lite`)
  2. **Metadata Filtering** on `metadata.act_name`
  3. **Hybrid Search** (Dense + BM25)
  4. **Cross-Encoder Reranking** (`cross-encoder/ms-marco-MiniLM-L-6-v2`)
  5. **Maximal Marginal Relevance (MMR)** for diverse, relevant context
- **Grounded Generation:** Prompts the LLM to answer strictly from retrieved context with Chapter, Section, or Schedule references.

## Project Structure

```text
.
├── Tenancy.pdf           # Source PDF: The Model Tenancy Act, 2021
├── index.ipynb           # End-to-end indexing, retrieval, and QA notebook
├── Tenancy_qdrant.db/    # Local Qdrant vector store (generated on run)
├── pyproject.toml        # Project dependencies (managed by uv)
├── uv.lock               # Locked dependency versions
├── .env                  # Environment variables (not committed)
└── README.md
```

## Setup

### 1. Install Dependencies

Using [uv](https://docs.astral.sh/uv/):

```bash
uv sync
```

### 2. Configure API Key

Create a `.env` file in the project root:

```env
GEMINI_API_KEY=your_gemini_api_key_here
```

### 3. Run the Notebook

Open `index.ipynb` in VS Code, select the `.venv` created by `uv`, and run all cells sequentially:

1. Load and chunk `Tenancy.pdf` with `DoclingLoader` + `HybridChunker`
2. Initialize dense (`BAAI/bge-small-en-v1.5`) and sparse (`Qdrant/bm25`) embeddings
3. Build and populate the local Qdrant collection (`tenancy_act_hybrid`)
4. Initialize the Gemini LLM, Cross-Encoder reranker, and `advanced_retrieve()` pipeline
5. Run the LCEL `rag_chain` against the sample test queries

## Sample Test Queries

- *What is the maximum security deposit a landlord can collect for residential and non-residential premises under Section 11, and when must it be refunded?*
- *What enhanced rent is a tenant liable to pay under Section 23 if they refuse to vacate the premises after the tenancy expires?*
- *What happens if a landlord withholds essential supplies or services under Section 20, and what compensation or penalty can the Rent Authority order?*