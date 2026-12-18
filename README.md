# Document Q&A — Retrieval-Augmented Generation

An experimental PDF question-answering system built in Python, with a FastAPI backend and a Streamlit interface. Upload a PDF, search its contents, ask document-specific questions and inspect the retrieved evidence behind each answer.

The project began as a comparison of RAG against a no-context LLM baseline and evolved into a general-purpose, local document Q&A application. Retrieval, preprocessing, chunking and generation strategies were evaluated separately before being integrated into the application.

## Features

- PDF ingestion with block-aware text extraction, prose cleanup and table serialization.
- Token-aware sentence chunking using the embedding model's tokenizer.
- Persistent, document-specific ChromaDB collections and SHA-256 duplicate detection.
- Two selectable retrieval strategies: context-expanding **Standard** and reranked **Precision**.
- Grounded generation with page references and explicit insufficient-evidence refusals.
- Clickable page citations for recognized citation formats, original PDF access and expandable retrieved excerpts.
- Configurable retrieval depth and document-specific chat histories.
- REST API with request validation, upload validation and error handling.

## Application preview

### Standard mode — expanded context

A question about the study area answered using the report's retrieved and expanded text. The citation links to physical PDF page 18.

![Standard mode: answer with a clickable page citation](docs/images/standard-mode.webp)

### Precision mode — evidence inspection

Hybrid retrieval followed by cross-encoder reranking. The expanded source panel shows the original excerpt, its PDF page and retrieval scores.

![Precision mode: answer with retrieved sources and ranking scores](docs/images/precision-mode.webp)

## Architecture

```mermaid
flowchart TD
    UI["Streamlit UI"] <-->|HTTP / JSON and PDF| API["FastAPI"]
    API --> ING["PDF ingestion"]
    ING --> HASH["SHA-256 deduplication"]
    HASH --> EXT["PyMuPDF: block extraction and table serialization"]
    EXT --> SPLIT["LlamaIndex sentence splitter"]
    SPLIT --> EMB["MiniLM embeddings"]
    EMB --> DB[("ChromaDB: document-specific collections")]
    EXT --> STORE[("Original PDF, pages and metadata")]
    API --> ENGINE["RAGEngine"]
    ENGINE --> STD["Standard: dense search"]
    ENGINE --> PR["Precision: dense + BM25"]
    DB --> STD
    DB --> PR
    STORE --> EXP["Parent and adjacent page expansion"]
    STD --> EXP
    PR --> RRF["Reciprocal Rank Fusion"]
    RRF --> RANK["Cross-encoder reranking"]
    EXP --> CTX["Page-labelled context"]
    RANK --> CTX
    CTX --> LLM["Groq API: GPT-OSS-20B"]
    LLM --> RESP["Answer + retrieval metadata + sources"]
    RESP --> API
```

### Document ingestion

1. Hash the PDF with SHA-256 and reuse an existing complete index when available.
2. Extract text blocks and detected tables with PyMuPDF. Repair hyphenated line breaks and reconstruct prose while preserving recognizable headings and equations.
3. Serialize table rows as header–value pairs and merge continuation rows where appropriate.
4. Split page documents into sentence-aware chunks of 180 tokens with a 30-token overlap, using the MiniLM tokenizer.
5. Validate non-empty chunks, unique IDs, physical page numbers and the 256-token embedding limit.
6. Embed chunks and store their text, IDs and page metadata in a dedicated ChromaDB collection. Save the original PDF, extracted pages and document metadata locally.

Printed report page numbers can differ from physical PDF page numbers. The generalized application uses physical PDF page numbers so source links navigate to the appropriate PDF page.

### Retrieval strategies

| | Standard | Precision |
|---|---|---|
| Initial retrieval | Dense cosine similarity | Dense cosine similarity + BM25 |
| Default retrieval depth | 8 chunks | 20 candidates per branch |
| Rank fusion | — | RRF, constant = 60 |
| Second stage | Expand source pages of top 3 chunks and their immediate neighbors | Rerank top 20 fused candidates using a cross-encoder |
| Final context | Expanded pages and remaining chunks | Top 8 reranked chunks |
| Trade-off | Broader evidence coverage, potentially irrelevant context | More compact context, additional reranking computation |

Both modes use the same page-grounded generation prompt (v3). Precision is a strategy name, not a guarantee of higher factual accuracy. The embedding model and LLM client are shared across requests; the reranker is loaded lazily and the BM25 index is cached per document.

## Experimental evaluation

The benchmark consists of 16 manually evaluated questions about a technical project report: 7 direct, 4 multi-passage, 3 numerical/table questions and 2 unanswerable questions (one requiring figure information). The original experiments used 45 report-body pages, excluding 12 front-matter pages. The generalized app subsequently indexed all 57 physical PDF pages (172 chunks for the sample report).

### Baseline: retrieval vs no context

| Metric | No-context baseline | Raw RAG (prompt v1) |
|---|---:|---:|
| Fully correct (out of 14 answerable questions) | 1 | 5 |
| Partially correct | 1 | 7 |
| Unsuccessful answerable questions | 12 | 2 |
| Strict answer accuracy | 7.14% | 35.71% |
| Correct or partially correct | 14.29% | 85.71% |
| Correct refusals (out of 2) | 2 | 2 |

The no-context baseline and RAG used different system prompts; this comparison is not a controlled estimate of retrieval alone.

### Retrieval and generation experiments

| Configuration | Hit@4 | Hit@8 | All@8 | MRR@8 | Fully correct | Partial | Failed |
|---|---:|---:|---:|---:|---:|---:|---:|
| Raw extraction / prompt v2 | 92.86% | 100% | — | ~0.73 | 7 | 6 | 1 |
| 2A — block-aware preprocessing | 92.86% | 92.86% | 75% | 0.6131 | 8 | 5 | 1 |
| 2B — table serialization | 92.86% | 92.86% | 75% | 0.5774 | 9 | 4 | 1 |
| 2C — complex table repair | 85.71% | 92.86% | 75% | 0.5340 | 8 | 5 | 1 |
| 3A — sentence-aware chunking | 100% | 100% | 75% | 0.7976 | 7 | 6 | 1 |
| 3B — parent-page expansion | 100% | 100% | 75% | 0.7976 | 8 | 5 | 1 |
| **3C — adjacent-page expansion** | 100% | 100% | 75% | 0.7976 | **9** | **5** | **0** |
| 3D — hierarchical auto-merging | 100% | 100% | 75% | 0.7976 | 8 | 4 | 2 |
| 3E — dense + BM25 + RRF | 100% | 100% | 75% | 0.6964 | 7 | 4 | 3 |
| **3F — hybrid + cross-encoder** | 92.86% | 100% | **100%** | **0.8000** | 7 | 6 | 1 |

Hit@k measures whether at least one expected source page occurs among the first k retrieved chunks; MRR@8 is the mean reciprocal rank of the first expected-page hit (zero if absent). All@8 measures whether all annotated source pages occur in the first eight results for the four multi-passage questions. The 14 answerable questions are used for retrieval and generation accuracy metrics. Retrieval metrics for 3B/3C and 3D refer to original retrieval before expansion or merging.

The table retains original benchmark annotations for historical comparison. Page 21 was later added as another expected source for Q13; revised retrieval metrics should not be compared directly with the original ones without rescoring all experiments.

### Key engineering findings

- **Sentence-aware chunking** improved Hit@4 to 100% and MRR@8 from 0.5340 (2C) to 0.7976 (3A).
- **Adjacent-page expansion (3C)** produced 9 fully correct and 5 partially correct answers, with no failed answerable questions in the observed run. Mean supplied context was 12,693.56 characters.
- **Cross-encoder reranking (3F)** improved MRR@8 relative to hybrid RRF alone (0.6964 → 0.8000) and All@8 from 75% to 100%. Mean context was 4,977.63 characters, about **60.8% smaller** than 3C, but strict answer accuracy was lower (50% vs 64.29%).
- Table serialization made values easier to interpret, while report-specific repairs addressed particular malformed headers. Higher page-level retrieval scores did not necessarily translate into better answers.
- Both 3C and 3F produced semantically valid refusals for the two unanswerable questions. Citation correctness was 42.86% in both runs. Exact citation and refusal formatting remained inconsistent.
- Hierarchical retrieval improved within-page context efficiency, but automatic merging alone could not guarantee recovery of relationships across separate pages.

These findings motivated the two app modes. The metrics describe historical runs on the same small benchmark, primarily using prompt v2 and report-specific table repairs. The final app uses prompt v3, all physical PDF pages and generic table handling; its functional tests passed, but it has **not been independently benchmarked for the same quantitative claims**.

For full methodology, failures and per-experiment analysis, see [development and experiment notes](notes.md) and [benchmark questions](questions.json).

## Technology stack

| Layer | Technologies |
|---|---|
| Language | Python 3.14.3 (tested on Windows) |
| PDF extraction | PyMuPDF |
| Chunking and experimental hierarchy | LlamaIndex |
| Embeddings | Sentence Transformers, all-MiniLM-L6-v2 |
| Vector storage | ChromaDB, cosine distance |
| Sparse retrieval | rank-bm25 |
| Rank fusion | Reciprocal Rank Fusion (custom implementation) |
| Reranking | cross-encoder/ms-marco-MiniLM-L6-v2 |
| Generation | openai/gpt-oss-20b through the Groq API using the OpenAI SDK |
| Backend | FastAPI, Pydantic, Uvicorn |
| Frontend | Streamlit, Requests |

## Installation and usage

Run the commands from the cloned repository directory. Python 3.14.3 on Windows is the tested environment; other Python versions/platforms have not been verified against the pinned dependencies.

### 1. Create a virtual environment

Windows (Command Prompt):

```bat
python -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt
python -m pip check
```

macOS/Linux (activation syntax; dependency compatibility has not been tested):

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

### 2. Configure the API key

Copy `.env.example` to `.env` and enter your own Groq API key:

```dotenv
GROK_API_KEY=your_groq_api_key
PDF_PATH=
```

The spelling of `GROK_API_KEY` matches the existing code, which uses the **Groq** API. `PDF_PATH` is only needed for original report-specific CLI workflows. Do not commit your API key or private PDFs.

The first run may download embedding model weights; Precision mode also downloads the reranker when first needed. PDF excerpts and questions are sent to the external LLM provider. Only upload documents you are permitted to process this way.

### 3. Start the backend

```bash
python -m uvicorn api:app --host 127.0.0.1 --port 8000
```

Wait for the RAG engine to initialize. Interactive API documentation is available at [localhost:8000/docs](http://127.0.0.1:8000/docs).

### 4. Start the frontend

Open a second terminal in the same directory, activate the same virtual environment and run:

```bash
python -m streamlit run app.py
```

Open [localhost:8501](http://localhost:8501), upload a PDF, click **Index document**, choose a retrieval mode and ask a question. No prebuilt experimental index is required. Indexing and metadata persist locally between server restarts.

## REST API

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/health` | Check whether the backend engine is loaded |
| POST | `/documents` | Upload and index a PDF (multipart field `file`) |
| GET | `/documents` | List indexed documents |
| GET | `/documents/{document_id}` | Read document metadata |
| GET | `/documents/{document_id}/pdf` | Retrieve original PDF |
| POST | `/ask` | Answer a question using a chosen retrieval mode |

Example upload in Windows Command Prompt:

```bat
curl -X POST http://127.0.0.1:8000/documents -F "file=@sample.pdf"
```

Example request body for `POST /ask` (replace the placeholder with the 64-character ID returned by the upload):

```json
{
  "document_id": "REPLACE_WITH_DOCUMENT_ID",
  "question": "What is the main conclusion?",
  "mode": "standard",
  "k": 8
}
```

The response includes the answer, finish reason, refusal indicator, retrieved pages, context size and source excerpts. The refusal indicator uses phrase matching, not semantic verification.

## Repository layout

```text
api.py                       FastAPI endpoints and engine lifecycle
app.py                       Streamlit application
rag_engine.py                Shared retrieval and generation engine
ingest.py                    Generalized PDF ingestion and deduplication
document_store.py            Document metadata, page and chunk access
config.py                    Model and experiment settings

extract.py                   PDF extraction and experimental modes
extract_utils.py             Block classification and table detection helpers
preprocess.py                Prose cleanup
table_utils.py               Table serialization and optional report-specific repairs
chunk.py                     Fixed-character chunking experiments
chunk_llamaindex.py          Sentence-aware chunking
token_utils.py               Token-limit utilities
index.py                     ChromaDB indexing
retrieve.py                  Dense retrieval
retrieve_sparse.py           BM25 retrieval
retrieve_hybrid.py           RRF fusion and hybrid retrieval
context_expansion.py         Parent and adjacent page expansion
rerank.py                    Cross-encoder reranking
index_hierarchy.py           Experimental hierarchical index
retrieve_hierarchy.py        Experimental automatic merging
ask.py                       Prompt versions, generation helpers and CLI

eval_retrieval.py            Retrieval evaluation
questions.json               Benchmark questions
labels_*.json                Manual evaluation labels
notes.md                     Detailed experiment history
docs/images/                 Application screenshots
requirements.txt             Pinned tested environment
.env.example                 Environment template
```

Inspection and validation scripts are also retained for debugging and experimentation. Generated extraction JSON, chunk files, raw run outputs, ChromaDB collections, stored PDFs and credentials are excluded from version control.

## Reproducing the original experiments

The experimental CLI is separate from the generalized upload workflow. The original benchmark requires the same source report, which is not bundled here. Set `PDF_PATH` to an authorized local copy. The historical extraction starts from physical page 13 and uses printed report-body page indexing. The sentence experiment also uses table repairs specific to this report.

To construct the original sentence collection from fresh generated files:

```bash
python extract.py --mode repaired
python chunk_llamaindex.py
python index.py --mode sentence
```

Example retrieval evaluation and generation runs:

```bash
python eval_retrieval.py dense_demo --mode sentence
python eval_retrieval.py reranked_demo --mode sentence --strategy hybrid --candidate-k 20 --rrf-constant 60 --rerank --rerank-k 20
python ask.py --all expanded_demo --mode sentence --prompt-version v2 --expand-parents 3 --adjacent-radius 1
python ask.py --all reranked_demo --mode sentence --strategy hybrid --candidate-k 20 --rrf-constant 60 --rerank --rerank-k 20 --prompt-version v2
```

Use fresh output labels to avoid overwriting existing experimental results. Generation results may differ across runs; manual answer grading is needed to reproduce generation metrics. The current question annotations include the later Q13 correction.

## Limitations and future work

- Small, single-document benchmark with manual scoring and single generation runs. Generalization across diverse PDFs has not been quantitatively established.
- Text-only PDF processing: scanned documents, figures and complex equations are not reliably handled without OCR or multimodal extraction.
- Complex headers and numeric values can be corrupted during extraction or split at chunk boundaries.
- Page hits and clickable citations do not establish claim-level grounding. Nonstandard citation formats may remain plain text.
- Chat history is session-specific; questions are answered independently, not as a multi-turn conversational chain.
- Larger expanded contexts may contain irrelevant material; reranking cannot recover evidence missing from the candidate pool.
- The upload backend enforces a 50 MB file limit. This local prototype is not intended for public multi-user deployment; authentication, access control, concurrency handling and stronger resource safeguards would be needed.

Future improvements include broader benchmark coverage, table-aware chunk boundaries, OCR and equation handling, claim-level citation validation, context budgets and more robust generation validation.

