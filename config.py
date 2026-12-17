EMBED_MODEL_NAME = "all-MiniLM-L6-v2"
GEN_MODEL_NAME = "openai/gpt-oss-20b"

DB_PATH = "./chroma_db"

CHUNK_SIZE = 800
CHUNK_OVERLAP = 120

DEFAULT_K = 8

#for llamaindex-based sentence aware chunking
SENTENCE_CHUNK_SIZE = 180
SENTENCE_CHUNK_OVERLAP = 30

EXPERIMENTS = {
    "raw": {
        "pages_file": "extracted_pages.json",
        "chunks_file": "chunks.json",
        "collection_name": "report_chunks"
    },
    "processed": {
        "pages_file": "extracted_pages_processed.json",
        "chunks_file": "chunks_processed_safe.json",
        "collection_name": "report_chunks_processed"
    },
    "serialized": {
        "pages_file": "extracted_pages_serialized.json",
        "chunks_file": "chunks_serialized_safe.json",
        "collection_name": "report_chunks_serialized"
    },
    "repaired": {
        "pages_file": "extracted_pages_repaired.json",
        "chunks_file": "chunks_repaired_safe.json",
        "collection_name": "report_chunks_repaired"
    },
    "sentence": {
        "pages_file": "extracted_pages_repaired.json",
        "chunks_file": "chunks_sentence_safe.json",
        "collection_name": "report_chunks_sentence"
    },
    "hierarchical": {
        "pages_file": "extracted_pages_repaired.json",
        "collection_name": "report_chunks_hierarchical",
        "persist_dir": "./storage_hierarchical"
    }
}