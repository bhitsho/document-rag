from openai import OpenAI
from sentence_transformers import SentenceTransformer

from config import EMBED_MODEL_NAME

from ask import (
    API_KEY,
    BASE_URL,
    PROMPTS,
    build_context,
    build_user_prompt,
    answer_with_retries,
    is_refusal
)

from document_store import (
    load_document_collection,
    load_document_pages
)

from retrieve import retrieve

from context_expansion import (
    expand_parent_pages,
    expand_adjacent_pages
)

from rank_bm25 import BM25Okapi

from document_store import load_document_chunks

from retrieve_sparse import tokenize_sparse
from retrieve_hybrid import retrieve_hybrid
from rerank import load_reranker, rerank_hits


class RAGEngine:

    def __init__(self):

        if not API_KEY:
            raise ValueError("GROK_API_KEY is not set")

        self.model = SentenceTransformer(EMBED_MODEL_NAME)

        self.client = OpenAI(
            base_url=BASE_URL,
            api_key=API_KEY,
            max_retries=0
        )

        self.system_prompt = PROMPTS["v3"].replace(
            "their project report",
            "their uploaded document"
        )

        self.reranker = None
        self.sparse_cache = {}

    def retrieve_standard(
        self,
        document_id: str,
        question: str,
        k: int = 8,
        expand_parents: int = 3,
        adjacent_radius: int = 1
    ) -> list[dict]:

        if k <= 0:
            raise ValueError("k must be greater than zero")

        collection = load_document_collection(document_id)

        k = min(k, collection.count())

        if k == 0:
            raise ValueError("Document index is empty")

        hits = retrieve(
            self.model,
            collection,
            [question],
            k=k
        )[0]

        pages = load_document_pages(document_id)

        page_lookup = {
            page["page"]: page["text"]
            for page in pages
            if page["text"].strip()
        }

        context_hits = expand_parent_pages(
            hits,
            page_lookup,
            top_n=expand_parents
        )

        context_hits = expand_adjacent_pages(
            context_hits,
            page_lookup,
            radius=adjacent_radius
        )

        return context_hits
    
    def get_sparse_resources(self, document_id: str):

        if document_id not in self.sparse_cache:

            chunks = load_document_chunks(document_id)

            tokenized_corpus = [
                tokenize_sparse(chunk["text"])
                for chunk in chunks
            ]

            bm25 = BM25Okapi(tokenized_corpus)

            self.sparse_cache[document_id] = (bm25, chunks)

        return self.sparse_cache[document_id]

    def retrieve_precision(
    self,
    document_id: str,
    question: str,
    k: int = 8,
    candidate_k: int = 20,
    rrf_constant: int = 60
) -> list[dict]:

        if k <= 0:
            raise ValueError("k must be greater than zero")

        if candidate_k < k:
            raise ValueError("candidate_k must be at least k")

        collection = load_document_collection(document_id)

        chunk_count = collection.count()

        if chunk_count == 0:
            raise ValueError("Document index is empty")

        k = min(k, chunk_count)
        candidate_k = min(candidate_k, chunk_count)

        bm25, chunks = self.get_sparse_resources(document_id)

        hits = retrieve_hybrid(
            self.model,
            collection,
            bm25,
            chunks,
            [question],
            k=candidate_k,
            candidate_k=candidate_k,
            rrf_constant=rrf_constant
        )[0]

        # Lazy initialization of the reranker
        if self.reranker is None:
            self.reranker = load_reranker()

        reranked_hits = rerank_hits(
            self.reranker,
            question,
            hits,
            k=k
        )

        return reranked_hits

    def ask(
        self,
        document_id: str,
        question: str,
        mode: str = "standard",
        k: int = 8
    ) -> dict:

        question = question.strip()

        if not question:
            raise ValueError("Question cannot be empty")

        if mode == "standard":

            hits = self.retrieve_standard(
                document_id,
                question,
                k=k
            )

        elif mode == "precision":

            hits = self.retrieve_precision(
                document_id,
                question,
                k=k
            )

        else:
            raise ValueError(f"Invalid retrieval mode: {mode}")

        context = build_context(hits)

        user_prompt = build_user_prompt(
            context,
            question
        )

        result = answer_with_retries(
            self.client,
            user_prompt,
            self.system_prompt
        )

        return {
            "document_id": document_id,
            "question": question,
            "mode": mode,
            "answer": result["answer"],
            "finish_reason": result["finish_reason"],
            "refused": is_refusal(result["answer"]),
            "retrieved_pages": sorted({
                hit["page"] for hit in hits
            }),
            "context_characters": len(context),
            "sources": hits
        }
