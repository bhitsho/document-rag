import re

import requests
import streamlit as st


API_URL = "http://127.0.0.1:8000"


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Document Q&A",
    page_icon="📄",
    layout="wide"
)

st.title("Document Q&A")


# ============================================================
# API FUNCTIONS
# ============================================================

def check_backend() -> bool:

    try:

        response = requests.get(
            f"{API_URL}/health",
            timeout=5
        )

        response.raise_for_status()

        return response.json()["engine_loaded"]

    except requests.RequestException:
        return False


def get_documents() -> list[dict]:

    response = requests.get(
        f"{API_URL}/documents",
        timeout=10
    )

    response.raise_for_status()

    return response.json()["documents"]


def upload_document(uploaded_file) -> dict:

    files = {
        "file": (
            uploaded_file.name,
            uploaded_file.getvalue(),
            "application/pdf"
        )
    }

    response = requests.post(
        f"{API_URL}/documents",
        files=files,
        timeout=300
    )

    response.raise_for_status()

    return response.json()


def ask_question(
    document_id: str,
    question: str,
    mode: str,
    k: int = 8
) -> dict:

    payload = {
        "document_id": document_id,
        "question": question,
        "mode": mode,
        "k": k
    }

    response = requests.post(
        f"{API_URL}/ask",
        json=payload,
        timeout=180
    )

    response.raise_for_status()

    return response.json()


def get_error_detail(error: requests.HTTPError) -> str:

    try:

        detail = error.response.json().get(
            "detail",
            str(error)
        )

        return str(detail)

    except ValueError:
        return str(error)


# ============================================================
# CITATION FORMATTING
# ============================================================

def format_citations(
    answer: str,
    document_id: str,
    retrieved_pages: list[int]
) -> str:

    valid_pages = set(retrieved_pages)

    def replace_citation(match):

        page = int(match.group(1))

        if page not in valid_pages:
            return match.group(0)

        url = (
            f"{API_URL}/documents/"
            f"{document_id}/pdf#page={page}"
        )

        return f"[page {page}]({url})"

    return re.sub(
        r"\[page\s+(\d+)\]",
        replace_citation,
        answer
    )


# ============================================================
# SOURCE DISPLAY
# ============================================================

def display_sources(result: dict):

    sources = result.get("sources", [])

    st.caption(
        f"Mode: {result['mode'].capitalize()} | "
        f"Context entries: {len(sources)} | "
        f"Context characters: "
        f"{result['context_characters']:,}"
    )

    with st.expander("Retrieved sources"):

        for rank, source in enumerate(sources, start=1):

            page = source["page"]

            source_type = source.get(
                "source",
                "chunk"
            )

            url = (
                f"{API_URL}/documents/"
                f"{result['document_id']}/pdf#page={page}"
            )

            st.markdown(
                f"**Source {rank} — [Page {page}]({url})**"
            )

            st.caption(
                source_type.replace("_", " ").title()
            )

            if source.get("distance") is not None:

                st.caption(
                    f"Cosine distance: "
                    f"{source['distance']:.4f}"
                )

            if source.get("rrf_score") is not None:

                st.caption(
                    f"RRF score: "
                    f"{source['rrf_score']:.6f}"
                )

            if source.get("rerank_score") is not None:

                st.caption(
                    f"Reranker score: "
                    f"{source['rerank_score']:.4f}"
                )

            st.text(source["text"])

            st.divider()


def display_answer(result: dict):

    formatted_answer = format_citations(
        result["answer"],
        result["document_id"],
        result["retrieved_pages"]
    )

    st.markdown(formatted_answer)

    if result.get("refused"):

        st.caption(
            "Insufficient information in retrieved excerpts."
        )

    if result.get("finish_reason") == "length":

        st.warning(
            "The generated response may be incomplete."
        )

    display_sources(result)


# ============================================================
# BACKEND HEALTH CHECK
# ============================================================

if not check_backend():

    st.error(
        "Backend is unavailable. Start the FastAPI server."
    )

    st.stop()


st.sidebar.success("Backend connected")


# ============================================================
# PDF UPLOAD
# ============================================================

with st.sidebar:

    st.header("Upload PDF")

    uploaded_file = st.file_uploader(
        "Choose a PDF",
        type=["pdf"]
    )

    if st.button(
        "Index document",
        disabled=uploaded_file is None
    ):

        try:

            with st.spinner(
                "Processing and indexing document..."
            ):

                metadata = upload_document(uploaded_file)

            st.session_state["selected_document_id"] = (
                metadata["document_id"]
            )

            st.success("Document ready!")

        except requests.HTTPError as e:

            st.error(get_error_detail(e))

        except requests.RequestException:

            st.error("Could not complete the upload.")

    st.divider()


# ============================================================
# DOCUMENT LISTING
# ============================================================

try:

    documents = get_documents()

except requests.RequestException:

    st.error("Could not retrieve documents.")

    st.stop()


# ============================================================
# DOCUMENT SELECTION
# ============================================================

with st.sidebar:

    st.header("Documents")

    if documents:

        documents_by_id = {
            doc["document_id"]: doc
            for doc in documents
        }

        selected_id = st.selectbox(
            "Select a document",
            options=list(documents_by_id),
            format_func=lambda doc_id: (
                documents_by_id[doc_id]["filename"]
            ),
            key="selected_document_id",
            accept_new_options=False
        )

        selected_document = documents_by_id[selected_id]

        st.write(
            f"Pages: {selected_document['page_count']}"
        )

        st.write(
            f"Chunks: {selected_document['chunk_count']}"
        )

    else:

        selected_id = None

        st.info("No indexed documents available.")


# ============================================================
# RETRIEVAL SETTINGS
# ============================================================

with st.sidebar:

    st.divider()

    st.header("Retrieval settings")

    mode = st.radio(
        "Retrieval mode",
        options=["standard", "precision"],
        format_func=str.capitalize
    )

    if mode == "standard":

        st.caption(
            "Dense retrieval with surrounding page context."
        )

    else:

        st.caption(
            "Hybrid retrieval with cross-encoder reranking."
        )

    k = st.slider(
        "Retrieved chunks",
        min_value=1,
        max_value=20,
        value=8
    )


# ============================================================
# ACTIVE DOCUMENT
# ============================================================

if selected_id is None:

    st.info("Upload or select a document to begin.")

    st.stop()


st.subheader(selected_document["filename"])


# ============================================================
# CHAT HISTORY INITIALIZATION
# ============================================================

if "chat_histories" not in st.session_state:

    st.session_state["chat_histories"] = {}


if selected_id not in st.session_state["chat_histories"]:

    st.session_state["chat_histories"][selected_id] = []


messages = st.session_state["chat_histories"][selected_id]


# ============================================================
# DOCUMENT AND CHAT CONTROLS
# ============================================================

with st.sidebar:

    st.divider()

    st.link_button(
        "Open original PDF",
        f"{API_URL}/documents/{selected_id}/pdf"
    )

    if st.button(
        "Clear chat",
        disabled=not messages
    ):

        st.session_state["chat_histories"][selected_id] = []

        st.rerun()


# ============================================================
# DISPLAY PREVIOUS MESSAGES
# ============================================================

for message in messages:

    with st.chat_message(message["role"]):

        if (
            message["role"] == "assistant"
            and "result" in message
        ):

            display_answer(message["result"])

        else:

            st.markdown(message["content"])


# ============================================================
# QUESTION ANSWERING
# ============================================================

question = st.chat_input(
    "Ask a question about this document",
    max_chars=4000
)


if question and question.strip():

    question = question.strip()

    # Store user message
    messages.append({
        "role": "user",
        "content": question
    })

    # Display user message
    with st.chat_message("user"):

        st.markdown(question)

    # Generate and display assistant response
    with st.chat_message("assistant"):

        try:

            with st.spinner(
                "Retrieving context and generating answer..."
            ):

                result = ask_question(
                    selected_id,
                    question,
                    mode,
                    k
                )

            answer = result.get("answer")

            if not answer:

                st.error(
                    "The model returned an empty response."
                )

            else:

                display_answer(result)

                # Store answer and retrieval metadata
                messages.append({
                    "role": "assistant",
                    "content": answer,
                    "result": result
                })

                # Refresh controls and display saved messages
                st.rerun()

        except requests.HTTPError as e:

            st.error(get_error_detail(e))

        except requests.RequestException:

            st.error(
                "Could not communicate with the backend."
            )