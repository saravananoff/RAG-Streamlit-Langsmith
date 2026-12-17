import hashlib
import os
import tempfile
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter


load_dotenv()

st.set_page_config(page_title="Multi-PDF RAG", page_icon="📚")
st.title("Ask across your PDFs")
st.write(
    "Upload multiple PDFs to build one searchable collection. Answers include "
    "file and page references; the app is instructed to call out conflicting "
    "claims rather than choose one without explanation."
)


def configure_langsmith() -> str | None:
    """Enable LangSmith tracing when an API key is configured."""
    api_key = os.getenv("LANGSMITH_API_KEY") or os.getenv("LANGCHAIN_API_KEY")
    if not api_key:
        return None

    os.environ.setdefault("LANGCHAIN_API_KEY", api_key)
    os.environ.setdefault("LANGSMITH_TRACING", "true")
    os.environ.setdefault("LANGCHAIN_TRACING_V2", "true")
    project = os.getenv("LANGSMITH_PROJECT") or os.getenv("LANGCHAIN_PROJECT")
    if project:
        os.environ.setdefault("LANGCHAIN_PROJECT", project)
    return project or "default"


def uploads_fingerprint(uploaded_files: list) -> str:
    digest = hashlib.sha256()
    for uploaded_file in uploaded_files:
        digest.update(uploaded_file.name.encode("utf-8"))
        digest.update(uploaded_file.getvalue())
    return digest.hexdigest()


def build_store(uploaded_files: list) -> tuple[FAISS, int]:
    """Load, split, and embed all uploaded PDFs into one FAISS index."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=150,
        add_start_index=True,
    )
    chunks = []

    for uploaded_file in uploaded_files:
        with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as temp_pdf:
            temp_pdf.write(uploaded_file.getvalue())
            temp_path = temp_pdf.name

        try:
            pages = PyPDFLoader(temp_path).load()
            for page in pages:
                page.metadata["source"] = uploaded_file.name
                page.metadata["page_number"] = int(page.metadata["page"]) + 1
            chunks.extend(splitter.split_documents(pages))
        finally:
            Path(temp_path).unlink(missing_ok=True)

    if not chunks:
        raise ValueError("No readable text was found in the uploaded PDFs.")

    store = FAISS.from_documents(chunks, OpenAIEmbeddings())
    return store, len(chunks)


def answer_question(
    question: str, store: FAISS, model: ChatOpenAI
) -> tuple[str, list[dict[str, str]]]:
    """Answer from retrieved chunks and return their citation metadata."""
    documents = store.as_retriever(search_kwargs={"k": 6}).invoke(question)
    if not documents:
        return "I couldn't find relevant information in the indexed PDFs.", []

    citations = {}
    for document in documents:
        filename = document.metadata.get("source", "Unknown file")
        page_number = str(document.metadata.get("page_number", "unknown"))
        key = (filename, page_number)
        if key not in citations:
            citations[key] = {
                "id": f"S{len(citations) + 1}",
                "source": filename,
                "page": page_number,
                "content": document.page_content,
            }
        else:
            citations[key]["content"] += f"\n\n{document.page_content}"

    context_parts = []
    for citation in citations.values():
        context_parts.append(
            f"[{citation['id']}] File: {citation['source']}; "
            f"page: {citation['page']}\n{citation['content']}"
        )

    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "Answer the question using only the supplied PDF excerpts. "
                "Cite every factual statement with the matching source ID in "
                "square brackets, such as [S1]. If excerpts make incompatible "
                "claims, explicitly say they conflict, describe each position "
                "separately, and cite the source for each; do not silently "
                "select one. If the excerpts do not establish an answer, say "
                "so clearly. Do not invent file names, pages, or citations.",
            ),
            (
                "human",
                "Question: {question}\n\nPDF excerpts:\n{context}",
            ),
        ]
    )
    response = model.invoke(
        prompt.format_messages(
            question=question,
            context="\n\n".join(context_parts),
        )
    )
    return str(response.content), list(citations.values())


uploaded_files = st.file_uploader(
    "Upload PDFs",
    type=["pdf"],
    accept_multiple_files=True,
    help="Select several PDF files at once.",
)

if uploaded_files:
    file_list = ", ".join(uploaded_file.name for uploaded_file in uploaded_files)
    st.caption(f"Selected: {file_list}")

current_fingerprint = uploads_fingerprint(uploaded_files) if uploaded_files else None
index_is_stale = (
    current_fingerprint is not None
    and "store" in st.session_state
    and current_fingerprint != st.session_state.get("indexed_fingerprint")
)

api_key = os.getenv("OPENAI_API_KEY")
langsmith_project = configure_langsmith()
if not api_key:
    st.warning("Set the OPENAI_API_KEY environment variable to index PDFs and ask questions.")

if st.button(
    "Build / replace index",
    type="primary",
    disabled=not uploaded_files or not api_key,
):
    try:
        with st.spinner("Reading PDFs and creating embeddings..."):
            os.environ["OPENAI_API_KEY"] = api_key
            store, chunk_count = build_store(uploaded_files)
        st.session_state["store"] = store
        st.session_state["indexed_chunk_count"] = chunk_count
        st.session_state["indexed_files"] = [file.name for file in uploaded_files]
        st.session_state["indexed_fingerprint"] = current_fingerprint
        st.success(f"Indexed {chunk_count} chunks from {len(uploaded_files)} PDF(s).")
    except Exception as exc:
        st.error(f"Could not build the index: {exc}")

if "store" in st.session_state:
    if index_is_stale:
        st.warning("The selected PDFs differ from the current index. Rebuild the index before asking.")
    st.success(
        f"Current index: {st.session_state['indexed_chunk_count']} chunks from "
        f"{len(st.session_state['indexed_files'])} PDF(s)."
    )

    if langsmith_project:
        st.caption(f"LangSmith tracing enabled (project: {langsmith_project}).")
    else:
        st.caption(
            "LangSmith tracing is off. Set LANGSMITH_API_KEY (or "
            "LANGCHAIN_API_KEY) to send traces."
        )

    question = st.text_input("Ask a question about the indexed PDFs")
    if st.button("Get answer", disabled=not question.strip() or index_is_stale):
        if not api_key:
            st.error("Set OPENAI_API_KEY before asking a question.")
        else:
            try:
                with st.spinner("Searching the PDFs and preparing an answer..."):
                    os.environ["OPENAI_API_KEY"] = api_key
                    model = ChatOpenAI(model="gpt-4o-mini", temperature=0)
                    answer, documents = answer_question(
                        question.strip(),
                        st.session_state["store"],
                        model,
                    )

                st.markdown("### Answer")
                st.markdown(answer)
                if documents:
                    st.markdown("### Sources")
                    for citation in documents:
                        source = citation["source"]
                        page_number = citation["page"]
                        st.markdown(
                            f"- **[{citation['id']}]** `{source}` — page {page_number}"
                        )
                        with st.expander(f"View excerpt: {source}, page {page_number}"):
                            st.write(citation["content"])
            except Exception as exc:
                st.error(f"Could not answer the question: {exc}")
