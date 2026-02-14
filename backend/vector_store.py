from pathlib import Path
from typing import List, Optional, Tuple

from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document

from config import (
    EMBEDDING_MODEL_NAME,
    FAISS_INDEX_DIR,
    SIMILARITY_THRESHOLD,
    TOP_K,
)


class VectorStoreManager:
    """Manages FAISS vector index: creation, persistence, and similarity search."""

    def __init__(self):
        self.embeddings = HuggingFaceEmbeddings(
            model_name=EMBEDDING_MODEL_NAME,
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True},
        )
        self.vector_store: Optional[FAISS] = None

    def create_index(self, documents: List[Document]) -> None:
        self.vector_store = FAISS.from_documents(documents, self.embeddings)

    def save_index(self) -> None:
        if self.vector_store:
            Path(FAISS_INDEX_DIR).mkdir(parents=True, exist_ok=True)
            self.vector_store.save_local(str(FAISS_INDEX_DIR))

    def load_index(self) -> bool:
        index_path = Path(FAISS_INDEX_DIR)
        if index_path.exists() and (index_path / "index.faiss").exists():
            self.vector_store = FAISS.load_local(
                str(FAISS_INDEX_DIR),
                self.embeddings,
                allow_dangerous_deserialization=True,
            )
            return True
        return False

    def index_exists(self) -> bool:
        index_path = Path(FAISS_INDEX_DIR)
        return index_path.exists() and (index_path / "index.faiss").exists()

    def similarity_search_with_scores(
        self, query: str, k: int = TOP_K
    ) -> List[Tuple[Document, float]]:
        if not self.vector_store:
            return []

        results = self.vector_store.similarity_search_with_score(query, k=k)

        scored_results = []
        for doc, l2_distance in results:
            relevance = max(0.0, min(1.0, 1.0 - (l2_distance / 2.0)))
            scored_results.append((doc, relevance))

        return scored_results

    def get_relevant_chunks(
        self,
        query: str,
        k: int = TOP_K,
        threshold: float = SIMILARITY_THRESHOLD,
    ) -> Tuple[List[Document], List[float], bool]:
        results = self.similarity_search_with_scores(query, k=k)

        relevant_docs = []
        scores = []
        for doc, score in results:
            if score >= threshold:
                relevant_docs.append(doc)
                scores.append(score)

        has_relevant = len(relevant_docs) > 0
        return relevant_docs, scores, has_relevant
