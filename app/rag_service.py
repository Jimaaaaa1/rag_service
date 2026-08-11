import asyncio
from typing import List

from langchain_classic.retrievers import ContextualCompressionRetriever, EnsembleRetriever
from langchain_community.cross_encoders import HuggingFaceCrossEncoder
from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document

from logger.logger import main_logger
from rag.config import EMBEDDING_DEVICE, EMBEDDING_MULTI_PROCESS, RERANKER_DEVICE, RERANKER_MODEL_NAME
from rag.score_Reranker import ScoreKeepingCrossEncoderReranker
from rag.structured_code_index import StructuredCodeIndex, merge_ranked_docs
from rag.vector_db import load_vector_db, resolve_torch_device


class RetrievalService:
    """Material document retrieval service for the Agent tool layer."""

    def __init__(self):
        main_logger.info(
            "[INFO] Retrieval model config. embedding_device=%s, embedding_multi_process=%s, reranker_device=%s",
            resolve_torch_device(EMBEDDING_DEVICE),
            EMBEDDING_MULTI_PROCESS,
            resolve_torch_device(RERANKER_DEVICE),
        )
        self.db = load_vector_db()
        self.docs = list(self.db.docstore._dict.values())
        self.code_index = StructuredCodeIndex(self.docs)
        self.hybrid_retriever = self._init_hybrid_retriever()

    def _init_hybrid_retriever(self, top_k_final: int = 3, top_k_recall: int = 20):
        try:
            vector_retriever = self.db.as_retriever(search_kwargs={"k": top_k_recall})
            if not self.docs:
                raise ValueError("Vectorstore is empty, cannot initialize BM25")

            bm25_retriever = BM25Retriever.from_documents(self.docs)
            bm25_retriever.k = top_k_recall
            ensemble_retriever = EnsembleRetriever(
                retrievers=[vector_retriever, bm25_retriever],
                weights=[0.6, 0.4],
            )

            cross_encoder = HuggingFaceCrossEncoder(
                model_name=RERANKER_MODEL_NAME,
                model_kwargs={"device": resolve_torch_device(RERANKER_DEVICE)},
            )
            compressor = ScoreKeepingCrossEncoderReranker(
                model=cross_encoder,
                top_n=top_k_final,
            )
            compression_retriever = ContextualCompressionRetriever(
                base_compressor=compressor,
                base_retriever=ensemble_retriever,
            )
            main_logger.info("[INFO] Hybrid Retriever with Reranker initialized successfully.")
            return compression_retriever
        except Exception as exc:
            main_logger.error(f"[ERROR] Failed to initialize Hybrid Retriever: {exc}")
            main_logger.info("[WARN] Falling back to simple vector retriever.")
            return self.db.as_retriever(search_kwargs={"k": top_k_final})

    async def get_sources(self, question: str, top_k: int = 3) -> List[Document]:
        """Run the complete retrieval flow and return processed documents."""
        loop = asyncio.get_running_loop()
        try:
            docs = await loop.run_in_executor(None, self._retrieve_sources, question, top_k)
            return self._process_docs_from_list(docs)
        except Exception as exc:
            main_logger.error(f"[ERROR] Retrieval failed: {exc}", exc_info=True)
            raise

    def _retrieve_sources(self, question: str, top_k: int = 3) -> List[Document]:
        code_docs = self.code_index.search(question, top_k=20)
        exact_code_docs = [
            doc for doc in code_docs
            if doc.metadata.get("code_index_match_level") == "exact"
        ]
        partial_code_docs = [
            doc for doc in code_docs
            if doc.metadata.get("code_index_match_level") != "exact"
        ]
        hybrid_docs = [
            StructuredCodeIndex.clone_without_code_metadata(doc)
            for doc in self.hybrid_retriever.invoke(question)
        ]
        exact_pdfs = {StructuredCodeIndex.pdf_name(doc) for doc in exact_code_docs}
        if not exact_code_docs and partial_code_docs:
            return merge_ranked_docs(
                partial_code_docs,
                hybrid_docs,
                top_k=top_k,
            )
        if len(exact_pdfs) <= 1:
            return merge_ranked_docs(
                exact_code_docs,
                hybrid_docs,
                partial_code_docs,
                top_k=top_k,
            )
        return merge_ranked_docs(
            hybrid_docs,
            exact_code_docs,
            partial_code_docs,
            top_k=top_k,
        )

    @staticmethod
    def _process_docs_from_list(docs: List[Document]) -> List[Document]:
        processed_docs = []
        for doc in docs:
            score = doc.metadata.get("relevance_score", 0.0)
            if isinstance(score, (float, int)):
                normalized_score = min(max(float(score), 0), 1)
                doc.metadata["relevance_score"] = f"{normalized_score:.0%}"
            elif isinstance(score, str) and score.strip():
                doc.metadata["relevance_score"] = score
            else:
                doc.metadata["relevance_score"] = "0%"
            processed_docs.append(doc)
        return processed_docs


rag_service = RetrievalService()
