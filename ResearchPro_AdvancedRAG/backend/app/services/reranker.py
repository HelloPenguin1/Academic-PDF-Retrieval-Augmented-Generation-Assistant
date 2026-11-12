from langchain.retrievers import ContextualCompressionRetriever
from langchain.retrievers.document_compressors import CrossEncoderReranker
from langchain_community.cross_encoders import HuggingFaceCrossEncoder

import logging
from typing import Sequence

from langchain_core.documents import Document
from langchain_core.callbacks import Callbacks

logger = logging.getLogger(__name__)


class LoggingCrossEncoderReranker(CrossEncoderReranker):

    def compress_documents(
        self,
        documents: Sequence[Document],
        query: str,
        callbacks: Callbacks = None,
    ) -> Sequence[Document]:

        # Score every candidate before applying top_n
        scores = self.model.score([
            (query, doc.page_content)
            for doc in documents
        ])

        # Sort by relevance score, highest first
        ranked_docs = sorted(
            zip(documents, scores),
            key=lambda x: float(x[1]),
            reverse=True
        )

        logger.info(
            "CROSS-ENCODER RANKING | Candidates: %d | Final top_n: %d",
            len(ranked_docs),
            self.top_n
        )

        # Log every candidate, including documents that will be discarded
        for rank, (doc, score) in enumerate(ranked_docs, start=1):

            metadata = doc.metadata or {}

            source = metadata.get("source", "Unknown")
            heading = metadata.get(
                "headings",
                metadata.get("heading", "Unknown")
            )

            content = " ".join(doc.page_content.split())[:180]

            logger.info(
                "RERANK | Rank: %02d | Score: %.5f | Source: %s | Heading: %s | Content: %s",
                rank,
                float(score),
                source,
                heading,
                content
            )

        # Preserve the original top_n behaviour
        return [
            doc for doc, score in ranked_docs[:self.top_n]
        ]



class ReRanker_Model:
    def __init__(self, encoderModel):
        self.rerankermodel = HuggingFaceCrossEncoder(model_name=encoderModel)
        self.compression_retriever = None

    def create_compression_retriever(self, retriever):
        compressor = LoggingCrossEncoderReranker(model=self.rerankermodel, top_n=10) #changed from cross encoder
        self.compression_retriever = ContextualCompressionRetriever(
            base_compressor=compressor, base_retriever=retriever
        )

        return self.compression_retriever
