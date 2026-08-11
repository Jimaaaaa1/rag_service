from langchain_classic.retrievers.document_compressors import CrossEncoderReranker
from langchain_core.documents import Document
from typing import Sequence, List
import operator


class ScoreKeepingCrossEncoderReranker(CrossEncoderReranker):
    """
    修改版的 CrossEncoderReranker，会将相关性分数写入 document.metadata['relevance_score']
    """

    def compress_documents(
            self,
            documents: Sequence[Document],
            query: str,
            callbacks=None,  # 简化参数以兼容不同版本
    ) -> Sequence[Document]:
        if not documents:
            return []

        # 1. 计算分数 (调用底层模型的 score 方法)
        # self.model.score 期望输入格式为 [(query, doc_content), ...]
        pairs = [(query, doc.page_content) for doc in documents]
        scores = self.model.score(pairs)

        # 2. 将分数和文档打包
        docs_with_scores = list(zip(documents, scores))

        # 3. 按分数降序排序
        result = sorted(docs_with_scores, key=operator.itemgetter(1), reverse=True)

        # 4. 截取 Top-N，并将分数写入 metadata
        final_docs = []
        for doc, score in result[: self.top_n]:
            doc.metadata["relevance_score"] = float(score)
            final_docs.append(doc)

        return final_docs
