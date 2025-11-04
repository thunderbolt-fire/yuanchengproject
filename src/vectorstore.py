import os
from typing import List, Dict, Any, Optional
import chromadb
from chromadb.api.models.Collection import Collection

from .config import get_persistence_dir
from .llm_client import LLMClient


class ChromaVectorStore:
    """
    向量存储类，使用 Chroma 持久化向量数据库来管理文档的嵌入向量和元数据。

    参数:
        collection_name (str): 向量数据库中的集合名称，默认为 "documents"。
        persist_directory (Optional[str]): 数据持久化目录路径，若未提供则使用默认路径。
        embedding_client (Optional[LLMClient]): 用于生成嵌入向量的客户端实例，若未提供则创建默认实例。
    """

    def __init__(self, collection_name: str = "documents", persist_directory: Optional[str] = None, embedding_client: Optional[LLMClient] = None):
        # 初始化持久化目录并确保其存在
        self.persist_directory = persist_directory or get_persistence_dir()
        os.makedirs(self.persist_directory, exist_ok=True)

        # 初始化 Chroma 持久化客户端
        self._client = chromadb.PersistentClient(path=self.persist_directory)
        
        # 初始化嵌入向量生成客户端（用于调用 embedding 模型）
        self._embedding_client = embedding_client or LLMClient()

        # 获取或创建指定名称的集合
        self._collection: Collection = self._client.get_or_create_collection(name=collection_name)

    def add_texts(self, texts: List[str], metadatas: Optional[List[Dict[str, Any]]] = None, ids: Optional[List[str]] = None, embedding_model: Optional[str] = None, dimensions: Optional[int] = None, encoding_format: Optional[str] = None) -> None:
        """
        将文本列表添加到向量数据库中，并为其生成嵌入向量。

        参数:
            texts (List[str]): 要添加的文本列表。
            metadatas (Optional[List[Dict[str, Any]]]): 每个文档对应的元数据列表。
            ids (Optional[List[str]]): 每个文档的唯一标识符列表，若未提供则自动生成。
            embedding_model (Optional[str]): 使用的嵌入模型名称。
            dimensions (Optional[int]): 嵌入向量的维度。
            encoding_format (Optional[str]): 嵌入编码格式。
        """
        if not texts:
            return

        # 生成文本的嵌入向量
        embeddings = self._embedding_client.embed(texts, model=embedding_model, dimensions=dimensions, encoding_format=encoding_format)

        # 若未提供 ID 则自动生成
        use_ids = ids or [f"doc-{i}" for i in range(len(texts))]

        # 将文档、嵌入向量、元数据和 ID 添加到集合中
        self._collection.add(documents=texts, embeddings=embeddings, metadatas=metadatas, ids=use_ids)

    def similarity_search(self, query: str, k: int = 5, embedding_model: Optional[str] = None, dimensions: Optional[int] = None, encoding_format: Optional[str] = None) -> List[Dict[str, Any]]:
        """
        根据查询文本进行相似性搜索，返回最相似的文档。

        参数:
            query (str): 查询文本。
            k (int): 返回最相似文档的数量，默认为 5。
            embedding_model (Optional[str]): 使用的嵌入模型名称。
            dimensions (Optional[int]): 嵌入向量的维度。
            encoding_format (Optional[str]): 嵌入编码格式。

        返回:
            List[Dict[str, Any]]: 包含相似文档信息的列表，每个元素包含 id、document、metadata 和 distance。
        """
        # 生成查询文本的嵌入向量
        query_vec = self._embedding_client.embed([query], model=embedding_model, dimensions=dimensions, encoding_format=encoding_format)[0]

        # 在集合中查询最相似的文档
        results = self._collection.query(query_embeddings=[query_vec], n_results=k)

        # 构造返回结果列表
        out: List[Dict[str, Any]] = []
        for i in range(len(results.get("ids", [[]])[0])):
            out.append(
                {
                    "id": results["ids"][0][i],
                    "document": results["documents"][0][i],
                    "metadata": results.get("metadatas", [[None]])[0][i],
                    "distance": results.get("distances", [[None]])[0][i],
                }
            )
        return out


