import os, sys
sys.path.append(os.path.dirname(os.path.dirname(__file__)))
from src.vectorstore import ChromaVectorStore
from src.config import LLMConfig


def main():
    store = ChromaVectorStore(collection_name="demo")
    
    
    docs = [
        "阿里云位于杭州，是中国领先的云计算服务商。",
        "OpenAI 是一家人工智能研究与部署公司。",
        "今天天气不錯，適合出去散步。",
    ]
    metas = [
        {"source": "cn-wiki"},
        {"source": "en-news"},
        {"source": "weather"},
    ]
    ids = ["d1", "d2", "d3"]

    store.add_texts(docs, metadatas=metas, ids=ids)
    print("Added documents to ChromaDB.")

    query = "杭州的雲計算公司是誰？"
    results = store.similarity_search(query, k=2)
    print("\nTop matches:")
    for r in results:
        print(f"- id={r['id']}, distance={r['distance']}, doc={r['document']}")


if __name__ == "__main__":
    main()


