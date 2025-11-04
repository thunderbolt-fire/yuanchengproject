import os, sys
sys.path.append(os.path.dirname(os.path.dirname(__file__)))
import argparse
from typing import List, Dict
from dotenv import load_dotenv, find_dotenv
from src.vectorstore import ChromaVectorStore


def chunk_text(text: str, chunk_size: int = 800, chunk_overlap: int = 100) -> List[str]:
    if chunk_size <= 0:
        return [text]
    if chunk_overlap >= chunk_size:
        chunk_overlap = max(0, chunk_size // 4)
    chunks: List[str] = []
    start = 0
    length = len(text)
    while start < length:
        end = min(start + chunk_size, length)
        chunks.append(text[start:end])
        if end == length:
            break
        start = end - chunk_overlap
    return chunks


def main():
    _ = load_dotenv(find_dotenv(".env"), override=False) or load_dotenv(find_dotenv("local.env"), override=False)

    parser = argparse.ArgumentParser(description="Ingest a TXT file into Chroma with embeddings")
    parser.add_argument("--file", required=True, help="Path to the .txt file")
    parser.add_argument("--collection", default="documents", help="Chroma collection name")
    parser.add_argument("--chunk_size", type=int, default=800, help="Chunk size in characters")
    parser.add_argument("--chunk_overlap", type=int, default=100, help="Chunk overlap in characters")
    parser.add_argument("--query", default=None, help="Optional similarity query after ingest")
    args = parser.parse_args()

    file_path = args.file
    if not os.path.isfile(file_path):
        raise FileNotFoundError(f"File not found: {file_path}")

    with open(file_path, "r", encoding="utf-8") as f:
        content = f.read()

    chunks = chunk_text(content, chunk_size=args.chunk_size, chunk_overlap=args.chunk_overlap)
    metadatas: List[Dict[str, str]] = [
        {"source": os.path.abspath(file_path), "chunk_id": str(i)} for i in range(len(chunks))
    ]
    ids = [f"{os.path.basename(file_path)}-chunk-{i}" for i in range(len(chunks))]

    store = ChromaVectorStore(collection_name=args.collection)
    store.add_texts(chunks, metadatas=metadatas, ids=ids)
    print(f"Ingested {len(chunks)} chunks into collection '{args.collection}'.")

    if args.query:
        results = store.similarity_search(args.query, k=3)
        print("\nTop matches:")
        for r in results:
            print(f"- id={r['id']}, distance={r['distance']}, snippet={r['document'][:80]}...")


if __name__ == "__main__":
    main()


