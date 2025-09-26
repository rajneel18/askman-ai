import os
import glob
import pickle
from pathlib import Path
from typing import List, Dict, Optional, Tuple
from models import get_embedding_model
import numpy as np
from sentence_transformers import SentenceTransformer
from tqdm import tqdm
import faiss

DEFAULT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
CHUNK_SIZE = 1000        # characters per chunk
CHUNK_OVERLAP = 200      # overlapping chars


def _read_text_files(root_dir: str) -> List[Tuple[str, str]]:
    """Return list of (source_path, text) for .txt files under root_dir."""
    files = glob.glob(os.path.join(root_dir, "**", "*.txt"), recursive=True)
    docs = []
    for f in files:
        try:
            with open(f, "r", encoding="utf-8", errors="ignore") as fh:
                text = fh.read().strip()
                if text:
                    docs.append((f, text))
        except Exception:
            continue
    return docs


def _chunk_text(text: str, size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> List[str]:
    """Naive character-based chunking with overlap."""
    if len(text) <= size:
        return [text]
    chunks = []
    start = 0
    while start < len(text):
        end = start + size
        chunks.append(text[start:end])
        if end >= len(text):
            break
        start = end - overlap
    return chunks


class LocalVectorStore:
    """
    Minimal wrapper around FAISS index and metadata.

    metadata: list of dicts { 'source': path, 'text': chunk_text, 'id': idx }
    """

    def __init__(self, index: faiss.Index, metadata: List[Dict], dim: int):
        self.index = index
        self.metadata = metadata
        self.dim = dim

    def similarity_search(self, query_embedding: List[float], top_k: int = 4) -> List[Dict]:
        """Return top_k metadata items with scores. query_embedding should be numpy float32 vector (dim,)."""
        qe = np.array(query_embedding, dtype=np.float32).reshape(1, -1)
        # If index was built for normalized cosine via inner product, ensure normalization
        faiss.normalize_L2(qe)
        D, I = self.index.search(qe, top_k)
        results = []
        for score, idx in zip(D[0], I[0]):
            if idx < 0 or idx >= len(self.metadata):
                continue
            item = dict(self.metadata[idx])  # shallow copy
            item["score"] = float(score)
            results.append(item)
        return results


def create_vector_store(docs_path: str, db_path: str, model_name: str = DEFAULT_MODEL) -> None:
    """
    Read text files, chunk them, embed them with sentence-transformers, build FAISS index,
    and save index + metadata to db_path.
    """
    docs = _read_text_files(docs_path)
    if not docs:
        raise RuntimeError(f"No .txt files found under {docs_path}")

    print(f"Found {len(docs)} files. Chunking and embedding...")

    model = get_embedding_model()
    model.max_seq_length = 512  # safe default for many transformers

    chunks = []
    metadata = []
    for source_path, text in docs:
        cks = _chunk_text(text)
        for c in cks:
            metadata.append({"source": source_path, "text": c})
            chunks.append(c)

    # Embed in batches
    batch_size = 64
    embeddings = []
    for i in tqdm(range(0, len(chunks), batch_size), desc="Embedding"):
        batch = chunks[i : i + batch_size]
        emb = model.encode(batch, show_progress_bar=False, convert_to_numpy=True)
        embeddings.append(emb)
    embeddings = np.vstack(embeddings).astype("float32")
    dim = embeddings.shape[1]

    # Normalize vectors for cosine similarity and use IndexFlatIP
    faiss.normalize_L2(embeddings)

    index = faiss.IndexFlatIP(dim)  # inner product on normalized vectors == cosine similarity
    index.add(embeddings)

    # prepare output folder
    db_path = Path(db_path)
    db_path.mkdir(parents=True, exist_ok=True)

    faiss.write_index(index, str(db_path / "faiss.index"))
    with open(db_path / "metadata.pkl", "wb") as fh:
        pickle.dump(metadata, fh)

    # save simple index info
    with open(db_path / "index_info.pkl", "wb") as fh:
        pickle.dump({"dim": dim, "model_name": model_name}, fh)

    print(f"Saved FAISS index and metadata to {db_path}")


def load_vector_store(db_path: str) -> Optional[LocalVectorStore]:
    """
    Load FAISS index + metadata from db_path and return LocalVectorStore.
    """
    db_path = Path(db_path)
    idx_file = db_path / "faiss.index"
    meta_file = db_path / "metadata.pkl"
    info_file = db_path / "index_info.pkl"

    if not idx_file.exists() or not meta_file.exists() or not info_file.exists():
        print("Vector store files missing. Please run --create-db first.")
        return None

    index = faiss.read_index(str(idx_file))
    with open(meta_file, "rb") as fh:
        metadata = pickle.load(fh)
    with open(info_file, "rb") as fh:
        info = pickle.load(fh)

    return LocalVectorStore(index=index, metadata=metadata, dim=info["dim"])


def embed_query_local(query: str, model_name: str = DEFAULT_MODEL) -> List[float]:
    """Return a normalized embedding (numpy array) for the query using sentence-transformers."""
    model = get_embedding_model()
    emb = model.encode([query], convert_to_numpy=True)[0].astype("float32")
    faiss.normalize_L2(emb.reshape(1, -1))
    return emb
