import json
import faiss
import numpy as np
import torch
from sentence_transformers import SentenceTransformer

def build_dense_index(chunks, config):
    if config.faiss_index_path.exists() and config.faiss_metadata_path.exists():
        print("[V2] FAISS index already exists. Loading...")
        return faiss.read_index(str(config.faiss_index_path)), json.loads(config.faiss_metadata_path.read_text())

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[V2] Building FAISS index with {config.embedding_model} on {device.upper()}...")
    
    model = SentenceTransformer(config.embedding_model, device=device)
    texts = [c.text for c in chunks]
    
    if device == "cuda":
        embeddings = model.encode(
            texts, batch_size=128, show_progress_bar=True, 
            convert_to_numpy=True, normalize_embeddings=True
        )
    else:

        print("[V2] Using multiprocessing for CPU embedding generation...")
        pool = model.start_multi_process_pool()
        embeddings = model.encode_multi_process(
            texts, pool, batch_size=64, normalize_embeddings=True
        )
        model.stop_multi_process_pool(pool)
    
    # FAISS Index
    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings)
    
    config.faiss_index_path.parent.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(config.faiss_index_path))
    
    metadata = [{"chunk_id": c.chunk_id, "report_id": c.report_id} for c in chunks]
    config.faiss_metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
    return index, metadata