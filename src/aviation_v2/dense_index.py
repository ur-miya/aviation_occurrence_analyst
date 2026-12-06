import json
import faiss
import numpy as np
from pathlib import Path
from sentence_transformers import SentenceTransformer
from tqdm import tqdm
import pickle

def build_dense_index(chunks, config):
    #index_path = config.faiss_index_path
    #meta_path = config.faiss_metadata_path
    #checkpoint_path = config.faiss_index_path.parent / "embeddings_checkpoint.npy"
    index_path = config.output_dir / "faiss.index"
    meta_path = config.output_dir / "faiss_metadata.json"
    checkpoint_path = config.output_dir / "embeddings_checkpoint.npy"

    if index_path.exists() and meta_path.exists():
        print("[V2] FAISS index already exists. Loading...")
        return faiss.read_index(str(index_path)), json.loads(meta_path.read_text())
    
    print(f"[V2] Building FAISS index with {config.embedding_model}...")
    model = SentenceTransformer(config.embedding_model)
    texts = [c.text for c in chunks]
    total_chunks = len(texts)
    
    # Checkpoint
    start_idx = 0
    all_embeddings = []
    
    if checkpoint_path.exists():
        print("[V2] Found checkpoint, resuming...")
        with open(checkpoint_path, 'rb') as f:
            checkpoint = pickle.load(f)
            start_idx = checkpoint['last_index']
            all_embeddings = checkpoint['embeddings']
            print(f"[V2] Resuming from chunk {start_idx}/{total_chunks}")
    
    batch_size = 2000
    remaining_texts = texts[start_idx:]
    
    pbar = tqdm(total=total_chunks, initial=start_idx, desc="Embedding Chunks", unit="chunk")
    
    try:
        for i in range(0, len(remaining_texts), batch_size):
            batch = remaining_texts[i:i+batch_size]
            
            emb = model.encode(
                batch, 
                batch_size=64, 
                show_progress_bar=False, 
                convert_to_numpy=True, 
                normalize_embeddings=True
            )
            all_embeddings.append(emb)
            
            pbar.update(len(batch))
            start_idx += len(batch)

            checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
            with open(checkpoint_path, 'wb') as f:
                pickle.dump({
                    'last_index': start_idx,
                    'embeddings': all_embeddings
                }, f)
                
    except KeyboardInterrupt:
        pbar.close()
        print("\n[V2] Interrupted! Progress saved. Rerun the script to continue.")
        return None, None
    
    pbar.close()
    
    print("[V2] All chunks encoded. Building FAISS index...")
    final_embeddings = np.vstack(all_embeddings)
    
    index = faiss.IndexFlatIP(final_embeddings.shape[1])
    index.add(final_embeddings)
    
    faiss.write_index(index, str(index_path))
    
    metadata = [{"chunk_id": c.chunk_id, "report_id": c.report_id} for c in chunks]
    meta_path.write_text(json.dumps(metadata), encoding="utf-8")
    
    if checkpoint_path.exists():
        checkpoint_path.unlink()
        
    print("[V2] FAISS index saved successfully.")
    return index, metadata