"""V2 config"""
from dataclasses import dataclass
from pathlib import Path
from aviation_v1.config import V1Config

@dataclass(frozen=True)
class V2Config(V1Config):
    output_dir: Path = Path("outputs/v2")
    
    # Retrieval settings
    bm25_top_k: int = 20
    dense_top_k: int = 20
    top_k: int = 5     

    use_metadata_filtering: bool = True  
    
    # Models
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    #embedding_model: str ="all-MiniLM-L6-v2"
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    
    # FAISS cache paths
    #faiss_index_path: Path = Path("outputs/v2/faiss.index")
    #faiss_metadata_path: Path = Path("outputs/v2/faiss_metadata.json")