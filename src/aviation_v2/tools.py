import numpy as np
from sentence_transformers import SentenceTransformer, CrossEncoder
from aviation_v1.tools import ReportTools
from .dense_index import build_dense_index

class HybridReportTools(ReportTools):
    def __init__(self, bm25_index, chunks, reports, report_metadata, config):
        super().__init__(bm25_index, chunks, reports)
        self.config = config
        self.report_metadata = report_metadata 
        
        self.faiss_index, self.faiss_meta = build_dense_index(chunks, config)
        
        print("[V2] Loading embedding & reranker models...")
        self.embed_model = SentenceTransformer(config.embedding_model)
        self.rerank_model = CrossEncoder(config.reranker_model)
        
        self.chunks_dict = {c.chunk_id: c for c in chunks}

    def search_reports(self, query: str, query_metadata: dict, exclude_report_id: str, top_k: int = 5) -> list[dict]:
        if not query.strip(): raise ValueError("Empty query")
        
        target_phase = query_metadata.get("phase")
        target_cat = query_metadata.get("aircraft_category")

        # 1. BM25 Search (без жесткого фильтра)
        bm25_scores = self.index.score(query)
        bm25_ranked = []
        for c, s in zip(self.chunks, bm25_scores):
            if c.report_id != exclude_report_id and s > 0:
                bm25_ranked.append((c.chunk_id, s))
        bm25_ranked.sort(key=lambda x: -x[1])
        bm25_ranked = bm25_ranked[:self.config.bm25_top_k]
        
        # 2. Dense Search (без жесткого фильтра)
        query_emb = self.embed_model.encode(query, normalize_embeddings=True)
        D, I = self.faiss_index.search(np.array([query_emb]), self.config.dense_top_k)
        
        dense_ranked = []
        for i, dist in zip(I[0], D[0]):
            if i == -1: continue
            meta = self.faiss_meta[i]
            if meta["report_id"] != exclude_report_id:
                dense_ranked.append((meta["chunk_id"], float(dist)))
                
        # 3. Reciprocal Rank Fusion
        rrf_scores = {}
        BM25_WEIGHT = 1.5
        DENSE_WEIGHT = 0.5
        
        for rank, (chunk_id, _) in enumerate(bm25_ranked):
            rrf_scores[chunk_id] = rrf_scores.get(chunk_id, 0) + (BM25_WEIGHT / (60 + rank + 1))
        for rank, (chunk_id, _) in enumerate(dense_ranked):
            rrf_scores[chunk_id] = rrf_scores.get(chunk_id, 0) + (DENSE_WEIGHT / (60 + rank + 1))
            
        # SOFT METADATA BOOST
        # Добавляем бонусные баллы к RRF, если метаданные совпадают
        if self.config.use_metadata_filtering:
            for chunk_id in rrf_scores:
                c = self.chunks_dict[chunk_id]
                meta = self.report_metadata.get(c.report_id, {})
                
                meta_phase = str(meta.get("phase", "")).lower()
                meta_cat = str(meta.get("category", "")).lower()
                q_phase = str(target_phase).lower() if target_phase else ""
                q_cat = str(target_cat).lower() if target_cat else ""
                
                phase_match = (not q_phase) or (q_phase in meta_phase)
                cat_match = (not q_cat) or (q_cat in meta_cat)
                
                # Математика RRF: 1/61 ≈ 0.016. Бонус 0.01 поднимет документ на ~10 позиций вверх.
                if phase_match and cat_match:
                    rrf_scores[chunk_id] += 0.01  # Сильный буст за оба совпадения
                elif phase_match:
                    rrf_scores[chunk_id] += 0.005 # Слабый буст только за фазу
                    
        fused_candidates = sorted(rrf_scores.items(), key=lambda x: -x[1])[:20]
        
        # 4. Reranking
        rerank_pairs = [(query, self.chunks_dict[cid].text) for cid, _ in fused_candidates]
        if not rerank_pairs: return []
            
        rerank_scores = self.rerank_model.predict(rerank_pairs)
        
        reranked = []
        for (chunk_id, _), score in zip(fused_candidates, rerank_scores):
            c = self.chunks_dict[chunk_id]
            reranked.append({"chunk_id": c.chunk_id, "report_id": c.report_id, "score": float(score)})
            
        best_per_report = {}
        for item in reranked:
            rid = item["report_id"]
            if rid not in best_per_report or item["score"] > best_per_report[rid]["score"]:
                best_per_report[rid] = item
                
        return sorted(best_per_report.values(), key=lambda x: -x["score"])[:top_k]