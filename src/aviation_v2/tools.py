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

        # Extract embeddings once for exact as-of dense scoring
        print("[V2] Extracting embeddings for exact as-of search...")
        n = self.faiss_index.ntotal
        if n > 0:
            self.all_embeddings = self.faiss_index.reconstruct_n(0, n).astype(np.float32)
        else:
            self.all_embeddings = np.zeros((0, 0), dtype=np.float32)
        print(f"[V2] Embeddings shape: {self.all_embeddings.shape}")

    def search_reports(
        self,
        query: str,
        query_metadata: dict,
        exclude_report_id: str,
        top_k: int = 5,
        allowed_report_ids: set[str] | None = None,
    ) -> list[dict]:
        if not query.strip():
            raise ValueError("Empty query")

        target_phase = query_metadata.get("phase")
        target_cat = query_metadata.get("aircraft_category")
        allowed_set = None if allowed_report_ids is None else (
            allowed_report_ids
            if isinstance(allowed_report_ids, set)
            else set(allowed_report_ids)
        )

        # 1. BM25 (exact as-of when filtered)
        if allowed_set is None:
            bm25_scores = self.index.score(query)
        else:
            mask = np.array(
                [c.report_id in allowed_set for c in self.chunks],
                dtype=bool,
            )
            if not mask.any():
                return []
            bm25_scores = self.index.score_with_filter(query, mask)

        bm25_ranked = []
        for c, s in zip(self.chunks, bm25_scores):
            if c.report_id != exclude_report_id and s > 0:
                if allowed_set is None or c.report_id in allowed_set:
                    bm25_ranked.append((c.chunk_id, s))
        bm25_ranked.sort(key=lambda x: -x[1])
        bm25_ranked = bm25_ranked[:self.config.bm25_top_k]

        # 2. Dense (exact as-of when filtered: dot product on eligible subset)
        query_emb = self.embed_model.encode(
            query, normalize_embeddings=True
        ).astype(np.float32)

        if allowed_set is None:
            D, I = self.faiss_index.search(
                np.array([query_emb]), self.config.dense_top_k
            )
            dense_ranked = []
            for i, dist in zip(I[0], D[0]):
                if i == -1:
                    continue
                meta = self.faiss_meta[i]
                if meta["report_id"] != exclude_report_id:
                    dense_ranked.append((meta["chunk_id"], float(dist)))
        else:
            eligible_idx = np.array(
                [
                    i
                    for i, m in enumerate(self.faiss_meta)
                    if m["report_id"] in allowed_set
                    and m["report_id"] != exclude_report_id
                ],
                dtype=np.int64,
            )
            if len(eligible_idx) == 0:
                dense_ranked = []
            else:
                eligible_emb = self.all_embeddings[eligible_idx]
                scores = eligible_emb @ query_emb  # (n_elig,)
                k = min(self.config.dense_top_k, len(eligible_idx))
                top_local = np.argpartition(-scores, k - 1)[:k]
                top_local = top_local[np.argsort(-scores[top_local])]
                dense_ranked = [
                    (
                        self.faiss_meta[int(eligible_idx[li])]["chunk_id"],
                        float(scores[li]),
                    )
                    for li in top_local
                ]

        # 3. RRF
        rrf_scores = {}
        BM25_WEIGHT = 1.5
        DENSE_WEIGHT = 0.5

        for rank, (chunk_id, _) in enumerate(bm25_ranked):
            rrf_scores[chunk_id] = rrf_scores.get(chunk_id, 0) + (BM25_WEIGHT / (60 + rank + 1))
        for rank, (chunk_id, _) in enumerate(dense_ranked):
            rrf_scores[chunk_id] = rrf_scores.get(chunk_id, 0) + (DENSE_WEIGHT / (60 + rank + 1))

        if not rrf_scores:
            return []

        # Soft metadata boost (unchanged)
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
                if phase_match and cat_match:
                    rrf_scores[chunk_id] += 0.01
                elif phase_match:
                    rrf_scores[chunk_id] += 0.005

        fused_candidates = sorted(rrf_scores.items(), key=lambda x: -x[1])[:20]

        # 4. Reranking
        rerank_pairs = [(query, self.chunks_dict[cid].text) for cid, _ in fused_candidates]
        if not rerank_pairs:
            return []
        rerank_scores = self.rerank_model.predict(rerank_pairs)

        reranked = []
        for (chunk_id, _), score in zip(fused_candidates, rerank_scores):
            c = self.chunks_dict[chunk_id]
            reranked.append({
                "chunk_id": c.chunk_id,
                "report_id": c.report_id,
                "score": float(score),
            })

        best_per_report = {}
        for item in reranked:
            rid = item["report_id"]
            if rid not in best_per_report or item["score"] > best_per_report[rid]["score"]:
                best_per_report[rid] = item

        return sorted(best_per_report.values(), key=lambda x: -x["score"])[:top_k]