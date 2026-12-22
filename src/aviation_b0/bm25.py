"""BM25 chunk-level index and scoring."""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass

import numpy as np
from scipy import sparse


TOKEN_PATTERN = re.compile(r"[A-Za-z0-9]+")


def tokenize(text: str) -> list[str]:
    """Lowercase regex tokenization for BM25."""
    return [tok.lower() for tok in TOKEN_PATTERN.findall(text)]


@dataclass
class BM25Index:
    """Sparse BM25 index over text documents."""

    vocabulary: dict[str, int]
    doc_term_matrix_csr: sparse.csr_matrix
    doc_term_matrix_csc: sparse.csc_matrix
    doc_lengths: np.ndarray
    avg_doc_length: float
    idf: np.ndarray
    k1: float
    b: float

    @classmethod
    def build(cls, documents: list[str], k1: float = 1.5, b: float = 0.75) -> "BM25Index":
        """Build a BM25 index from plain text documents."""
        vocabulary: dict[str, int] = {}
        rows: list[int] = []
        cols: list[int] = []
        data: list[float] = []
        doc_lengths = np.zeros(len(documents), dtype=np.float64)

        for row_idx, text in enumerate(documents):
            tokens = tokenize(text)
            doc_lengths[row_idx] = len(tokens)
            term_counts = Counter(tokens)
            for term, tf in term_counts.items():
                if term not in vocabulary:
                    vocabulary[term] = len(vocabulary)
                col_idx = vocabulary[term]
                rows.append(row_idx)
                cols.append(col_idx)
                data.append(float(tf))

        matrix = sparse.csr_matrix(
            (data, (rows, cols)),
            shape=(len(documents), len(vocabulary)),
            dtype=np.float64,
        )
        matrix_csc = matrix.tocsc()

        doc_freq = np.asarray((matrix > 0).sum(axis=0)).ravel()
        n_docs = float(len(documents))
        idf = np.log1p((n_docs - doc_freq + 0.5) / (doc_freq + 0.5))

        avg_len = float(doc_lengths.mean()) if len(doc_lengths) else 0.0

        return cls(
            vocabulary=vocabulary,
            doc_term_matrix_csr=matrix,
            doc_term_matrix_csc=matrix_csc,
            doc_lengths=doc_lengths,
            avg_doc_length=avg_len,
            idf=idf.astype(np.float64),
            k1=float(k1),
            b=float(b),
        )

    def score(self, query_text: str) -> np.ndarray:
        """Score all documents against query text with BM25."""
        scores = np.zeros(self.doc_term_matrix_csr.shape[0], dtype=np.float64)
        query_tokens = tokenize(query_text)
        if not query_tokens or self.doc_term_matrix_csr.shape[0] == 0:
            return scores
        if self.avg_doc_length <= 0:
            return scores

        query_tf = Counter(query_tokens)
        denom_doc_len = self.k1 * (
            1.0 - self.b + self.b * (self.doc_lengths / self.avg_doc_length)
        )

        for term, qtf in query_tf.items():
            term_idx = self.vocabulary.get(term)
            if term_idx is None:
                continue
            col = self.doc_term_matrix_csc.getcol(term_idx)
            if col.nnz == 0:
                continue
            doc_indices = col.indices
            tf_values = col.data
            numer = tf_values * (self.k1 + 1.0)
            denom = tf_values + denom_doc_len[doc_indices]
            scores[doc_indices] += float(qtf) * self.idf[term_idx] * (numer / denom)

        return scores
    
    def score_with_filter(
        self, query_text: str, allowed_mask: np.ndarray
    ) -> np.ndarray:
        # Score with BM25 restricted to allowed_mask subset.
        n_total = self.doc_term_matrix_csr.shape[0]
        scores = np.zeros(n_total, dtype=np.float64)

        allowed_idx = np.where(allowed_mask)[0]
        if len(allowed_idx) == 0 or n_total == 0:
            return scores

        sub_matrix = self.doc_term_matrix_csr[allowed_idx]
        sub_doc_lengths = self.doc_lengths[allowed_idx]
        n_docs = float(len(allowed_idx))

        doc_freq = np.asarray((sub_matrix > 0).sum(axis=0)).ravel()
        idf = np.log1p((n_docs - doc_freq + 0.5) / (doc_freq + 0.5))

        avg_len = float(sub_doc_lengths.mean())
        if avg_len <= 0:
            return scores

        query_tokens = tokenize(query_text)
        if not query_tokens:
            return scores

        query_tf = Counter(query_tokens)
        denom_doc_len = self.k1 * (
            1.0 - self.b + self.b * (sub_doc_lengths / avg_len)
        )
        sub_csc = sub_matrix.tocsc()

        sub_scores = np.zeros(len(allowed_idx), dtype=np.float64)
        for term, qtf in query_tf.items():
            term_idx = self.vocabulary.get(term)
            if term_idx is None:
                continue
            col = sub_csc.getcol(term_idx)
            if col.nnz == 0:
                continue
            sub_doc_idx = col.indices
            tf_values = col.data
            numer = tf_values * (self.k1 + 1.0)
            denom = tf_values + denom_doc_len[sub_doc_idx]
            sub_scores[sub_doc_idx] += (
                float(qtf) * idf[term_idx] * (numer / denom)
            )

        scores[allowed_idx] = sub_scores
        return scores


def bm25_score_single_term(
    tf: float, df: float, n_docs: float, doc_len: float, avg_doc_len: float, k1: float, b: float
) -> float:
    """Reference BM25 formula helper for tests and debugging."""
    idf = math.log1p((n_docs - df + 0.5) / (df + 0.5))
    numer = tf * (k1 + 1.0)
    denom = tf + k1 * (1.0 - b + b * (doc_len / avg_doc_len))
    return idf * (numer / denom)

