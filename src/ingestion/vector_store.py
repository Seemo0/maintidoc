import json
import re
import numpy as np
import psycopg
from pgvector.psycopg import register_vector
from rank_bm25 import BM25Okapi

from src.config import CLIP_EMBED_DIM, FALLBACK_DIR, PGVECTOR_URL, TEXT_EMBED_DIM
from src.ingestion.image_processor import embed_images_clip, embed_query_clip, embed_texts
from src.ingestion.pdf_parser import ExtractedChunk, ExtractedImage
from src.retrieval.reranker import reciprocal_rank_fusion, rerank_passages


class MultimodalStore:
    """Stockage vectoriel multimodal sur PGVector avec repli local automatique."""

    def __init__(self, pg_url: str = PGVECTOR_URL):
        self.pg_url = pg_url
        self.backend = "pgvector"
        self._check_pg()

    def _check_pg(self) -> None:
        try:
            with psycopg.connect(self.pg_url, connect_timeout=2) as conn:
                conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
                register_vector(conn)
                conn.execute(
                    f"""
                    CREATE TABLE IF NOT EXISTS text_chunks (
                        id SERIAL PRIMARY KEY,
                        source TEXT NOT NULL,
                        page INT NOT NULL,
                        chunk_type TEXT NOT NULL,
                        content TEXT NOT NULL,
                        embedding vector({TEXT_EMBED_DIM}) NOT NULL
                    )
                    """
                )
                conn.execute(
                    f"""
                    CREATE TABLE IF NOT EXISTS image_chunks (
                        id SERIAL PRIMARY KEY,
                        source TEXT NOT NULL,
                        page INT NOT NULL,
                        image_path TEXT NOT NULL,
                        description TEXT NOT NULL,
                        embedding vector({CLIP_EMBED_DIM}) NOT NULL
                    )
                    """
                )
                conn.commit()
            self.backend = "pgvector"
        except Exception:
            self.backend = "local_fallback"

    def index_document(self, chunks: list[ExtractedChunk], images: list[ExtractedImage]) -> dict:
        text_vecs = embed_texts([c.content for c in chunks])
        img_vecs = embed_images_clip([im.image_path for im in images])

        # Indexer aussi les descriptions d'images dans les chunks textuels pour la recherche hybride
        caption_chunks = [
            ExtractedChunk(
                content=im.context_text,
                chunk_type="image_caption",
                source=im.source,
                page=im.page,
            )
            for im in images
        ]
        if caption_chunks:
            cap_vecs = embed_texts([c.content for c in caption_chunks])
            all_chunks = chunks + caption_chunks
            all_text_vecs = np.vstack([text_vecs, cap_vecs]) if len(text_vecs) else cap_vecs
        else:
            all_chunks = chunks
            all_text_vecs = text_vecs

        source_names = sorted({c.source for c in all_chunks} | {im.source for im in images})

        if self.backend == "pgvector":
            with psycopg.connect(self.pg_url) as conn:
                register_vector(conn)
                for src in source_names:
                    conn.execute("DELETE FROM text_chunks WHERE source = %s", (src,))
                    conn.execute("DELETE FROM image_chunks WHERE source = %s", (src,))
                for chunk, vec in zip(all_chunks, all_text_vecs):
                    conn.execute(
                        "INSERT INTO text_chunks (source, page, chunk_type, content, embedding) VALUES (%s, %s, %s, %s, %s)",
                        (chunk.source, chunk.page, chunk.chunk_type, chunk.content, vec.tolist()),
                    )
                for im, vec in zip(images, img_vecs):
                    conn.execute(
                        "INSERT INTO image_chunks (source, page, image_path, description, embedding) VALUES (%s, %s, %s, %s, %s)",
                        (im.source, im.page, im.image_path, im.context_text, vec.tolist()),
                    )
                conn.commit()
        else:
            self._save_fallback(source_names, all_chunks, all_text_vecs, images, img_vecs)

        return {
            "backend": self.backend,
            "text_chunks": len(all_chunks),
            "images": len(images),
        }

    def _save_fallback(self, source_names, chunks, text_vecs, images, img_vecs):
        meta_path = FALLBACK_DIR / "metadata.json"
        vecs_path = FALLBACK_DIR / "vectors.npz"

        existing = {"text": [], "images": []}
        existing_tv = np.empty((0, TEXT_EMBED_DIM), dtype=np.float32)
        existing_iv = np.empty((0, CLIP_EMBED_DIM), dtype=np.float32)

        if meta_path.exists() and vecs_path.exists():
            old_meta = json.loads(meta_path.read_text(encoding="utf-8"))
            old_npz = np.load(vecs_path)
            keep_t = [i for i, m in enumerate(old_meta["text"]) if m["source"] not in source_names]
            keep_i = [i for i, m in enumerate(old_meta["images"]) if m["source"] not in source_names]
            existing["text"] = [old_meta["text"][i] for i in keep_t]
            existing["images"] = [old_meta["images"][i] for i in keep_i]
            if keep_t:
                existing_tv = old_npz["text_vecs"][keep_t]
            if keep_i:
                existing_iv = old_npz["img_vecs"][keep_i]

        new_text_meta = [
            {"source": c.source, "page": c.page, "chunk_type": c.chunk_type, "content": c.content}
            for c in chunks
        ]
        new_img_meta = [
            {"source": im.source, "page": im.page, "image_path": im.image_path, "description": im.context_text}
            for im in images
        ]

        merged_meta = {
            "text": existing["text"] + new_text_meta,
            "images": existing["images"] + new_img_meta,
        }
        merged_tv = np.vstack([existing_tv, text_vecs]) if len(text_vecs) else existing_tv
        merged_iv = np.vstack([existing_iv, img_vecs]) if len(img_vecs) else existing_iv

        meta_path.write_text(json.dumps(merged_meta, indent=2, ensure_ascii=False), encoding="utf-8")
        np.savez(vecs_path, text_vecs=merged_tv, img_vecs=merged_iv)

    def search_text(self, query: str, k: int = 4) -> list[dict]:
        q_vec = embed_texts([query])[0]
        if self.backend == "pgvector":
            with psycopg.connect(self.pg_url) as conn:
                register_vector(conn)
                rows = conn.execute(
                    """
                    SELECT source, page, chunk_type, content, 1 - (embedding <=> %s::vector) AS score
                    FROM text_chunks
                    ORDER BY embedding <=> %s::vector
                    LIMIT %s
                    """,
                    (q_vec.tolist(), q_vec.tolist(), k),
                ).fetchall()
            return [
                {"source": r[0], "page": r[1], "chunk_type": r[2], "content": r[3], "score": float(r[4])}
                for r in rows
            ]

        meta_path = FALLBACK_DIR / "metadata.json"
        vecs_path = FALLBACK_DIR / "vectors.npz"
        if not meta_path.exists() or not vecs_path.exists():
            return []
        meta = json.loads(meta_path.read_text(encoding="utf-8"))["text"]
        vecs = np.load(vecs_path)["text_vecs"]
        if len(vecs) == 0:
            return []
        scores = vecs @ q_vec
        top_idx = np.argsort(scores)[::-1][:k]
        return [{**meta[i], "score": float(scores[i])} for i in top_idx]

    def _all_text_chunks(self) -> list[dict]:
        if self.backend == "pgvector":
            with psycopg.connect(self.pg_url) as conn:
                rows = conn.execute("SELECT source, page, chunk_type, content FROM text_chunks").fetchall()
            return [{"source": r[0], "page": r[1], "chunk_type": r[2], "content": r[3]} for r in rows]
        meta_path = FALLBACK_DIR / "metadata.json"
        if not meta_path.exists():
            return []
        return json.loads(meta_path.read_text(encoding="utf-8")).get("text", [])

    def search_bm25(self, query: str, k: int = 6) -> list[dict]:
        chunks = self._all_text_chunks()
        if not chunks:
            return []
        tokenized_corpus = [re.findall(r"\w+", c["content"].lower()) for c in chunks]
        bm25 = BM25Okapi(tokenized_corpus)
        q_tokens = re.findall(r"\w+", query.lower())
        scores = bm25.get_scores(q_tokens)
        top_idx = np.argsort(scores)[::-1][:k]
        return [{**chunks[i], "score": float(scores[i])} for i in top_idx if scores[i] > 0]

    def search_hybrid(self, query: str, k: int = 4, use_reranker: bool = True) -> list[dict]:
        dense_hits = self.search_text(query, k=max(k * 2, 6))
        bm25_hits = self.search_bm25(query, k=max(k * 2, 6))
        fused = reciprocal_rank_fusion(dense_hits, bm25_hits, top_k=max(k * 2, 8))
        if use_reranker:
            return rerank_passages(query, fused, top_k=k)
        return fused[:k]

    def search_images_by_image(self, image_path: str, k: int = 3) -> list[dict]:
        q_vec = embed_images_clip([image_path])[0]
        if self.backend == "pgvector":
            with psycopg.connect(self.pg_url) as conn:
                register_vector(conn)
                rows = conn.execute(
                    """
                    SELECT source, page, image_path, description, 1 - (embedding <=> %s::vector) AS score
                    FROM image_chunks
                    ORDER BY embedding <=> %s::vector
                    LIMIT %s
                    """,
                    (q_vec.tolist(), q_vec.tolist(), k),
                ).fetchall()
            return [
                {"source": r[0], "page": r[1], "image_path": r[2], "description": r[3], "score": float(r[4])}
                for r in rows
            ]

        meta_path = FALLBACK_DIR / "metadata.json"
        vecs_path = FALLBACK_DIR / "vectors.npz"
        if not meta_path.exists() or not vecs_path.exists():
            return []
        meta = json.loads(meta_path.read_text(encoding="utf-8"))["images"]
        vecs = np.load(vecs_path)["img_vecs"]
        if len(vecs) == 0:
            return []
        scores = vecs @ q_vec
        top_idx = np.argsort(scores)[::-1][:k]
        return [{**meta[i], "score": float(scores[i])} for i in top_idx]

    def search_images(self, query: str, k: int = 3) -> list[dict]:
        q_vec = embed_query_clip(query)
        if self.backend == "pgvector":
            with psycopg.connect(self.pg_url) as conn:
                register_vector(conn)
                rows = conn.execute(
                    """
                    SELECT source, page, image_path, description, 1 - (embedding <=> %s::vector) AS score
                    FROM image_chunks
                    ORDER BY embedding <=> %s::vector
                    LIMIT %s
                    """,
                    (q_vec.tolist(), q_vec.tolist(), k),
                ).fetchall()
            return [
                {"source": r[0], "page": r[1], "image_path": r[2], "description": r[3], "score": float(r[4])}
                for r in rows
            ]

        meta_path = FALLBACK_DIR / "metadata.json"
        vecs_path = FALLBACK_DIR / "vectors.npz"
        if not meta_path.exists() or not vecs_path.exists():
            return []
        meta = json.loads(meta_path.read_text(encoding="utf-8"))["images"]
        vecs = np.load(vecs_path)["img_vecs"]
        if len(vecs) == 0:
            return []
        scores = vecs @ q_vec
        top_idx = np.argsort(scores)[::-1][:k]
        return [{**meta[i], "score": float(scores[i])} for i in top_idx]

    def _all_text_chunks(self) -> list[dict]:
        if self.backend == "pgvector":
            with psycopg.connect(self.pg_url) as conn:
                rows = conn.execute("SELECT source, page, chunk_type, content FROM text_chunks").fetchall()
            return [{"source": r[0], "page": r[1], "chunk_type": r[2], "content": r[3]} for r in rows]
        meta_path = FALLBACK_DIR / "metadata.json"
        if not meta_path.exists():
            return []
        return json.loads(meta_path.read_text(encoding="utf-8")).get("text", [])

    def search_bm25(self, query: str, k: int = 6) -> list[dict]:
        chunks = self._all_text_chunks()
        if not chunks:
            return []
        tokenized_corpus = [re.findall(r"\w+", c["content"].lower()) for c in chunks]
        bm25 = BM25Okapi(tokenized_corpus)
        q_tokens = re.findall(r"\w+", query.lower())
        scores = bm25.get_scores(q_tokens)
        top_idx = np.argsort(scores)[::-1][:k]
        return [{**chunks[i], "score": float(scores[i])} for i in top_idx if scores[i] > 0]

    def search_hybrid(self, query: str, k: int = 4, use_reranker: bool = True) -> list[dict]:
        dense_hits = self.search_text(query, k=max(k * 2, 6))
        bm25_hits = self.search_bm25(query, k=max(k * 2, 6))
        fused = reciprocal_rank_fusion(dense_hits, bm25_hits, top_k=max(k * 2, 8))
        if use_reranker:
            return rerank_passages(query, fused, top_k=k)
        return fused[:k]

    def search_images_by_image(self, image_path: str, k: int = 3) -> list[dict]:
        q_vec = embed_images_clip([image_path])[0]
        if self.backend == "pgvector":
            with psycopg.connect(self.pg_url) as conn:
                register_vector(conn)
                rows = conn.execute(
                    """
                    SELECT source, page, image_path, description, 1 - (embedding <=> %s::vector) AS score
                    FROM image_chunks
                    ORDER BY embedding <=> %s::vector
                    LIMIT %s
                    """,
                    (q_vec.tolist(), q_vec.tolist(), k),
                ).fetchall()
            return [
                {"source": r[0], "page": r[1], "image_path": r[2], "description": r[3], "score": float(r[4])}
                for r in rows
            ]

        meta_path = FALLBACK_DIR / "metadata.json"
        vecs_path = FALLBACK_DIR / "vectors.npz"
        if not meta_path.exists() or not vecs_path.exists():
            return []
        meta = json.loads(meta_path.read_text(encoding="utf-8"))["images"]
        vecs = np.load(vecs_path)["img_vecs"]
        if len(vecs) == 0:
            return []
        scores = vecs @ q_vec
        top_idx = np.argsort(scores)[::-1][:k]
        return [{**meta[i], "score": float(scores[i])} for i in top_idx]
