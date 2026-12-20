"""Step 5 Benchmark: Vector DB, Quantized Indexing & RBAC Metadata Filtering.

Benchmarks local embedded storage & index backends (zero external server overhead,
suitable for 4.2 GB RAM host) on N=300 real MiniLM embeddings and scaled N=5,000
vectors, plus strict RBAC pre-filtering leakage tests (public / hr_staff / legal_admin).
"""

from __future__ import annotations

import json
import os
import sqlite3
from pathlib import Path
from time import perf_counter

import numpy as np
import psutil
from sklearn.neighbors import NearestNeighbors

ROOT = Path(__file__).resolve().parents[2]
BENCH_DIR = ROOT / "results" / "benchmarks"
OUT_PATH = BENCH_DIR / "step5_vectordb_rbac.json"


def build_scaled_dataset(base_emb: np.ndarray, target_n: int = 5000) -> tuple[np.ndarray, list[dict]]:
    rng = np.random.default_rng(42)
    n_base, dim = base_emb.shape
    reps = int(np.ceil(target_n / n_base))
    tiled = np.vstack([base_emb for _ in range(reps)])[:target_n].copy()
    # Add small controlled perturbation to synthetic clones after index n_base
    if target_n > n_base:
        noise = rng.normal(0.0, 0.08, size=(target_n - n_base, dim)).astype(np.float32)
        tiled[n_base:] = tiled[n_base:] + noise
        norms = np.linalg.norm(tiled[n_base:], axis=1, keepdims=True)
        tiled[n_base:] /= np.where(norms == 0, 1.0, norms)

    roles = ["public", "hr_staff", "legal_admin"]
    depts = ["general", "hr", "legal", "finance"]
    meta = []
    for i in range(target_n):
        role = "public" if i < 20 else roles[i % len(roles)]
        dept = "general" if role == "public" else depts[1 + (i % 3)]
        meta.append(
            {
                "row_id": i,
                "chunk_id": f"CHUNK_{i:05d}",
                "access_tier": role,
                "department": dept,
                "validity_status": "effective" if i % 10 != 9 else "repealed",
                "review_state": "approved" if i % 5 != 4 else "needs_human_verification",
            }
        )
    return tiled, meta


def eval_recall(approx_ids: list[list[int]], exact_ids: list[list[int]]) -> float:
    hits = [len(set(a) & set(e)) / max(1, len(e)) for a, e in zip(approx_ids, exact_ids, strict=True)]
    return round(float(np.mean(hits)), 4)


def latency_stats(ms_list: list[float]) -> tuple[float, float]:
    s = sorted(ms_list)
    p50 = s[len(s) // 2]
    p95 = s[min(len(s) - 1, int(len(s) * 0.95))]
    return round(p50, 3), round(p95, 3)


def main() -> int:
    emb_f32 = np.load(BENCH_DIR / "_step4_emb_f32.npy")
    q_embs = np.load(BENCH_DIR / "_step4_q_embs.npy")
    proc = psutil.Process(os.getpid())

    scaled_emb, meta = build_scaled_dataset(emb_f32, target_n=5000)
    N, D = scaled_emb.shape
    top_k = 10

    # Ground-truth exact search on N=5000 (unfiltered & RBAC-filtered for role='public' + effective + approved)
    allowed_mask = np.array(
        [
            m["access_tier"] == "public" and m["validity_status"] == "effective" and m["review_state"] == "approved"
            for m in meta
        ],
        dtype=bool,
    )
    allowed_indices = np.flatnonzero(allowed_mask)

    exact_unfiltered: list[list[int]] = []
    exact_rbac: list[list[int]] = []
    for qv in q_embs:
        sc = scaled_emb @ qv
        exact_unfiltered.append(list(np.argsort(-sc)[:top_k]))
        sc_sub = scaled_emb[allowed_indices] @ qv
        sub_top = allowed_indices[np.argsort(-sc_sub)[:top_k]]
        exact_rbac.append([int(x) for x in sub_top])

    results = []

    # 1. NumPy Flat float32 + Pre-Filter Mask
    t0 = perf_counter()
    npy_f32_path = BENCH_DIR / "_tmp_idx_f32.npy"
    np.save(npy_f32_path, scaled_emb)
    build_ms = round((perf_counter() - t0) * 1000, 2)
    lats_u, lats_r = [], []
    rbac_leaks = 0
    for qv in q_embs:
        t1 = perf_counter()
        _ = np.argsort(-(scaled_emb @ qv))[:top_k]
        lats_u.append((perf_counter() - t1) * 1000)

        t2 = perf_counter()
        sub = scaled_emb[allowed_indices]
        top_ids = allowed_indices[np.argsort(-(sub @ qv))[:top_k]]
        lats_r.append((perf_counter() - t2) * 1000)
        rbac_leaks += sum(not allowed_mask[i] for i in top_ids)
    p50_u, p95_u = latency_stats(lats_u)
    p50_r, p95_r = latency_stats(lats_r)
    results.append(
        {
            "backend": "NumPy Flat float32 + Pre-Filter",
            "scale_n": N,
            "disk_mb": round(npy_f32_path.stat().st_size / (1024 * 1024), 2),
            "ram_vec_mb": round(scaled_emb.nbytes / (1024 * 1024), 2),
            "build_ms": build_ms,
            "recall_at_10": 1.0,
            "unfiltered_p50_ms": p50_u,
            "unfiltered_p95_ms": p95_u,
            "rbac_p50_ms": p50_r,
            "rbac_p95_ms": p95_r,
            "rbac_leakage_count": rbac_leaks,
        }
    )
    npy_f32_path.unlink(missing_ok=True)

    # 2. NumPy Scalar-Quantized int8 + Pre-Filter
    t0 = perf_counter()
    scales = np.max(np.abs(scaled_emb), axis=1, keepdims=True)
    scales = np.where(scales == 0, 1.0, scales).astype(np.float32)
    emb_i8 = np.clip(np.round((scaled_emb / scales) * 127.0), -127, 127).astype(np.int8)
    npz_i8_path = BENCH_DIR / "_tmp_idx_i8.npz"
    np.savez(npz_i8_path, vec=emb_i8, scale=scales)
    build_ms = round((perf_counter() - t0) * 1000, 2)
    lats_u, lats_r = [], []
    approx_u, approx_r = [], []
    rbac_leaks = 0
    for qv in q_embs:
        t1 = perf_counter()
        sc = (emb_i8.astype(np.float32) @ qv) * (scales[:, 0] / 127.0)
        top_u = [int(x) for x in np.argsort(-sc)[:top_k]]
        lats_u.append((perf_counter() - t1) * 1000)
        approx_u.append(top_u)

        t2 = perf_counter()
        sub_i8 = emb_i8[allowed_indices]
        sub_sc = scales[allowed_indices, 0]
        sc_r = (sub_i8.astype(np.float32) @ qv) * (sub_sc / 127.0)
        top_r = [int(allowed_indices[x]) for x in np.argsort(-sc_r)[:top_k]]
        lats_r.append((perf_counter() - t2) * 1000)
        approx_r.append(top_r)
        rbac_leaks += sum(not allowed_mask[i] for i in top_r)
    p50_u, p95_u = latency_stats(lats_u)
    p50_r, p95_r = latency_stats(lats_r)
    results.append(
        {
            "backend": "NumPy Scalar-Quantized int8 + Pre-Filter",
            "scale_n": N,
            "disk_mb": round(npz_i8_path.stat().st_size / (1024 * 1024), 2),
            "ram_vec_mb": round((emb_i8.nbytes + scales.nbytes) / (1024 * 1024), 2),
            "build_ms": build_ms,
            "recall_at_10": eval_recall(approx_r, exact_rbac),
            "unfiltered_p50_ms": p50_u,
            "unfiltered_p95_ms": p95_u,
            "rbac_p50_ms": p50_r,
            "rbac_p95_ms": p95_r,
            "rbac_leakage_count": rbac_leaks,
        }
    )
    npz_i8_path.unlink(missing_ok=True)

    # 3. SQLite Metadata + float16 Vector BLOB (Single-file ACID RBAC store)
    db_path = BENCH_DIR / "_tmp_regulens_vec.sqlite"
    db_path.unlink(missing_ok=True)
    t0 = perf_counter()
    conn = sqlite3.connect(str(db_path))
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute(
        "CREATE TABLE chunks (row_id INTEGER PRIMARY KEY, chunk_id TEXT UNIQUE, access_tier TEXT, department TEXT, validity_status TEXT, review_state TEXT, vec BLOB)"
    )
    conn.execute("CREATE INDEX idx_rbac ON chunks(access_tier, validity_status, review_state)")
    emb_f16 = scaled_emb.astype(np.float16)
    conn.executemany(
        "INSERT INTO chunks VALUES (?,?,?,?,?,?,?)",
        [
            (
                m["row_id"],
                m["chunk_id"],
                m["access_tier"],
                m["department"],
                m["validity_status"],
                m["review_state"],
                emb_f16[m["row_id"]].tobytes(),
            )
            for m in meta
        ],
    )
    conn.commit()
    build_ms = round((perf_counter() - t0) * 1000, 2)
    lats_u, lats_r = [], []
    approx_r = []
    rbac_leaks = 0
    for qv in q_embs:
        t1 = perf_counter()
        rows = conn.execute("SELECT row_id, vec FROM chunks").fetchall()
        ids_all = np.array([r[0] for r in rows], dtype=np.int32)
        mat = np.frombuffer(b"".join(r[1] for r in rows), dtype=np.float16).reshape(len(rows), D).astype(np.float32)
        _ = ids_all[np.argsort(-(mat @ qv))[:top_k]]
        lats_u.append((perf_counter() - t1) * 1000)

        t2 = perf_counter()
        rows_r = conn.execute(
            "SELECT row_id, vec FROM chunks WHERE access_tier = ? AND validity_status = ? AND review_state = ?",
            ("public", "effective", "approved"),
        ).fetchall()
        ids_r = np.array([r[0] for r in rows_r], dtype=np.int32)
        mat_r = (
            np.frombuffer(b"".join(r[1] for r in rows_r), dtype=np.float16).reshape(len(rows_r), D).astype(np.float32)
        )
        top_r = [int(ids_r[x]) for x in np.argsort(-(mat_r @ qv))[:top_k]]
        lats_r.append((perf_counter() - t2) * 1000)
        approx_r.append(top_r)
        rbac_leaks += sum(not allowed_mask[i] for i in top_r)
    conn.close()
    disk_mb = round(db_path.stat().st_size / (1024 * 1024), 2)
    db_path.unlink(missing_ok=True)
    p50_u, p95_u = latency_stats(lats_u)
    p50_r, p95_r = latency_stats(lats_r)
    results.append(
        {
            "backend": "SQLite ACID Metadata + float16 BLOB (Pre-Filter)",
            "scale_n": N,
            "disk_mb": disk_mb,
            "ram_vec_mb": round(emb_f16.nbytes / (1024 * 1024), 2),
            "build_ms": build_ms,
            "recall_at_10": eval_recall(approx_r, exact_rbac),
            "unfiltered_p50_ms": p50_u,
            "unfiltered_p95_ms": p95_u,
            "rbac_p50_ms": p50_r,
            "rbac_p95_ms": p95_r,
            "rbac_leakage_count": rbac_leaks,
        }
    )

    # 4. Scikit-Learn BallTree + Post-Filter (demonstrating Post-Filter RBAC starvation risk!)
    t0 = perf_counter()
    nn = NearestNeighbors(n_neighbors=top_k, algorithm="ball_tree", metric="euclidean")
    nn.fit(scaled_emb)
    build_ms = round((perf_counter() - t0) * 1000, 2)
    lats_u, lats_r = [], []
    post_filter_shortfall = 0
    approx_r = []
    for qv in q_embs:
        t1 = perf_counter()
        _, idx_u = nn.kneighbors(qv.reshape(1, -1), n_neighbors=top_k)
        lats_u.append((perf_counter() - t1) * 1000)

        t2 = perf_counter()
        _, idx_cand = nn.kneighbors(qv.reshape(1, -1), n_neighbors=top_k * 2)
        filtered = [int(i) for i in idx_cand[0] if allowed_mask[i]][:top_k]
        lats_r.append((perf_counter() - t2) * 1000)
        if len(filtered) < top_k:
            post_filter_shortfall += 1
        approx_r.append(filtered)
    p50_u, p95_u = latency_stats(lats_u)
    p50_r, p95_r = latency_stats(lats_r)
    results.append(
        {
            "backend": "Sklearn BallTree (Post-Filter RBAC)",
            "scale_n": N,
            "disk_mb": None,
            "ram_vec_mb": round(scaled_emb.nbytes / (1024 * 1024), 2),
            "build_ms": build_ms,
            "recall_at_10": eval_recall(approx_r, exact_rbac),
            "unfiltered_p50_ms": p50_u,
            "unfiltered_p95_ms": p95_u,
            "rbac_p50_ms": p50_r,
            "rbac_p95_ms": p95_r,
            "rbac_leakage_count": 0,
            "rbac_postfilter_starvation_queries": post_filter_shortfall,
        }
    )

    payload = {
        "step": "step5_vectordb_rbac",
        "scale_n": N,
        "dim": D,
        "peak_rss_mb": round(proc.memory_info().rss / (1024 * 1024), 1),
        "not_installed_surveyed": ["Qdrant", "FAISS", "ChromaDB", "pgvector"],
        "rbac_metadata_schema": {
            "required_fields": [
                "chunk_id",
                "document_id",
                "snapshot_id",
                "access_tier",
                "department",
                "tenant_id",
                "review_state",
                "validity_status",
                "source_page_start",
                "source_page_end",
                "source_pdf_sha256",
            ],
            "filter_mode": "MANDATORY_PRE_FILTER (never post-filter; fail-closed if access_tier/review_state/validity_status missing)",
        },
        "results": results,
    }
    OUT_PATH.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for r in results:
        print(
            f"{r['backend']:48s} | R@10={r['recall_at_10']:.4f} | rbac_p50={r['rbac_p50_ms']:6.2f}ms "
            f"| disk={str(r['disk_mb']):5s}MB | ram={r['ram_vec_mb']:5.2f}MB | leaks={r['rbac_leakage_count']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
