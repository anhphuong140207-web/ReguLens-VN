"""Build versioned BM25 retrieval artifacts in staging, fail closed on gates."""

from __future__ import annotations

import argparse
import json
import pickle
import shutil
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.integrity import corpus_checksum, require_eligible_corpus, sha256_file
from src.legal_corpus import load_legal_corpus
from src.retrieval import Retriever


def git_revision() -> str:
    try:
        return (
            subprocess.run(
                ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True, capture_output=True, check=False
            ).stdout.strip()
            or "unknown"
        )
    except OSError:
        return "unknown"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot-id", required=True)
    parser.add_argument("--corpus", type=Path, default=ROOT / "data/legal_corpus.jsonl")
    parser.add_argument("--dense-model", default=None, help="opt-in only; no model is downloaded by default")
    args = parser.parse_args()
    corpus_path = args.corpus if args.corpus.is_absolute() else ROOT / args.corpus
    all_records, audit = require_eligible_corpus(corpus_path, ROOT)
    records = [record for record in all_records if record.get("evidence_role") != "provenance_only"]
    snapshot_dir = ROOT / "data/snapshots" / args.snapshot_id
    snapshot_manifest_path = snapshot_dir / "manifest.json"
    snapshot_corpus_path = snapshot_dir / "legal_corpus.jsonl"
    if not snapshot_manifest_path.exists() or not snapshot_corpus_path.exists():
        raise SystemExit(f"refusing index build: source snapshot is missing for {args.snapshot_id}")
    snapshot_records = [
        json.loads(line) for line in snapshot_corpus_path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]
    snapshot_manifest = json.loads(snapshot_manifest_path.read_text(encoding="utf-8"))
    if corpus_checksum(snapshot_records) != snapshot_manifest.get("corpus_checksum"):
        raise SystemExit(f"refusing index build: source snapshot checksum is invalid for {args.snapshot_id}")
    chunks = load_legal_corpus(corpus_path)
    if len(chunks) != len(records):
        raise SystemExit(f"chunk/record mapping mismatch: records={len(records)} chunks={len(chunks)}")
    staging_root = ROOT / "data/index/staging" / args.snapshot_id
    if staging_root.exists():
        raise SystemExit(f"refusing to overwrite existing staging directory: {staging_root}")
    staging_root.mkdir(parents=True)
    retriever = Retriever(chunks, dense_model=args.dense_model)
    if retriever.dense_error and args.dense_model:
        shutil.rmtree(staging_root, ignore_errors=True)
        raise SystemExit(f"dense build failed; no artifacts published: {retriever.dense_error}")
    chunk_ids = [chunk.chunk_id for chunk in chunks]
    if len(chunk_ids) != len(set(chunk_ids)):
        shutil.rmtree(staging_root, ignore_errors=True)
        raise SystemExit("duplicate chunk IDs; no artifacts published")
    (staging_root / "chunks.json").write_text(
        json.dumps([chunk.as_dict() for chunk in chunks], ensure_ascii=False, sort_keys=True, indent=2),
        encoding="utf-8",
    )
    with (staging_root / "bm25.pkl").open("wb") as handle:
        pickle.dump(retriever.bm25_index, handle)
    dense_status = "available" if retriever.embeddings is not None else "disabled"
    if retriever.embeddings is not None:
        np.save(staging_root / "dense_embeddings.npy", retriever.embeddings)
    manifest = {
        "snapshot_id": args.snapshot_id,
        "corpus_checksum": corpus_checksum(records),
        "corpus_file_sha256": sha256_file(corpus_path),
        "chunk_count": len(chunks),
        "record_count": len(records),
        "chunk_id_mapping_verified": True,
        "chunking_configuration": {"source": "canonical legal JSONL records", "ordering": "loader order"},
        "retrieval_configuration": {
            "methods": ["bm25"] + (["dense", "hybrid"] if args.dense_model else ["hybrid_unavailable_without_dense"]),
            "top_k": 5,
        },
        "embedding_model": args.dense_model,
        "dense_status": dense_status,
        "build_timestamp": datetime.now(UTC).isoformat(),
        "code_version": git_revision(),
        "validator_results": {
            "eligible": audit.eligible,
            "duplicates": audit.duplicate_ids,
            "errors": list(audit.errors),
        },
        "graph_artifacts": None,
        "citation_mapping": "embedded in chunks.json source fields",
        "source_snapshot_manifest": f"data/snapshots/{args.snapshot_id}/manifest.json",
    }
    (staging_root / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    published_root = ROOT / "data/index/published" / args.snapshot_id
    if published_root.exists():
        raise SystemExit(f"refusing to overwrite existing published directory: {published_root}")
    published_root.parent.mkdir(parents=True, exist_ok=True)
    staging_root.rename(published_root)
    active_pointer = ROOT / "data/index/active.json"
    active_tmp = active_pointer.with_suffix(".json.tmp")
    active_tmp.write_text(
        json.dumps(
            {
                "snapshot_id": args.snapshot_id,
                "path": str(published_root.relative_to(ROOT)),
                "manifest": str((published_root / "manifest.json").relative_to(ROOT)),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    active_tmp.replace(active_pointer)
    print(json.dumps({"published": str(published_root.relative_to(ROOT)), **manifest}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
