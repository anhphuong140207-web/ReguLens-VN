"""Download Hybrid-SQuAD test set and inspect exact schemas/counts of all 4 benchmark datasets."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
EXT = ROOT / "experiments" / "external_datasets"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def main() -> int:
    c = httpx.Client(timeout=45.0, follow_redirects=True)
    # Download Hybrid-SQuAD test set from semantic-systems/hysqa
    hs_dir = EXT / "Hybrid-SQuAD"
    hs_dir.mkdir(parents=True, exist_ok=True)
    for fn in ("README.md", "data/hysqa_test_set.json"):
        dest = hs_dir / Path(fn).name
        if not dest.exists():
            r = c.get(f"https://raw.githubusercontent.com/semantic-systems/hysqa/main/{fn}")
            if r.status_code == 200:
                dest.write_bytes(r.content)
                print(f"[Hybrid-SQuAD] downloaded {fn} ({len(r.content)} bytes)")
            else:
                print(f"[Hybrid-SQuAD] ERR {fn}: HTTP_{r.status_code}")

    # 1. Inspect LiHuaWorld
    lw_dir = EXT / "LiHuaWorld"
    lw_txts = list((lw_dir / "extracted").rglob("*.txt"))
    lw_qs = json.loads((lw_dir / "query_set.json").read_text(encoding="utf-8"))
    print("\n=== 1. LiHuaWorld (HKUDS/MiniRAG) ===")
    print("txt_files:", len(lw_txts), "sample_txt:", lw_txts[0].name if lw_txts else None)
    print("query_set type:", type(lw_qs).__name__, "len:", len(lw_qs))
    if isinstance(lw_qs, list) and lw_qs:
        print("sample_q keys:", list(lw_qs[0].keys()), "sample:", json.dumps(lw_qs[0], ensure_ascii=False)[:220])
    elif isinstance(lw_qs, dict):
        k0 = next(iter(lw_qs))
        print("dict keys sample:", list(lw_qs.keys())[:5], "v0:", json.dumps(lw_qs[k0], ensure_ascii=False)[:220])

    # 2. Inspect MultiHop-RAG (downloaded multihoprag_chunks + corpus)
    mh_q_path = EXT / "NeuroPath_RAP_RAG" / "data_multihoprag_chunks.json"
    mh_c_path = EXT / "NeuroPath_RAP_RAG" / "data_multihoprag_chunks_corpus.json"
    mh_qs = json.loads(mh_q_path.read_text(encoding="utf-8"))
    mh_corpus = json.loads(mh_c_path.read_text(encoding="utf-8"))
    print("\n=== 2. MultiHop-RAG (multihoprag_chunks) ===")
    print("qs len:", len(mh_qs), "corpus len:", len(mh_corpus))
    print("sample_q:", json.dumps(mh_qs[0], ensure_ascii=False)[:260])
    print("sample_corpus:", json.dumps(mh_corpus[0], ensure_ascii=False)[:260])
    if isinstance(mh_qs, list) and "question_type" in mh_qs[0]:
        print("question_types:", Counter(x.get("question_type") for x in mh_qs))

    # 3. Inspect Hybrid-SQuAD
    hs_path = hs_dir / "hysqa_test_set.json"
    if hs_path.exists():
        hs_raw = json.loads(hs_path.read_text(encoding="utf-8"))
        print("\n=== 3. Hybrid-SQuAD (semantic-systems/hysqa) ===")
        print("type:", type(hs_raw).__name__, "len:", len(hs_raw))
        if isinstance(hs_raw, list) and hs_raw:
            print("sample_keys:", list(hs_raw[0].keys()))
            print("sample:", json.dumps(hs_raw[0], ensure_ascii=False)[:320])
        elif isinstance(hs_raw, dict):
            print("top_keys:", list(hs_raw.keys())[:10])
            for k in list(hs_raw.keys())[:2]:
                v = hs_raw[k]
                print(f"  [{k}] type={type(v).__name__} len={len(v) if hasattr(v, '__len__') else 'n/a'}")
                if isinstance(v, list) and v:
                    print("   item0:", json.dumps(v[0], ensure_ascii=False)[:300])

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
