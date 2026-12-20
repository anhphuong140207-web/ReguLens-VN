"""Download official SOTA datasets (LiHuaWorld, MultiHop-RAG, Hybrid-SQuAD) & inspect RAP-RAG repo.

Stores ALL downloaded artifacts exclusively under D:/RAG/experiments/external_datasets/
(never touching C: drive). Records SHA-256 checksums and exact HTTP/availability status.
"""

from __future__ import annotations

import hashlib
import json
import os
import zipfile
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
EXT_DIR = ROOT / "experiments" / "external_datasets"
MANIFEST_OUT = EXT_DIR / "download_manifest.json"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for blk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(blk)
    return h.hexdigest()


def gh_tree(client: httpx.Client, repo: str, branch: str = "main") -> dict:
    r = client.get(
        f"https://api.github.com/repos/{repo}/git/trees/{branch}?recursive=1",
        headers={"Accept": "application/vnd.github+json"},
    )
    if r.status_code == 404 and branch == "main":
        r = client.get(
            f"https://api.github.com/repos/{repo}/git/trees/master?recursive=1",
            headers={"Accept": "application/vnd.github+json"},
        )
        branch = "master"
    if r.status_code != 200:
        return {"repo": repo, "status": f"HTTP_{r.status_code}", "branch": branch, "files": []}
    tree = r.json().get("tree", [])
    return {
        "repo": repo,
        "status": "OK",
        "branch": branch,
        "files": [x["path"] for x in tree if x.get("type") == "blob"],
    }


def download_url(client: httpx.Client, url: str, dest: Path) -> dict:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        return {
            "url": url,
            "path": str(dest.relative_to(ROOT)).replace("\\", "/"),
            "status": "CACHED",
            "bytes": dest.stat().st_size,
            "sha256": sha256_file(dest),
        }
    try:
        with client.stream("GET", url, follow_redirects=True) as resp:
            if resp.status_code != 200:
                return {
                    "url": url,
                    "path": str(dest.relative_to(ROOT)).replace("\\", "/"),
                    "status": f"HTTP_{resp.status_code}",
                }
            with dest.open("wb") as f:
                for chunk in resp.iter_bytes(65536):
                    f.write(chunk)
        return {
            "url": url,
            "path": str(dest.relative_to(ROOT)).replace("\\", "/"),
            "status": "DOWNLOADED",
            "bytes": dest.stat().st_size,
            "sha256": sha256_file(dest),
        }
    except Exception as exc:
        return {
            "url": url,
            "path": str(dest.relative_to(ROOT)).replace("\\", "/"),
            "status": f"ERROR:{type(exc).__name__}:{str(exc)[:120]}",
        }


def main() -> int:
    os.environ["HF_HOME"] = str(ROOT / ".tmp" / "hf-cache")
    EXT_DIR.mkdir(parents=True, exist_ok=True)
    client = httpx.Client(timeout=45.0, headers={"User-Agent": "ReguLens-Research-Audit/1.0"})

    manifest: dict = {"repos": {}, "downloads": {}}

    # 1. Inspect official GitHub trees
    for repo in ("HKUDS/MiniRAG", "yixuantt/MultiHop-RAG", "semantic-systems/hybrid-squad", "KennyCaty/NeuroPath"):
        info = gh_tree(client, repo)
        manifest["repos"][repo] = {
            "status": info["status"],
            "branch": info["branch"],
            "file_count": len(info["files"]),
            "dataset_files": [
                p
                for p in info["files"]
                if any(
                    k in p.lower()
                    for k in (
                        "lihua",
                        "multihop",
                        "squad",
                        "qa",
                        "query",
                        "dataset",
                        "data/",
                        "corpus",
                        "json",
                        "csv",
                        "zip",
                    )
                )
            ][:40],
        }
        print(f"[Repo] {repo}: {info['status']} ({len(info['files'])} files)", flush=True)

    # 2. Download LiHuaWorld from HKUDS/MiniRAG
    minirag_info = manifest["repos"]["HKUDS/MiniRAG"]
    if minirag_info["status"] == "OK":
        br = minirag_info["branch"]
        lihua_files = [p for p in minirag_info["dataset_files"] if "lihua" in p.lower()]
        manifest["downloads"]["LiHuaWorld"] = []
        for rel in lihua_files:
            url = f"https://raw.githubusercontent.com/HKUDS/MiniRAG/{br}/{rel}"
            dest = EXT_DIR / "LiHuaWorld" / Path(rel).name
            res = download_url(client, url, dest)
            manifest["downloads"]["LiHuaWorld"].append(res)
            print(f"  [LiHuaWorld] {Path(rel).name} -> {res['status']} ({res.get('bytes', 0)} bytes)", flush=True)
            if res["status"] in {"DOWNLOADED", "CACHED"} and dest.suffix == ".zip":
                out_unzip = EXT_DIR / "LiHuaWorld" / "extracted"
                out_unzip.mkdir(parents=True, exist_ok=True)
                with zipfile.ZipFile(dest, "r") as zf:
                    zf.extractall(out_unzip)

    # 3. Download MultiHop-RAG from yixuantt/MultiHop-RAG
    mh_info = manifest["repos"]["yixuantt/MultiHop-RAG"]
    if mh_info["status"] == "OK":
        br = mh_info["branch"]
        mh_files = [
            p
            for p in mh_info["dataset_files"]
            if p.lower().endswith((".json", ".jsonl", ".zip")) and "dataset" in p.lower()
        ]
        manifest["downloads"]["MultiHop-RAG"] = []
        for rel in mh_files[:6]:
            url = f"https://raw.githubusercontent.com/yixuantt/MultiHop-RAG/{br}/{rel}"
            dest = EXT_DIR / "MultiHop-RAG" / Path(rel).name
            res = download_url(client, url, dest)
            manifest["downloads"]["MultiHop-RAG"].append(res)
            print(f"  [MultiHop-RAG] {Path(rel).name} -> {res['status']} ({res.get('bytes', 0)} bytes)", flush=True)
            if res["status"] in {"DOWNLOADED", "CACHED"} and dest.suffix == ".zip":
                out_unzip = EXT_DIR / "MultiHop-RAG" / "extracted"
                out_unzip.mkdir(parents=True, exist_ok=True)
                with zipfile.ZipFile(dest, "r") as zf:
                    zf.extractall(out_unzip)

    # 4. Download Hybrid-SQuAD from semantic-systems/hybrid-squad (and check KennyCaty/NeuroPath)
    hs_info = manifest["repos"]["semantic-systems/hybrid-squad"]
    if hs_info["status"] == "OK":
        br = hs_info["branch"]
        hs_files = [
            p for p in hs_info["dataset_files"] if p.lower().endswith((".json", ".jsonl", ".csv", ".zip", ".md"))
        ][:10]
        manifest["downloads"]["Hybrid-SQuAD"] = []
        for rel in hs_files:
            url = f"https://raw.githubusercontent.com/semantic-systems/hybrid-squad/{br}/{rel}"
            dest = EXT_DIR / "Hybrid-SQuAD" / Path(rel).name
            res = download_url(client, url, dest)
            manifest["downloads"]["Hybrid-SQuAD"].append(res)
            print(f"  [Hybrid-SQuAD] {Path(rel).name} -> {res['status']} ({res.get('bytes', 0)} bytes)", flush=True)

    # Check if KennyCaty/NeuroPath has RAP-RAG datasets or code
    np_info = manifest["repos"]["KennyCaty/NeuroPath"]
    if np_info["status"] == "OK":
        br = np_info["branch"]
        np_ds = [
            p
            for p in np_info["dataset_files"]
            if any(k in p.lower() for k in ("squad", "lihua", "multihop", "readme", "dataset"))
        ][:10]
        manifest["downloads"]["NeuroPath_RAP_RAG"] = []
        for rel in np_ds:
            url = f"https://raw.githubusercontent.com/KennyCaty/NeuroPath/{br}/{rel}"
            dest = EXT_DIR / "NeuroPath_RAP_RAG" / rel.replace("/", "_")
            res = download_url(client, url, dest)
            manifest["downloads"]["NeuroPath_RAP_RAG"].append(res)
            print(f"  [NeuroPath] {rel} -> {res['status']} ({res.get('bytes', 0)} bytes)", flush=True)

    MANIFEST_OUT.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[Done] Wrote {MANIFEST_OUT}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
