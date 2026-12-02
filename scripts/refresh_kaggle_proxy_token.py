"""Refresh the Kaggle access token used by the local Model Proxy setup."""
from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
ENV_FILES = (ROOT / ".env.kaggle", ROOT / ".env")


def kaggle_command() -> str:
    candidate = ROOT / ".venv" / "Scripts" / "kaggle.exe"
    return str(candidate) if candidate.exists() else (shutil.which("kaggle") or "kaggle")


def replace_key(path: Path, token: str) -> None:
    lines = path.read_text(encoding="utf-8").splitlines()
    replaced = False
    output: list[str] = []
    for line in lines:
        if line.startswith("MODEL_PROXY_API_KEY="):
            output.append(f"MODEL_PROXY_API_KEY={token}")
            replaced = True
        else:
            output.append(line)
    if not replaced:
        output.append(f"MODEL_PROXY_API_KEY={token}")
    path.write_text("\n".join(output) + "\n", encoding="utf-8")


def clear_key(path: Path) -> None:
    lines = path.read_text(encoding="utf-8").splitlines()
    path.write_text(
        "\n".join(
            "MODEL_PROXY_API_KEY=" if line.startswith("MODEL_PROXY_API_KEY=") else line
            for line in lines
        )
        + "\n",
        encoding="utf-8",
    )


def main() -> int:
    if "--clear" in os.sys.argv[1:]:
        for path in ENV_FILES:
            if path.exists():
                clear_key(path)
        print("cleared MODEL_PROXY_API_KEY from local env files")
        return 0

    result = subprocess.run(
        [kaggle_command(), "auth", "print-access-token"],
        capture_output=True,
        text=True,
        check=False,
    )
    token = result.stdout.strip().splitlines()[-1] if result.stdout.strip() else ""
    if result.returncode != 0 or len(token) < 40 or token.lower().startswith(("please ", "error", "traceback")):
        detail = (result.stderr or result.stdout).strip().splitlines()[-1:] or ["no token returned"]
        raise SystemExit(f"Kaggle token refresh failed: {detail[0]}")
    for path in ENV_FILES:
        if path.exists():
            replace_key(path, token)
    os.environ["MODEL_PROXY_API_KEY"] = token
    print(f"refreshed Kaggle Model Proxy token in {sum(path.exists() for path in ENV_FILES)} env file(s); token_length={len(token)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
