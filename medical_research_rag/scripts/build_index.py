"""Build the FAISS index before starting the UI."""

from __future__ import annotations

import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.ingestion.index_builder import build_index


def main() -> None:
    build_index()
    print("FAISS index build complete.")


if __name__ == "__main__":
    main()
