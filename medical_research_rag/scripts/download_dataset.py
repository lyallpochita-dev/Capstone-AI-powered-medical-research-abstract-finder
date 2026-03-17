"""Helper instructions for acquiring the Kaggle PubMed dataset."""

from __future__ import annotations

from pathlib import Path


def main() -> None:
    project_root = Path(__file__).resolve().parents[1]
    print("Download the Kaggle dataset manually from:")
    print("https://www.kaggle.com/datasets/bonhart/pubmed-abstracts")
    print("Then place the extracted CSV/JSON files inside:")
    print(project_root / "data" / "raw")


if __name__ == "__main__":
    main()
