"""Download the MovieLens "latest-small" dataset used by the recommender systems notebook.

The notebook expects two CSV files next to it, in ``data/``:

* ``data/ML_movies.csv``  (``movies.csv`` of MovieLens latest-small: 9,742 movies)
* ``data/ML_ratings.csv`` (``ratings.csv`` of MovieLens latest-small: 100,836 ratings)

The data are not committed to the repository because the MovieLens licence does not
allow redistribution. They are published by GroupLens Research:
https://grouplens.org/datasets/movielens/

Usage (from the repository root)::

    uv run python advanced-ml-imt/03-recommender-systems/download_data.py
"""

from __future__ import annotations

import io
import ssl
import urllib.request
import zipfile
from pathlib import Path

URL = "https://files.grouplens.org/datasets/movielens/ml-latest-small.zip"
"""Official download link of MovieLens latest-small."""

FILES = {
    "ml-latest-small/movies.csv": "ML_movies.csv",
    "ml-latest-small/ratings.csv": "ML_ratings.csv",
}
"""Mapping from the path inside the zip archive to the file name the notebook reads."""


def _ssl_context() -> ssl.SSLContext:
    """Build an SSL context, using certifi's CA bundle when it is installed.

    Standalone Python builds (such as the ones uv installs on macOS) do not always see
    the system certificates, so certifi is preferred when available.

    Returns:
        A default SSL context that verifies the server certificate.
    """
    try:
        import certifi
    except ImportError:
        return ssl.create_default_context()
    return ssl.create_default_context(cafile=certifi.where())


def download(output_dir: Path) -> list[Path]:
    """Download the archive and extract the movies and ratings tables.

    Args:
        output_dir: Folder where the CSV files are written. Created if missing.

    Returns:
        The paths of the written files.

    Raises:
        urllib.error.URLError: If the archive cannot be downloaded.
        KeyError: If an expected file is missing from the archive.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(URL, timeout=60, context=_ssl_context()) as response:
        archive = zipfile.ZipFile(io.BytesIO(response.read()))

    written = []
    for member, name in FILES.items():
        target = output_dir / name
        target.write_bytes(archive.read(member))
        written.append(target)
    return written


def main() -> None:
    """Write the CSV files to the ``data/`` folder next to this script."""
    output_dir = Path(__file__).resolve().parent / "data"
    for path in download(output_dir):
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
