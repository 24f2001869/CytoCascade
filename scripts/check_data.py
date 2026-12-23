"""Verify Broad Institute BBBC048 download link and inspect local data/raw/."""

from pathlib import Path
import urllib.error
import urllib.request

REPO_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = REPO_ROOT / "data" / "raw"

URLS = {
    "BBBC048 dataset page": "https://bbbc.broadinstitute.org/BBBC048",
    "BBBC048v1 archive": "https://data.broadinstitute.org/bbbc/BBBC048/BBBC048v1.zip",
}


def check_url(label: str, url: str) -> None:
    req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "gated-cytometry/0.1"})
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            content_len = resp.headers.get("Content-Length")
            size_info = ""
            if content_len and content_len.isdigit():
                size_info = f", {int(content_len) / (1024**3):.2f} GB"
            print(f"[OK]   {label}: HTTP {resp.status}{size_info}")
    except urllib.error.HTTPError as exc:
        print(f"[WARN] {label}: HTTP {exc.code} ({url})")
    except Exception as exc:
        print(f"[FAIL] {label}: {exc} ({url})")


def inspect_local_raw() -> None:
    files = sorted(p for p in RAW_DIR.rglob("*") if p.is_file() and p.name != ".gitkeep")
    if not files:
        print(f"\nNo raw data files found in {RAW_DIR}")
        print("Download BBBC048v1.zip (~1.5 GB) from https://bbbc.broadinstitute.org/BBBC048")
        print("and extract into data/raw/ before running feature extraction.")
        return

    print(f"\nFound {len(files)} file(s) in {RAW_DIR} (showing first 15):")
    for path in files[:15]:
        rel = path.relative_to(RAW_DIR)
        size_mb = path.stat().st_size / (1024 * 1024)
        print(f"  - {rel} ({size_mb:.2f} MB)")


def main() -> None:
    print("Checking upstream BBBC048 references...")
    for label, url in URLS.items():
        check_url(label, url)
    inspect_local_raw()


if __name__ == "__main__":
    main()
