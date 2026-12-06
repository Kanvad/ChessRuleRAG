"""Download the official FIDE Laws of Chess (effective 1 January 2023).

Downloads the authoritative FIDE Handbook chapter E012023 (and its linked PDF
if hosted on handbook.fide.com) into data/raw/.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path
from urllib.parse import urljoin

import httpx
from bs4 import BeautifulSoup

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import FIDE_HANDBOOK_URL, get_settings

DEFAULT_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
    ),
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
}


def find_pdf_link(html: str, base_url: str) -> str | None:
    """Inspect FIDE Handbook HTML for an official PDF download link."""
    soup = BeautifulSoup(html, "html.parser")
    for link in soup.find_all("a", href=True):
        href = str(link["href"]).strip()
        text = link.get_text(" ", strip=True).lower()
        if href.lower().endswith(".pdf") or (
            "pdf" in text and ("law" in text or "download" in text or "print" in text)
        ):
            return urljoin(base_url, href)
    match = re.search(r"https?://[^\s\"']+Laws[^\s\"']*\.pdf", html, re.IGNORECASE)
    return match.group(0) if match else None


def download_fide_laws(force: bool = False) -> Path:
    """Download FIDE Laws of Chess 2023 into data/raw/ and return the primary file path."""
    settings = get_settings()
    raw_dir = settings.raw_data_dir
    raw_dir.mkdir(parents=True, exist_ok=True)

    html_path = raw_dir / "fide_laws_of_chess_2023.html"
    pdf_path = raw_dir / "fide_laws_of_chess_2023.pdf"

    if not force and pdf_path.exists() and pdf_path.stat().st_size > 20_000:
        print(f"[download_data] PDF already exists: {pdf_path}")
        return pdf_path
    if not force and html_path.exists() and html_path.stat().st_size > 20_000:
        print(f"[download_data] Official FIDE Handbook HTML already exists: {html_path}")
        return html_path

    print(f"[download_data] Fetching official FIDE Laws of Chess from {FIDE_HANDBOOK_URL} ...")
    with httpx.Client(headers=DEFAULT_HEADERS, follow_redirects=True, timeout=30.0) as client:
        response = client.get(FIDE_HANDBOOK_URL)
        response.raise_for_status()
        html = response.text
        html_path.write_text(html, encoding="utf-8")
        print(f"[download_data] Saved HTML ({len(html):,} chars) -> {html_path}")

        pdf_url = find_pdf_link(html, FIDE_HANDBOOK_URL)
        if pdf_url:
            try:
                print(f"[download_data] Found official PDF link: {pdf_url}")
                pdf_resp = client.get(pdf_url)
                pdf_resp.raise_for_status()
                content_type = pdf_resp.headers.get("content-type", "").lower()
                if "pdf" in content_type or pdf_resp.content[:4] == b"%PDF":
                    pdf_path.write_bytes(pdf_resp.content)
                    print(f"[download_data] Saved PDF ({len(pdf_resp.content):,} bytes) -> {pdf_path}")
                    return pdf_path
            except Exception as exc:
                print(f"[download_data] PDF download skipped ({exc}); using official HTML.")

    return html_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Download official FIDE Laws of Chess 2023.")
    parser.add_argument("--force", action="store_true", help="Re-download even if file exists.")
    args = parser.parse_args()
    path = download_fide_laws(force=args.force)
    print(f"[download_data] Ready: {path}")


if __name__ == "__main__":
    main()
