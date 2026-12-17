#!/usr/bin/env python3
"""Acquire and verify the authentic CSIC 2010 HTTP Dataset.

Source hierarchy
----------------
1. Official CSIC distribution archived verbatim by the Internet Archive
   (captures of 2012-06-20 of ``http://www.iec.csic.es/dataset/``): the three
   RAR archives are downloaded, their SHA-256 is verified, and the contained
   text files are extracted with ``tar`` (bsdtar/libarchive supports RAR).
2. Cross-verified GitHub mirror (LF-normalized copies, pinned commit
   ``fb9abf4cf69af49065ccb3978525b74ed3ca08b5``). Each file is verified against
   its known LF SHA-256; the LF copy is byte-identical to the official file
   after CRLF -> LF normalization.

The script never invents data or URLs. Every byte placed in ``--output-dir`` is
verified against a recorded SHA-256 digest. Raw dataset files are deliberately
not committed to Git (see ``docs/DATASET.md`` for provenance and usage notes).

Usage
-----
    python scripts/acquire_dataset.py
    python scripts/acquire_dataset.py --source github
    python scripts/acquire_dataset.py --source wayback
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT_DIR = REPO_ROOT / "data" / "raw"

OFFICIAL_PAGE_URL = "http://www.iec.csic.es/dataset/"
ARCHIVE_PAGE_URL = "http://web.archive.org/web/20120620123424/http://www.iec.csic.es/dataset/"
ARCHIVE_CAPTURE_DATE = "2012-06-20"

MIRROR_REPO_URL = "https://github.com/msudol/Web-Application-Attack-Datasets"
MIRROR_COMMIT = "fb9abf4cf69af49065ccb3978525b74ed3ca08b5"
MIRROR_RAW_BASE = (
    f"https://raw.githubusercontent.com/msudol/Web-Application-Attack-Datasets/"
    f"{MIRROR_COMMIT}/OriginalDataSets/csic_2010"
)


@dataclass(frozen=True)
class DatasetFile:
    """Metadata and checksums for one official CSIC 2010 file."""

    filename: str
    partition: str
    rar_url: str
    rar_sha256: str
    rar_size: int
    official_crlf_sha256: str
    official_crlf_size: int
    lf_sha256: str
    lf_size: int

    @property
    def mirror_url(self) -> str:
        return f"{MIRROR_RAW_BASE}/{self.filename}"


DATASET_FILES: tuple[DatasetFile, ...] = (
    DatasetFile(
        filename="normalTrafficTraining.txt",
        partition="normal_training",
        rar_url=(
            "http://web.archive.org/web/20120620123719id_/"
            "http://www.iec.csic.es/dataset/normalTrafficTraining.rar"
        ),
        rar_sha256="8c3bb9091ac3d934d9f9ec0fe576c79171a4ef679acc111d637318e77ea69078",
        rar_size=1225993,
        official_crlf_sha256="d3344377d4721b03b906ca232ab44bfd81b9c1356f967ec9d348532ec420f000",
        official_crlf_size=20640988,
        lf_sha256="d51de812d9201ef2b173b6ae3e3e740c309047ac85545c06c51d6fb1ddbc1e63",
        lf_size=20148988,
    ),
    DatasetFile(
        filename="normalTrafficTest.txt",
        partition="normal_test",
        rar_url=(
            "http://web.archive.org/web/20120620123712id_/"
            "http://www.iec.csic.es/dataset/normalTrafficTest.rar"
        ),
        rar_sha256="0b71decfc65b0b1f1f193e626b4ac947fdfb103cbb71e033a2f23db33bb8b7e0",
        rar_size=1228056,
        official_crlf_sha256="f4526669566789be7fd99f79e1bc2989ab39e74ab7ed5d667621fe23dce4ea6f",
        official_crlf_size=20599204,
        lf_sha256="f05dfc312d5d14fd1ed8371de27a9e4deab3dc09265f5d7f9df2643df8385089",
        lf_size=20151204,
    ),
    DatasetFile(
        filename="anomalousTrafficTest.txt",
        partition="anomalous_test",
        rar_url=(
            "http://web.archive.org/web/20120620123705id_/"
            "http://www.iec.csic.es/dataset/anomalousTrafficTest.rar"
        ),
        rar_sha256="4f0ce237c1ec326223d3f4f3282f38d3e9af2155d763e05586a11e04c41243c3",
        rar_size=924433,
        official_crlf_sha256="ec77d784966896330869c5b596ede6a716101c14b5f139144915bb10822a03e1",
        official_crlf_size=16090299,
        lf_sha256="12fa4f0d496ceb859bb2652abf7f0f0ed8c59e1d9ce501b8a9a0ef38a625c046",
        lf_size=15734523,
    ),
)

USER_AGENT = "Mozilla/5.0 (compatible; web-log-anomaly-detection/dataset-acquirer-1.0)"


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download_bytes(url: str, *, timeout: int = 180, retries: int = 3) -> bytes:
    """Download ``url`` with retries and return the raw response bytes."""
    last_error: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(request, timeout=timeout) as response:  # noqa: S310
                return response.read()
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            last_error = exc
            if attempt < retries:
                time.sleep(2 * attempt)
    raise RuntimeError(f"download failed after {retries} attempts: {url}: {last_error}")


def verify_bytes(data: bytes, expected_sha256: str, label: str) -> None:
    actual = sha256_bytes(data)
    if actual != expected_sha256:
        raise ValueError(f"SHA-256 mismatch for {label}: expected {expected_sha256}, got {actual}")


def _extract_rar_with_tar(rar_bytes: bytes, member_name: str, timeout: int = 180) -> bytes:
    """Extract ``member_name`` from a RAR archive using the system ``tar`` (bsdtar)."""
    tar_executable = shutil.which("tar")
    if tar_executable is None:
        raise RuntimeError("system 'tar' (bsdtar) is not available for RAR extraction")
    with tempfile.TemporaryDirectory(prefix="csic_rar_") as tmp:
        tmp_path = Path(tmp)
        rar_path = tmp_path / "archive.rar"
        rar_path.write_bytes(rar_bytes)
        extract_dir = tmp_path / "extracted"
        extract_dir.mkdir()
        completed = subprocess.run(  # noqa: S603
            [tar_executable, "-xf", str(rar_path), "-C", str(extract_dir)],
            capture_output=True,
            timeout=timeout,
            check=False,
        )
        if completed.returncode != 0:
            stderr = completed.stderr.decode("utf-8", errors="replace").strip()
            raise RuntimeError(f"tar could not extract the RAR archive: {stderr}")
        matches = list(extract_dir.rglob(member_name))
        if not matches:
            raise RuntimeError(f"archive did not contain {member_name}")
        return matches[0].read_bytes()


def fetch_from_wayback(spec: DatasetFile, *, timeout: int) -> tuple[bytes, str]:
    """Download the official RAR from the Internet Archive and extract the text file."""
    rar_bytes = download_bytes(spec.rar_url, timeout=timeout)
    verify_bytes(rar_bytes, spec.rar_sha256, f"{spec.filename} (official RAR)")
    if len(rar_bytes) != spec.rar_size:
        raise ValueError(
            f"unexpected RAR size for {spec.filename}: {len(rar_bytes)} != {spec.rar_size}"
        )
    text_bytes = _extract_rar_with_tar(rar_bytes, spec.filename)
    actual = sha256_bytes(text_bytes)
    if actual not in (spec.official_crlf_sha256, spec.lf_sha256):
        raise ValueError(
            f"extracted {spec.filename} hash {actual} matches neither the recorded CRLF "
            "nor LF digest"
        )
    return text_bytes, spec.rar_url


def fetch_from_mirror(spec: DatasetFile, *, timeout: int) -> tuple[bytes, str]:
    """Download the LF-normalized text file from the pinned GitHub mirror."""
    data = download_bytes(spec.mirror_url, timeout=timeout)
    verify_bytes(data, spec.lf_sha256, f"{spec.filename} (GitHub mirror, LF)")
    if len(data) != spec.lf_size:
        raise ValueError(
            f"unexpected mirror size for {spec.filename}: {len(data)} != {spec.lf_size}"
        )
    return data, spec.mirror_url


def resolve_file(
    spec: DatasetFile,
    *,
    source: str,
    timeout: int,
    existing: bytes | None = None,
) -> tuple[bytes, str]:
    """Return verified bytes for ``spec`` and a description of their source."""
    if existing is not None:
        digest = sha256_bytes(existing)
        if digest in (spec.official_crlf_sha256, spec.lf_sha256):
            return existing, "existing-verified-file"

    errors: list[str] = []
    if source in ("auto", "wayback"):
        try:
            return fetch_from_wayback(spec, timeout=timeout)
        except Exception as exc:  # noqa: BLE001 - provider errors are aggregated below
            errors.append(f"wayback: {exc}")
            if source == "wayback":
                raise RuntimeError("; ".join(errors)) from exc
    if source in ("auto", "github"):
        try:
            return fetch_from_mirror(spec, timeout=timeout)
        except Exception as exc:  # noqa: BLE001
            errors.append(f"github: {exc}")
    raise RuntimeError(f"could not acquire {spec.filename}: {'; '.join(errors)}")


def acquire(output_dir: Path, *, source: str = "auto", timeout: int = 180) -> dict:
    """Acquire all files, write ``PROVENANCE.json`` and return the provenance document."""
    output_dir.mkdir(parents=True, exist_ok=True)
    files_info: dict[str, dict] = {}
    failures: list[str] = []

    for spec in DATASET_FILES:
        target = output_dir / spec.filename
        existing = target.read_bytes() if target.is_file() else None
        try:
            data, used_source = resolve_file(
                spec, source=source, timeout=timeout, existing=existing
            )
        except Exception as exc:  # noqa: BLE001
            failures.append(f"{spec.filename}: {exc}")
            continue

        digest = sha256_bytes(data)
        if existing is None or existing != data:
            tmp_path = target.with_suffix(target.suffix + ".tmp")
            tmp_path.write_bytes(data)
            tmp_path.replace(target)

        line_endings = "CRLF" if digest == spec.official_crlf_sha256 else "LF"
        files_info[spec.filename] = {
            "partition": spec.partition,
            "path": f"data/raw/{spec.filename}",
            "size_bytes": len(data),
            "sha256": digest,
            "line_endings": line_endings,
            "source_used": used_source,
            "official_rar_url": spec.rar_url,
            "official_rar_sha256": spec.rar_sha256,
            "expected_official_crlf_sha256": spec.official_crlf_sha256,
            "expected_lf_sha256": spec.lf_sha256,
            "mirror_url": spec.mirror_url,
            "matches_official_crlf": digest == spec.official_crlf_sha256,
            "matches_lf_normalized_official": digest == spec.lf_sha256,
        }
        print(
            f"[OK] {spec.filename}: {len(data):,} bytes, sha256={digest[:16]}..., "
            f"source={used_source}, line_endings={line_endings}"
        )

    if failures:
        raise RuntimeError("dataset acquisition failed:\n  - " + "\n  - ".join(failures))

    provenance = {
        "dataset": "HTTP Dataset CSIC 2010",
        "authors": "Carmen Torrano-Gimenez, Alejandro Perez-Villegas, Gonzalo Alvarez Maranon",
        "institution": "Information Security Institute, Spanish National Research Council (CSIC)",
        "official_page_url": OFFICIAL_PAGE_URL,
        "official_page_archive_url": ARCHIVE_PAGE_URL,
        "archive_capture_date": ARCHIVE_CAPTURE_DATE,
        "acquired_at_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "acquire_source_mode": source,
        "verification": {
            "method": (
                "Each file is verified against recorded SHA-256 digests. The official RAR "
                "archives (Wayback Machine captures of 2012-06-20 of www.iec.csic.es/dataset) "
                "were extracted and their SHA-256 recorded; the LF-normalized mirror copies "
                "(GitHub msudol/Web-Application-Attack-Datasets, pinned commit) equal the "
                "official files after CRLF->LF normalization (verified byte-for-byte)."
            ),
            "mirror_repo": MIRROR_REPO_URL,
            "mirror_commit": MIRROR_COMMIT,
        },
        "usage_note": (
            "The official CSIC 2010 page distributes the dataset for testing web attack "
            "protection systems and does not state an explicit open-source licence. Raw "
            "dataset files are therefore not committed to this repository; they are "
            "reproducibly downloaded and verified by scripts/acquire_dataset.py."
        ),
        "files": files_info,
    }
    provenance_path = output_dir / "PROVENANCE.json"
    provenance_path.write_text(
        json.dumps(provenance, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return provenance


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="CSIC 2010 HTTP Dataset indirici ve SHA-256 dogrulayicisi"
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Ham dosyalarin yazilacagi dizin (varsayilan: data/raw)",
    )
    parser.add_argument(
        "--source",
        choices=("auto", "wayback", "github"),
        default="auto",
        help="auto: once resmi Wayback RAR, olmazsa GitHub aynasi",
    )
    parser.add_argument("--timeout", type=int, default=180, help="Indirme zaman asimi (saniye)")
    args = parser.parse_args(argv)

    try:
        provenance = acquire(args.output_dir, source=args.source, timeout=args.timeout)
    except Exception as exc:  # noqa: BLE001
        print(f"[HATA] Veri seti temin edilemedi: {exc}", file=sys.stderr)
        return 1

    print(f"\nCSIC 2010 veri seti dogrulandi. Koken dosyasi: {args.output_dir / 'PROVENANCE.json'}")
    for name, info in provenance["files"].items():
        print(
            f"  - {name}: {info['size_bytes']:,} bayt, "
            f"{info['line_endings']} satir sonu, {info['source_used']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
