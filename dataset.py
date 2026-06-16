from __future__ import annotations

from pathlib import Path
import shutil
import tarfile
import urllib.request


UTKFACE_URL = (
    "https://huggingface.co/datasets/py97/UTKFace-Cropped/resolve/main/"
    "UTKFace.tar.gz?download=true"
)


def _safe_extract_tar(tar: tarfile.TarFile, destination: Path) -> None:
    destination = destination.resolve()
    for member in tar.getmembers():
        member_path = (destination / member.name).resolve()
        if destination not in member_path.parents and member_path != destination:
            raise RuntimeError(f"Unsafe tar entry path: {member.name}")
    tar.extractall(destination)


def download_and_unpack_utkface(
    dataset_url: str = UTKFACE_URL,
    target_dir: str | Path = "datasets/UTKFace",
    force_download: bool = False,
    remove_archive: bool = True,
) -> Path:
    """Download and extract UTKFace into datasets/UTKFace.

    Args:
            dataset_url: URL to the UTKFace tar.gz archive.
            target_dir: Directory where extracted UTKFace files should live.
            force_download: Re-download archive and re-extract even if target has files.
            remove_archive: Remove the downloaded archive after successful extraction.

    Returns:
            The resolved path to the target dataset directory.
    """
    target = Path(target_dir)
    target.parent.mkdir(parents=True, exist_ok=True)

    if target.exists() and any(target.iterdir()) and not force_download:
        return target.resolve()

    archive_path = target.parent / "UTKFace.tar.gz"
    temp_extract_dir = target.parent / "_utkface_extract_tmp"

    if force_download and archive_path.exists():
        archive_path.unlink()
    if temp_extract_dir.exists():
        shutil.rmtree(temp_extract_dir)

    urllib.request.urlretrieve(dataset_url, archive_path)

    temp_extract_dir.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive_path, mode="r:gz") as archive:
        _safe_extract_tar(archive, temp_extract_dir)

    extracted_items = [p for p in temp_extract_dir.iterdir()]
    source_dir = temp_extract_dir
    if (
        len(extracted_items) == 1
        and extracted_items[0].is_dir()
        and extracted_items[0].name.lower().startswith("utkface")
    ):
        source_dir = extracted_items[0]

    if target.exists():
        shutil.rmtree(target)
    target.mkdir(parents=True, exist_ok=True)

    for item in source_dir.iterdir():
        shutil.move(str(item), str(target / item.name))

    shutil.rmtree(temp_extract_dir, ignore_errors=True)
    if remove_archive and archive_path.exists():
        archive_path.unlink()

    return target.resolve()
