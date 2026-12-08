# Storage backend abstraction for uploaded & sample PDFs (local disk in dev, S3 in prod).
# Keeping both behind one async Protocol lets upload/indexing handlers stay storage-agnostic.

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any, Protocol


class StorageBackend(Protocol):
    # Handling async interface for reading and writing raw document bytes.

    async def save(self, key: str, data: bytes) -> str: ...

    async def load(self, key: str) -> bytes: ...

    async def exists(self, key: str) -> bool: ...

    async def list_keys(self, prefix: str = "") -> list[str]: ...


class LocalStorage:
    # Handling stores PDFs under a local directory on disk (used when STORAGE_BACKEND=local).

    def __init__(self, base_dir: str | Path) -> None:
        self.base_dir = Path(base_dir).resolve()
        self.base_dir.mkdir(parents=True, exist_ok=True)

    def _safe_path(self, key: str) -> Path:
        # Guard against directory traversal (e.g., `../../etc/passwd` in a filename)
        clean = key.lstrip("/\\")
        target = (self.base_dir / clean).resolve()
        if target != self.base_dir and self.base_dir not in target.parents:
            raise ValueError(f"Unsafe storage key outside base directory: {key!r}")
        return target

    async def save(self, key: str, data: bytes) -> str:
        # Writing bytes to `base_dir/key` and return the normalized storage key.
        target = self._safe_path(key)

        def _write() -> None:
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)

        await asyncio.to_thread(_write)
        return target.relative_to(self.base_dir).as_posix()

    async def load(self, key: str) -> bytes:
        # Reading bytes from `base_dir/key`.
        target = self._safe_path(key)
        return await asyncio.to_thread(target.read_bytes)

    async def exists(self, key: str) -> bool:
        # Checking if `key` exists on disk.
        target = self._safe_path(key)
        return await asyncio.to_thread(target.exists)

    async def list_keys(self, prefix: str = "") -> list[str]:
        # Listing stored relative keys matching `prefix`.

        def _scan() -> list[str]:
            keys: list[str] = []
            for path in self.base_dir.rglob("*"):
                if path.is_file():
                    rel = path.relative_to(self.base_dir).as_posix()
                    if rel.startswith(prefix):
                        keys.append(rel)
            return sorted(keys)

        return await asyncio.to_thread(_scan)


class S3Storage:
    # Handling stores PDFs in an AWS S3 bucket (used when STORAGE_BACKEND=s3).

    def __init__(self, bucket: str, region: str) -> None:
        import boto3

        self.bucket = bucket
        self.region = region
        self._client = boto3.client("s3", region_name=region)

    async def save(self, key: str, data: bytes) -> str:
        # Uploading `data` to `s3://bucket/key` and return the object key.
        clean_key = key.lstrip("/")
        await asyncio.to_thread(
            self._client.put_object,
            Bucket=self.bucket,
            Key=clean_key,
            Body=data,
            ContentType="application/pdf",
        )
        return clean_key

    async def load(self, key: str) -> bytes:
        # Downloading object bytes from S3.
        clean_key = key.lstrip("/")

        def _get() -> bytes:
            resp = self._client.get_object(Bucket=self.bucket, Key=clean_key)
            return resp["Body"].read()

        return await asyncio.to_thread(_get)

    async def exists(self, key: str) -> bool:
        # Checking whether an S3 object exists via HeadObject.
        from botocore.exceptions import ClientError

        clean_key = key.lstrip("/")

        def _head() -> bool:
            try:
                self._client.head_object(Bucket=self.bucket, Key=clean_key)
                return True
            except ClientError:
                return False

        return await asyncio.to_thread(_head)

    async def list_keys(self, prefix: str = "") -> list[str]:
        # Listing all S3 object keys starting with `prefix`.

        def _list() -> list[str]:
            paginator = self._client.get_paginator("list_objects_v2")
            keys: list[str] = []
            for page in paginator.paginate(Bucket=self.bucket, Prefix=prefix):
                for item in page.get("Contents", []):
                    keys.append(item["Key"])
            return sorted(keys)

        return await asyncio.to_thread(_list)


def get_storage_backend(cfg: Any | None = None) -> StorageBackend:
    # Picking LocalStorage or S3Storage based on `STORAGE_BACKEND`.
    from backend.core.config import settings as default_settings

    active = cfg or default_settings
    if active.storage_backend == "s3":
        return S3Storage(bucket=active.s3_bucket, region=active.aws_region)
    return LocalStorage(base_dir=active.local_docs_dir)
