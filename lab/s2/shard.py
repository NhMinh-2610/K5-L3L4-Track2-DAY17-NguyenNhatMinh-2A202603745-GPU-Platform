"""Stable, balanced ownership of parcel IDs across independent processes."""
from __future__ import annotations

import hashlib


def shard_key(parcel_id: str) -> str:
    # Include the sequence number to avoid concentrating a busy depot on one rank.
    return parcel_id


def shard_of(key: str, n: int) -> int:
    if n < 1:
        raise ValueError("n must be positive")
    digest = hashlib.blake2b(key.encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "big") % n
