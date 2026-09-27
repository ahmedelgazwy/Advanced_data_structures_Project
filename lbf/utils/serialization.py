"""Binary framing for serialized filters and models.

Memory is always reported as the length of these byte strings (the plan's
rule: "memory = actual serialized bytes", never an estimate from parameter
counts). Every blob starts with a 4-byte magic and a 1-byte format version so
a reader can reject data written for a different component.
"""

from __future__ import annotations

import struct


class FormatError(ValueError):
    """Raised when a byte string does not hold the expected component."""


def pack_header(magic: bytes, version: int) -> bytes:
    if len(magic) != 4:
        raise ValueError("magic must be exactly 4 bytes")
    return magic + struct.pack("<B", version)


def check_header(blob: bytes, magic: bytes, version: int) -> int:
    """Validate the header and return the offset of the payload."""
    if len(blob) < 5 or blob[:4] != magic:
        raise FormatError(f"expected magic {magic!r}, got {bytes(blob[:4])!r}")
    (found,) = struct.unpack_from("<B", blob, 4)
    if found != version:
        raise FormatError(f"unsupported {magic!r} format version {found} (expected {version})")
    return 5
