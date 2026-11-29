"""Shared request helpers: bounded reads and safe base64 decoding."""

import base64
import binascii

from fastapi import HTTPException, UploadFile

_CHUNK = 1024 * 1024


async def read_limited(upload: UploadFile, max_bytes: int) -> bytes:
    """Read an upload, aborting with 413 as soon as it exceeds `max_bytes`."""
    buf = bytearray()
    while chunk := await upload.read(_CHUNK):
        buf.extend(chunk)
        if len(buf) > max_bytes:
            raise HTTPException(status_code=413, detail=f"File too large (limit {max_bytes // (1024 * 1024)} MB).")
    return bytes(buf)


def decode_base64_image(data: str, max_bytes: int) -> bytes:
    """Decode a (possibly data-URL prefixed) base64 image. Raises 400 / 413 only."""
    if "," in data:
        data = data.split(",", 1)[1]
    # base64 inflates size by ~4/3; reject before decoding to avoid allocating huge buffers.
    if len(data) > max_bytes * 4 // 3 + 4:
        raise HTTPException(status_code=413, detail=f"Image too large (limit {max_bytes // (1024 * 1024)} MB).")
    try:
        return base64.b64decode(data, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise HTTPException(status_code=400, detail="Invalid base64 image data.") from exc
