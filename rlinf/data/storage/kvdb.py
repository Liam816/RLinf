# Copyright 2026 The RLinf Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Shared random-access KVDB storage reader and bounded PyAV video helpers."""

from __future__ import annotations

import io
import os
import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np

_UINT64 = struct.Struct("<Q")
_MAX_KEY_BYTES = 4096


@dataclass(frozen=True)
class KVDBValueRef:
    """Byte range containing one value in a KVDB file."""

    offset: int
    length: int


class BoundedKVDBValue(io.RawIOBase):
    """Seekable read-only view over exactly one KVDB value.

    Reads use :func:`os.pread`, so multiple PyAV containers can share a file
    descriptor without sharing or racing on a seek position.
    """

    def __init__(self, fd: int, value_ref: KVDBValueRef):
        super().__init__()
        self._fd = fd
        self._offset = int(value_ref.offset)
        self._length = int(value_ref.length)
        self._position = 0

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        self._checkClosed()
        return self._position

    def read(self, size: int = -1) -> bytes:
        self._checkClosed()
        remaining = self._length - self._position
        if size is None or size < 0:
            size = remaining
        size = min(int(size), remaining)
        if size <= 0:
            return b""
        data = os.pread(self._fd, size, self._offset + self._position)
        self._position += len(data)
        return data

    def readinto(self, buffer) -> int:
        data = self.read(len(buffer))
        buffer[: len(data)] = data
        return len(data)

    def seek(self, offset: int, whence: int = os.SEEK_SET) -> int:
        self._checkClosed()
        if whence == os.SEEK_SET:
            position = int(offset)
        elif whence == os.SEEK_CUR:
            position = self._position + int(offset)
        elif whence == os.SEEK_END:
            position = self._length + int(offset)
        else:
            raise ValueError(f"Unsupported whence: {whence}")
        if position < 0:
            raise ValueError(f"Cannot seek before value start: {position}")
        self._position = min(position, self._length)
        return self._position


def scan_kvdb(path: str | Path) -> dict[str, KVDBValueRef]:
    """Scan KVDB record headers without loading any value payload."""
    path = Path(path)
    file_size = path.stat().st_size
    index: dict[str, KVDBValueRef] = {}

    with path.open("rb") as stream:
        while stream.tell() < file_size:
            record_offset = stream.tell()
            key_len_raw = stream.read(_UINT64.size)
            if len(key_len_raw) != _UINT64.size:
                raise ValueError(
                    f"Truncated key length at byte {record_offset} in {path}"
                )
            key_length = _UINT64.unpack(key_len_raw)[0]
            if key_length == 0 or key_length > _MAX_KEY_BYTES:
                raise ValueError(
                    f"Invalid key length {key_length} at byte {record_offset} in {path}"
                )

            key_raw = stream.read(key_length)
            if len(key_raw) != key_length:
                raise ValueError(f"Truncated key at byte {record_offset} in {path}")
            try:
                key = key_raw.decode("utf-8")
            except UnicodeDecodeError as exc:
                raise ValueError(
                    f"KVDB key at byte {record_offset} is not UTF-8"
                ) from exc
            if key in index:
                raise ValueError(f"Duplicate KVDB key {key!r} in {path}")

            value_len_raw = stream.read(_UINT64.size)
            if len(value_len_raw) != _UINT64.size:
                raise ValueError(f"Truncated value length for key {key!r} in {path}")
            value_length = _UINT64.unpack(value_len_raw)[0]
            value_offset = stream.tell()
            value_end = value_offset + value_length
            if value_length == 0 or value_end > file_size:
                raise ValueError(
                    f"Invalid value length {value_length} for key {key!r} in {path}; "
                    f"value_end={value_end}, file_size={file_size}"
                )
            index[key] = KVDBValueRef(value_offset, value_length)
            stream.seek(value_end)
        final_position = stream.tell()

    if final_position != file_size:
        raise ValueError(
            f"KVDB scan ended at {final_position}, expected file size {file_size}: {path}"
        )
    return index


def decode_kvdb_video_frame(
    fd: int,
    value_ref: KVDBValueRef,
    frame_index: int,
    fps: int,
) -> np.ndarray:
    """Decode one frame from a KVDB MP4 value."""
    import av

    view = BoundedKVDBValue(fd, value_ref)
    closest_image = None
    closest_delta = float("inf")
    target_seconds = frame_index / fps
    try:
        with av.open(view, mode="r", format="mp4") as container:
            stream = container.streams.video[0]
            stream.thread_type = "NONE"
            stream.codec_context.thread_count = 1
            target_pts = round(target_seconds / float(stream.time_base))
            container.seek(
                target_pts,
                stream=stream,
                any_frame=False,
                backward=True,
            )
            for frame in container.decode(stream):
                if frame.pts is None:
                    continue
                timestamp = float(frame.pts * stream.time_base)
                delta = abs(timestamp - target_seconds)
                if delta < closest_delta:
                    closest_delta = delta
                    closest_image = frame.to_ndarray(format="rgb24")
                if timestamp >= target_seconds:
                    break
    finally:
        view.close()

    tolerance = 1.0 / (2 * fps)
    if closest_image is None or closest_delta > tolerance + 1e-6:
        raise RuntimeError(
            f"Could not decode frame {frame_index} at {target_seconds:.6f}s "
            f"within tolerance {tolerance:.6f}s; delta={closest_delta:.6f}s"
        )
    return closest_image
