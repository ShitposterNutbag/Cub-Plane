#!/usr/bin/env python3
"""Create grid-cell test images from PiperCubMaster.png without modifying the master.

The source image is expected to be a 1064x1064 PNG divided into a 16x16 grid
with columns A-P and rows 1-16. Only requested grid cells are altered.
"""

from __future__ import annotations

import argparse
import binascii
import re
import struct
import zlib
from pathlib import Path

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
GRID_SIZE = 16
EXPECTED_SIZE = 1064
COL_NAMES = "ABCDEFGHIJKLMNOP"

COLORS = {
    "black": (0, 0, 0),
    "white": (255, 255, 255),
    "gray": (128, 128, 128),
    "brown": (150, 75, 0),
}
PATTERNS = tuple(COLORS) + ("checker",)


class PngError(ValueError):
    """Raised when the PNG cannot be safely edited by this utility."""


def parse_range_list(value: str, *, labels: str | None, minimum: int, maximum: int) -> list[int]:
    """Parse comma-separated single values and inclusive ranges."""
    result: set[int] = set()
    for raw_part in value.split(","):
        part = raw_part.strip().upper()
        if not part:
            continue
        if "-" in part:
            start_raw, end_raw = [piece.strip().upper() for piece in part.split("-", 1)]
        else:
            start_raw = end_raw = part

        start = parse_one(start_raw, labels=labels)
        end = parse_one(end_raw, labels=labels)
        if start > end:
            start, end = end, start
        for item in range(start, end + 1):
            if item < minimum or item > maximum:
                raise argparse.ArgumentTypeError(f"value {item} is outside {minimum}-{maximum}")
            result.add(item)

    if not result:
        raise argparse.ArgumentTypeError("at least one value is required")
    return sorted(result)


def parse_one(value: str, *, labels: str | None) -> int:
    if labels is not None:
        if len(value) != 1 or value not in labels:
            raise argparse.ArgumentTypeError(f"column must be one of {labels}")
        return labels.index(value) + 1
    if not re.fullmatch(r"\d+", value):
        raise argparse.ArgumentTypeError("row values must be numbers")
    return int(value)


def cell_bounds(index_1_based: int) -> tuple[int, int]:
    """Return half-open pixel bounds for a grid index using exact 1064/16 splits."""
    start = ((index_1_based - 1) * EXPECTED_SIZE) // GRID_SIZE
    end = (index_1_based * EXPECTED_SIZE) // GRID_SIZE
    return start, end


def read_chunks(path: Path) -> list[tuple[bytes, bytes]]:
    data = path.read_bytes()
    if not data.startswith(PNG_SIGNATURE):
        raise PngError(f"{path} is not a PNG file")
    offset = len(PNG_SIGNATURE)
    chunks: list[tuple[bytes, bytes]] = []
    while offset < len(data):
        if offset + 8 > len(data):
            raise PngError("truncated PNG chunk header")
        length = struct.unpack(">I", data[offset : offset + 4])[0]
        chunk_type = data[offset + 4 : offset + 8]
        chunk_data = data[offset + 8 : offset + 8 + length]
        crc = data[offset + 8 + length : offset + 12 + length]
        if len(chunk_data) != length or len(crc) != 4:
            raise PngError("truncated PNG chunk data")
        actual_crc = binascii.crc32(chunk_type + chunk_data) & 0xFFFFFFFF
        expected_crc = struct.unpack(">I", crc)[0]
        if actual_crc != expected_crc:
            raise PngError(f"CRC mismatch in {chunk_type.decode('ascii', 'replace')} chunk")
        chunks.append((chunk_type, chunk_data))
        offset += 12 + length
        if chunk_type == b"IEND":
            break
    return chunks


def paeth(a: int, b: int, c: int) -> int:
    p = a + b - c
    pa = abs(p - a)
    pb = abs(p - b)
    pc = abs(p - c)
    if pa <= pb and pa <= pc:
        return a
    if pb <= pc:
        return b
    return c


def unfilter(raw: bytes, width: int, height: int, bpp: int) -> bytearray:
    stride = width * bpp
    rows = bytearray(height * stride)
    pos = 0
    for y in range(height):
        filter_type = raw[pos]
        pos += 1
        scan = bytearray(raw[pos : pos + stride])
        pos += stride
        prior_start = (y - 1) * stride
        out_start = y * stride
        for x in range(stride):
            left = scan[x - bpp] if x >= bpp else 0
            up = rows[prior_start + x] if y else 0
            up_left = rows[prior_start + x - bpp] if y and x >= bpp else 0
            if filter_type == 0:
                value = scan[x]
            elif filter_type == 1:
                value = (scan[x] + left) & 0xFF
            elif filter_type == 2:
                value = (scan[x] + up) & 0xFF
            elif filter_type == 3:
                value = (scan[x] + ((left + up) // 2)) & 0xFF
            elif filter_type == 4:
                value = (scan[x] + paeth(left, up, up_left)) & 0xFF
            else:
                raise PngError(f"unsupported PNG filter type {filter_type}")
            scan[x] = value
        rows[out_start : out_start + stride] = scan
    return rows


def filter_none(rows: bytes, width: int, height: int, bpp: int) -> bytes:
    stride = width * bpp
    output = bytearray()
    for y in range(height):
        output.append(0)
        start = y * stride
        output.extend(rows[start : start + stride])
    return bytes(output)


def load_png(path: Path) -> tuple[list[tuple[bytes, bytes]], bytearray, int, int, int, int]:
    chunks = read_chunks(path)
    ihdr = next((data for chunk_type, data in chunks if chunk_type == b"IHDR"), None)
    if ihdr is None:
        raise PngError("missing IHDR chunk")
    width, height, bit_depth, color_type, compression, filter_method, interlace = struct.unpack(">IIBBBBB", ihdr)
    if (width, height) != (EXPECTED_SIZE, EXPECTED_SIZE):
        raise PngError(f"expected {EXPECTED_SIZE}x{EXPECTED_SIZE}, got {width}x{height}")
    if bit_depth != 8 or compression != 0 or filter_method != 0 or interlace != 0:
        raise PngError("only non-interlaced 8-bit PNG images are supported")
    channels_by_type = {0: 1, 2: 3, 4: 2, 6: 4}
    if color_type not in channels_by_type:
        raise PngError("palette PNGs are not supported; use RGB/RGBA/grayscale PiperCubMaster.png")
    channels = channels_by_type[color_type]
    compressed = b"".join(data for chunk_type, data in chunks if chunk_type == b"IDAT")
    rows = unfilter(zlib.decompress(compressed), width, height, channels)
    return chunks, rows, width, height, channels, color_type


def write_png(path: Path, chunks: list[tuple[bytes, bytes]], rows: bytes, width: int, height: int, channels: int) -> None:
    encoded = zlib.compress(filter_none(rows, width, height, channels), level=9)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as handle:
        handle.write(PNG_SIGNATURE)
        for chunk_type, chunk_data in chunks:
            if chunk_type == b"IDAT":
                continue
            if chunk_type == b"IEND":
                write_chunk(handle, b"IDAT", encoded)
            write_chunk(handle, chunk_type, chunk_data)


def write_chunk(handle, chunk_type: bytes, chunk_data: bytes) -> None:
    handle.write(struct.pack(">I", len(chunk_data)))
    handle.write(chunk_type)
    handle.write(chunk_data)
    handle.write(struct.pack(">I", binascii.crc32(chunk_type + chunk_data) & 0xFFFFFFFF))


def set_pixel(rows: bytearray, offset: int, channels: int, rgb: tuple[int, int, int]) -> None:
    if channels == 1:
        rows[offset] = round(sum(rgb) / 3)
    elif channels == 2:
        rows[offset] = round(sum(rgb) / 3)
        # Alpha channel at offset + 1 is intentionally preserved.
    else:
        rows[offset : offset + 3] = bytes(rgb)
        # Alpha channel, when present, is intentionally preserved.


def apply_pattern(rows: bytearray, rows_requested: list[int], cols_requested: list[int], channels: int, pattern: str) -> None:
    stride = EXPECTED_SIZE * channels
    for row in rows_requested:
        y0, y1 = cell_bounds(row)
        for col in cols_requested:
            x0, x1 = cell_bounds(col)
            for y in range(y0, y1):
                for x in range(x0, x1):
                    if pattern == "checker":
                        rgb = COLORS["black"] if (row + col) % 2 == 1 else COLORS["white"]
                    else:
                        rgb = COLORS[pattern]
                    set_pixel(rows, y * stride + x * channels, channels, rgb)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Modify selected 16x16 grid cells in a copy of PiperCubMaster.png.")
    parser.add_argument("--input", default="PiperCubMaster.png", help="source PNG; default: PiperCubMaster.png")
    parser.add_argument("--rows", required=True, help="rows to modify, e.g. 6-9 or 1,3,5")
    parser.add_argument("--cols", required=True, help="columns to modify, e.g. A-P or A,C,F")
    parser.add_argument("--pattern", required=True, choices=PATTERNS, help="fill pattern")
    parser.add_argument("--output", required=True, help="output path, normally under tests/")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    source = Path(args.input)
    output = Path(args.output)
    try:
        rows_requested = parse_range_list(args.rows, labels=None, minimum=1, maximum=GRID_SIZE)
        cols_requested = parse_range_list(args.cols, labels=COL_NAMES, minimum=1, maximum=GRID_SIZE)
        if output.parts[:1] != ("tests",):
            raise argparse.ArgumentTypeError("--output must be inside tests/")
        chunks, pixels, width, height, channels, _color_type = load_png(source)
        apply_pattern(pixels, rows_requested, cols_requested, channels, args.pattern)
        write_png(output, chunks, pixels, width, height, channels)
    except (OSError, PngError, argparse.ArgumentTypeError, zlib.error) as exc:
        parser.exit(1, f"error: {exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
