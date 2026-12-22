"""Minimal PixInsight XISF 1.0 writer.

Writes a (H, W, 3) float32 RGB image as a valid XISF file that PixInsight,
Siril, and other XISF-aware tools can open.

XISF layout:
  Bytes 0-7:   signature  "XISF0100"
  Bytes 8-11:  uint32 LE  length of XML header block (NOT including the 16-byte preamble)
  Bytes 12-15: uint32 LE  reserved (0)
  Bytes 16-N:  XML header (UTF-8, no BOM)
  Bytes N-4095: zero padding to 4096-byte boundary
  Bytes 4096+: raw image data (planar float32, (C, H, W))

Reference: PixInsight XISF 1.0 Specification (monolithic files, Image, FITSKeyword)
"""
from __future__ import annotations

import struct
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from typing import Dict, Optional

import numpy as np

FULL_SCALE = 65535.0


def _keyword_text(val) -> str:
    """A keyword value as FITS writes it: text in single quotes, logicals as T / F."""
    if isinstance(val, (bool, np.bool_)):
        return "T" if val else "F"
    if isinstance(val, (int, float, np.integer, np.floating)):
        return str(val.item() if isinstance(val, np.generic) else val)
    return "'" + str(val).replace("'", "''") + "'"


def _bounds(data: np.ndarray) -> str:
    """The ``lower:upper`` range the values lie in, which the spec requires for floating point
    images: a reader maps it to black and white. 0:1 for normalised data, else 0:65535, widened
    where pixels reach further so that none is out of range."""
    lo, hi = float(np.nanmin(data)), float(np.nanmax(data))
    top = 1.0 if hi <= 1.0 else FULL_SCALE
    return f"{min(lo, 0.0):.9g}:{max(hi, top):.9g}"


def write_xisf(img: np.ndarray, output_path: str,
               header_meta: Optional[Dict[str, str]] = None) -> None:
    """Write a (H, W, 3) float32 RGB image to an XISF file.

    Args:
        img: Image array with shape (H, W, 3), any float dtype.
        output_path: Destination file path (should end in .xisf).
        header_meta: Optional dict of FITS-style keyword→value pairs to embed
                     as FITSKeyword elements in the XISF header.
    """
    if img.ndim != 3 or img.shape[2] != 3:
        raise ValueError(f"Expected (H, W, 3) array, got shape {img.shape}")

    H, W, _ = img.shape
    # Store as planar (C, H, W) float32, row-major
    data = np.ascontiguousarray(
        np.transpose(img.astype(np.float32), (2, 0, 1))
    )
    data_bytes = data.tobytes()
    data_len = len(data_bytes)

    # Data starts at byte 4096 (fixed attachment offset)
    data_offset = 4096

    # Build XML header
    root = ET.Element("xisf", {
        "version": "1.0",
        "xmlns": "http://www.pixinsight.com/xisf",
        "xmlns:xsi": "http://www.w3.org/2001/XMLSchema-instance",
        "xsi:schemaLocation":
            "http://www.pixinsight.com/xisf "
            "http://pixinsight.com/xisf/xisf-1.0.xsd",
    })

    from src.utils import atomic_path, read_version
    meta_el = ET.SubElement(root, "Metadata")
    ET.SubElement(meta_el, "Property", {
        "id": "XISF:CreationTime", "type": "TimePoint",
        "value": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")})
    ET.SubElement(meta_el, "Property", {
        "id": "XISF:CreatorApplication", "type": "String",
    }).text = f"OriginStack {read_version()}"

    image_el = ET.SubElement(root, "Image", {
        "geometry": f"{W}:{H}:3",
        "sampleFormat": "Float32",
        "bounds": _bounds(data),
        "colorSpace": "RGB",
        "pixelStorage": "Planar",
        "location": f"attachment:{data_offset}:{data_len}",
    })

    if header_meta:
        for key, val in header_meta.items():
            if val is None:
                continue
            ET.SubElement(image_el, "FITSKeyword", {
                "name": str(key)[:8].upper(),
                "value": _keyword_text(val),
                "comment": "",
            })

    xml_bytes = ET.tostring(root, encoding="utf-8", xml_declaration=True)

    # Build 16-byte XISF preamble
    # signature (8) + header_length uint32 LE (4) + reserved uint32 LE (4)
    header_length = len(xml_bytes)
    preamble = b"XISF0100" + struct.pack("<II", header_length, 0)

    # Pad entire header block to 4096 bytes
    header_block = preamble + xml_bytes
    if len(header_block) > data_offset:
        # Shouldn't happen for typical metadata sizes; extend block if needed
        # (16: the new offset can have more digits)
        data_offset_actual = ((len(header_block) + 16 + 4095) // 4096) * 4096
        # Rewrite location attribute with corrected offset
        image_el.set("location", f"attachment:{data_offset_actual}:{data_len}")
        xml_bytes = ET.tostring(root, encoding="utf-8", xml_declaration=True)
        header_length = len(xml_bytes)
        preamble = b"XISF0100" + struct.pack("<II", header_length, 0)
        header_block = preamble + xml_bytes
        pad_to = data_offset_actual
    else:
        pad_to = data_offset

    header_block = header_block.ljust(pad_to, b"\x00")

    with atomic_path(output_path) as tmp, open(tmp, "wb") as fh:
        fh.write(header_block)
        fh.write(data_bytes)
