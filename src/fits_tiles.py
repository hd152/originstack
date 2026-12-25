"""Tile-compressed FITS images (``.fits.fz``): RICE_1, GZIP_1, GZIP_2 and uncompressed tiles, whole
numbers or quantised floats with and without dithering (FITS standard 4.0, section 10).

Rice tiles are decoded side by side, one pixel of every tile at a time, which numpy does well for
the usual one tile per image row.
"""
from __future__ import annotations

import gzip
import math
import re
from functools import lru_cache
from typing import Dict, List

import numpy as np

_TABLE_KEY = re.compile(r'(?:T(?:CTYP|CUNI|CRPX|CRVL|CDLT|RPOS)\d+|CHECKSUM|DATASUM|Z(?:IMAGE|CMPTYPE|BITPIX|'
                        r'NAXIS\d*|TILE\d+|SIMPLE|TENSION|PCOUNT|GCOUNT|MASKCMP|EXTEND|BLOCKED|HECKSUM|DATASUM|'
                        r'QUANTIZ|DITHER0|BLANK|NAME\d+|VAL\d+))\Z')
_DTYPE = {8: 'u1', 16: 'i2', 32: 'i4', 64: 'i8', -32: 'f4', -64: 'f8'}


def image_header(table):
    """The header of the image a compressed table holds."""
    from src.fits_file import Card
    h = table.without_structure()
    h.cards = [c for c in h.cards if not _TABLE_KEY.match(c.keyword)]
    h._index = None
    if h.get('EXTNAME') == 'COMPRESSED_IMAGE':
        h.remove('EXTNAME')
    primary = 'ZSIMPLE' in table
    top = [Card('SIMPLE', table['ZSIMPLE'], table.comments['ZSIMPLE']) if primary else Card('XTENSION', 'IMAGE')]
    for key in ['BITPIX', 'NAXIS'] + [f'NAXIS{i + 1}' for i in range(int(table['ZNAXIS']))]:
        top.append(Card(key, table['Z' + key], table.comments['Z' + key]))
    if not primary:
        top += [Card('PCOUNT', table.get('ZPCOUNT', 0)), Card('GCOUNT', table.get('ZGCOUNT', 1))]
    h.cards = top + h.cards
    h._index = None
    for key in ('BSCALE', 'BZERO'):
        if table.get(key):
            h[key] = table[key]
    if h['BITPIX'] > 0 and 'BLANK' not in h and 'ZBLANK' in table:
        h['BLANK'] = table['ZBLANK']
    return h


def decompress(table, header) -> np.ndarray:
    """The stored pixels of a compressed image. ``ValueError`` for a method that is not supported."""
    method = str(header['ZCMPTYPE']).strip()
    if method not in ('RICE_1', 'RICE_ONE', 'GZIP_1', 'GZIP_2', 'NOCOMPRESS'):
        raise ValueError(f'FITS compression {method} is not supported (RICE_1, GZIP_1 and GZIP_2 are): '
                         'uncompress the file with funpack first')
    ndim, bitpix = int(header['ZNAXIS']), int(header['ZBITPIX'])
    shape = tuple(int(header[f'ZNAXIS{i}']) for i in range(ndim, 0, -1))
    tile = tuple(int(header.get(f'ZTILE{i}', shape[-1] if i == 1 else 1)) for i in range(ndim, 0, -1))
    out = np.empty(shape, _DTYPE[bitpix])
    names = {n.upper() for n in table.names}
    heap = table.heap()

    def column(name):
        if name not in names:
            return None
        i = [n.upper() for n in table.names].index(name)
        size = {'B': 1, 'I': 2, 'J': 4, 'E': 4, 'K': 8, 'D': 8}[re.search(r'[PQ]([A-Z])', table.forms[i]).group(1)]
        where = table.field(name).astype(np.int64)
        return np.column_stack([where[:, 0] * size, where[:, 1]])

    packed, zipped, plain = (column(n) for n in ('COMPRESSED_DATA', 'GZIP_COMPRESSED_DATA', 'UNCOMPRESSED_DATA'))
    scale = table.field('ZSCALE') if 'ZSCALE' in names else None
    zero = table.field('ZZERO') if 'ZZERO' in names else None
    blanks = table.field('ZBLANK') if 'ZBLANK' in names else None
    blank = header.get('ZBLANK')
    dither = str(header.get('ZQUANTIZ', 'NO_DITHER')).strip()
    seed = int(header.get('ZDITHER0', 0))

    places = [tuple(slice(k * t, min((k + 1) * t, n)) for k, t, n in zip(index, tile, shape))
              for index in np.ndindex(*(-(-n // t) for n, t in zip(shape, tile)))]
    sizes = [math.prod(s.stop - s.start for s in p) for p in places]
    rice: Dict[int, np.ndarray] = {}
    if method.startswith('RICE'):
        options = {str(header[f'ZNAME{i}']).strip(): int(header[f'ZVAL{i}']) for i in range(1, 10)
                   if f'ZNAME{i}' in header and f'ZVAL{i}' in header}
        groups: Dict[int, List[int]] = {}
        for row, n in enumerate(sizes):
            if packed[row, 0]:
                groups.setdefault(n, []).append(row)
        words = _words(heap)
        for n, rows in groups.items():
            values = _rice(heap, words, packed[rows, 1], n, options.get('BLOCKSIZE', 32), options.get('BYTEPIX', 4))
            rice.update(zip(rows, values))
    for row, (place, n) in enumerate(zip(places, sizes)):
        target = out[place]
        if not packed[row, 0]:                  # a tile that would not quantise: stored without loss
            if zipped is not None:
                data = np.frombuffer(gzip.decompress(_bytes(heap, zipped[row])), f'>{_DTYPE[bitpix]}')
            elif plain is not None:
                data = np.frombuffer(_bytes(heap, plain[row]), f'>{_DTYPE[bitpix]}')
            else:
                raise ValueError('a compressed tile is empty')
            out[place] = data.reshape(target.shape)
            continue
        if row in rice:
            data = rice.pop(row)
        else:
            content = _bytes(heap, packed[row])
            if method != 'NOCOMPRESS':
                content = gzip.decompress(content)
            width = len(content) // n
            if method == 'GZIP_2':
                content = np.frombuffer(content, np.uint8).reshape(width, n).T.tobytes()
            kind = 'u1' if width == 1 else f'>{"f" if bitpix < 0 and scale is None else "i"}{width}'
            data = np.frombuffer(content, kind)
        if scale is None:
            out[place] = data.reshape(target.shape)
            continue
        missing = None if blanks is None and blank is None else data == (blank if blanks is None else blanks[row])
        values = _unquantise(data, float(scale[row]), float(zero[row]), dither, row + seed, out.dtype)
        if missing is not None:
            values[missing] = np.nan
        out[place] = values.reshape(target.shape)
    return out


def _bytes(heap: np.ndarray, where) -> bytes:
    return heap[where[1]:where[1] + where[0]].tobytes()


# --------------------------------------------------------------------- dithering

_N_RANDOM = 10000


@lru_cache(maxsize=1)
def _random() -> np.ndarray:
    """The standard's random sequence (its appendix I)."""
    out, seed = np.empty(_N_RANDOM, np.float32), 1
    for i in range(_N_RANDOM):
        seed = 16807 * seed % 2147483647
        out[i] = seed / 2147483647.0
    return out


def _unquantise(data, scale: float, zero: float, dither: str, row: int, dtype) -> np.ndarray:
    if not dither.startswith('SUBTRACTIVE_DITHER'):
        return (data * scale + zero).astype(dtype)
    rnd = _random()
    start, parts, need = (row - 1) % _N_RANDOM, [], data.size
    while need > 0:
        part = rnd[int(rnd[start] * np.float32(500)):][:need]
        parts.append(part)
        need -= part.size
        start = (start + 1) % _N_RANDOM
    out = ((data.astype(np.float64) - np.concatenate(parts) + 0.5) * scale + zero).astype(dtype)
    if dither.endswith('2'):
        out[data == -2147483646] = 0.0
    return out


# --------------------------------------------------------------------- Rice

def _words(heap: np.ndarray) -> np.ndarray:
    padded = np.zeros((heap.size + 3) // 4 * 4 + 16, np.uint8)
    padded[:heap.size] = heap
    return padded.view('>u4').astype(np.uint64)


def _rice(heap, words, starts, n: int, block: int, width: int) -> np.ndarray:
    """``(tiles, n)`` whole numbers from Rice-coded tiles of ``n`` pixels at byte ``starts``."""
    id_bits, raw_id = {1: (3, 6), 2: (4, 14), 4: (5, 25)}[width]
    raw_bits = 8 * width
    u32, u31, u5 = np.uint64(32), np.int64(31), np.int64(5)
    last_word = words.size - 2

    def ahead(at):                              # the next 32 bits (as the low half of a uint64)
        w = np.minimum(at >> u5, last_word)
        return (((words[w] << u32) | words[w + 1]) << (at & u31).astype(np.uint64)) >> u32

    out = np.empty((n, len(starts)), f'u{width}')
    last = np.zeros(len(starts), np.uint64)
    for k in range(width):
        last = (last << np.uint64(8)) | heap[starts + k]
    at = (np.asarray(starts, np.int64) + width) * 8
    mask = np.uint64((1 << raw_bits) - 1)
    one = np.uint64(1)
    for i0 in range(0, n, block):
        code = (ahead(at) >> np.uint64(32 - id_bits)).astype(np.int64) - 1
        at = at + id_bits
        flat, raw = code < 0, code == raw_id
        some_flat, some_raw = bool(flat.any()), bool(raw.any())
        low = np.where(flat | raw, 0, code)
        ulow, down = low.astype(np.uint64), (32 - low).astype(np.uint64)
        for i in range(i0, min(i0 + block, n)):
            bits = ahead(at)
            zeros = 32 - np.frexp(bits.astype(np.float64))[1].astype(np.int64)
            step = zeros + 1
            if (zeros == 32).any():             # a longer run of zeros than one look shows
                more = (zeros == 32) & ~flat & ~raw
                step[zeros == 32] = 32
                while more.any():
                    nxt = 32 - np.frexp(ahead(at + step).astype(np.float64))[1].astype(np.int64)
                    zeros = np.where(more, zeros + nxt, zeros)
                    step = np.where(more, step + nxt + (nxt < 32), step)
                    more &= (nxt == 32) & (at + step < 32 * words.size)
            after = at + step
            diff = (zeros.astype(np.uint64) << ulow) | (ahead(after) >> down)
            after = after + low
            if some_raw:
                diff = np.where(raw, bits >> np.uint64(32 - raw_bits), diff)
                after = np.where(raw, at + raw_bits, after)
            if some_flat:
                diff = np.where(flat, np.uint64(0), diff)
                after = np.where(flat, at, after)
            at = after
            last = (last + ((diff >> one) ^ (np.uint64(0) - (diff & one)))) & mask
            out[i] = last
    kind = 'u1' if width == 1 else f'i{width}'
    return np.ascontiguousarray(out.T).view(kind)
