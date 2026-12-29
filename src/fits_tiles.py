"""Tile-compressed FITS images (``.fits.fz``): RICE_1, GZIP_1, GZIP_2 and uncompressed tiles, whole
numbers or quantised floats with and without dithering (FITS standard 4.0, section 10). ``compress``
writes them, one tile per image row.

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


def table_keyword(keyword: str) -> bool:
    """Whether a card describes the compressed table, not the image in it."""
    return bool(_TABLE_KEY.match(keyword))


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


# --------------------------------------------------------------------- writing

_NULL = -2147483647        # a missing pixel (NaN)
_ZERO = -2147483646        # a pixel of exactly 0, which often means "no data here"
_LOWEST = -2147483637      # a row's faintest pixel: the values below it are reserved
_RANGE = 2 * 2147483647 - 10
_BLOCKSIZE = 32
_ROWS = 256                # rows coded at a time


def _lower_median(a: np.ndarray) -> float:
    k = (a.size - 1) // 2
    return float(np.partition(a, k)[k])


def _row_noise(v: np.ndarray) -> float:
    """The noise of a row (float64, no gaps), from differences between pixels two apart, so neither
    gradients nor a colour mosaic count: the smallest of cfitsio's three estimates, 0 when there is
    none. Flat stretches (clipped, or filled in) are left out."""
    if v.size < 9:
        return 0.0
    c, a, e = v[4:-4], v[2:-6], v[6:-2]
    d2, d3 = np.abs(c - e), np.abs(2.0 * c - a - e)
    d5 = np.abs(6.0 * c - 4.0 * a - 4.0 * e + v[:-8] + v[8:])
    same = v[1:] == v[:-1]                                    # same[i]: pixel i equals i + 1
    if same.any():
        right = same[4:-3] & same[5:-2]
        middle = right & same[3:-4] & same[2:-5]
        flat = middle & (c == v[1:-7]) & (c == v[:-8]) & (c == v[7:-1]) & (c == v[8:])
        d2, d3, d5 = d2[~right], d3[~middle], d5[~flat]
    found = [k * _lower_median(d) for k, d in ((1.0483579, d2), (0.6052697, d3), (0.1772048, d5)) if d.size]
    return min((s for s in found if s > 0), default=0.0)


def _dither_row(start: int, width: int) -> np.ndarray:
    """The random numbers of one row, as ``_unquantise`` takes them."""
    rnd, parts, need = _random(), [], width
    while need > 0:
        parts.append(rnd[int(rnd[start] * np.float32(500)):][:need])
        need -= parts[-1].size
        start = (start + 1) % _N_RANDOM
    return parts[0] if len(parts) == 1 else np.concatenate(parts)


def _quantise(row: np.ndarray, start: int, steps: float, out: np.ndarray):
    """``row`` as whole numbers of 1/``steps`` of its noise in ``out``: (scale, zero), or None when it
    has no noise to go by and must be kept exactly."""
    v = row.astype(np.float64)
    missing, empty = np.isnan(v), v == 0
    good = v[~(missing | empty)]
    scale, zero = 1.0, 0.0
    if good.size:
        low, high = float(good.min()), float(good.max())
        scale = _row_noise(good) / steps if math.isfinite(high - low) else 0.0
        if not scale > 0 or not (high - low) / scale <= _RANGE:
            return None
        zero = low - scale * _LOWEST
    with np.errstate(invalid='ignore'):
        q = np.floor((v - zero) / scale + _dither_row(start, v.size))      # nearest, after "+ random - 0.5"
    q[missing], q[empty] = _NULL, _ZERO
    out[:] = q
    return scale, zero


def _rice_encode(rows: np.ndarray, bits: int) -> List[bytes]:
    """Each row of ``rows`` (R, n; int32, holding numbers of ``bits`` = 16 or 32) Rice coded in blocks of
    ``_BLOCKSIZE``. Every pixel's length is worked out first, then all bits are set at once."""
    R, n = rows.shape
    id_bits, raw_at = (5, 25) if bits == 32 else (4, 14)
    d = np.zeros((R, n), np.int32 if bits == 32 else np.int16)
    np.subtract(rows[:, 1:], rows[:, :-1], out=d[:, 1:], casting='unsafe')        # wraps round, as the decoder does
    f = ((d << 1) ^ (d >> (bits - 1))).view(f'u{bits // 8}').astype(np.uint32)
    starts = np.arange(0, n, _BLOCKSIZE)
    count = np.diff(np.append(starts, n))
    total = np.add.reduceat(f, starts, axis=1, dtype=np.int64)
    p = np.maximum((total - (count >> 1) - 1) // count, 0) >> 1
    fs = np.frexp(p.astype(np.float64))[1].astype(np.int64)                        # its length in bits
    raw, flat = fs >= raw_at, total == 0
    code = np.where(raw, raw_at + 1, np.where(flat, 0, fs + 1))
    of = np.repeat(np.arange(len(starts)), count)
    fs_px, raw_px, flat_px = fs[:, of].astype(np.uint32), raw[:, of], flat[:, of]
    zeros = (f >> np.minimum(fs_px, 31)).astype(np.int64)
    length = np.where(flat_px, 0, np.where(raw_px, bits, zeros + 1 + fs_px))
    before = length.copy()
    before[:, starts] += id_bits
    end = np.cumsum(before, axis=1)
    at = end - length                                                             # a pixel's first bit in its row
    size = (end[:, -1] + 7) // 8                                                   # bytes
    base = np.concatenate([[0], np.cumsum(size)])
    row_bit = base[:-1, None] * 8
    out = np.zeros(int(base[-1]) * 8, np.uint8)
    head = (at[:, starts] - id_bits + row_bit).ravel()
    for b in range(id_bits):
        out[head + b] = (code.ravel() >> (id_bits - 1 - b)) & 1
    at += row_bit
    coded = ~(raw_px | flat_px)
    pos, val, low = (at + zeros)[coded], f[coded], fs_px[coded]
    out[pos] = 1                                                                  # the one that ends the zeros
    for b in range(int(low.max()) if low.size else 0):
        use = low > b
        if not use.all():
            pos, val, low = pos[use], val[use], low[use]
        out[pos + low - b] = (val >> np.uint32(b)) & 1
    if raw_px.any():
        pos, val = at[raw_px], f[raw_px]
        for b in range(bits):
            out[pos + b] = (val >> np.uint32(bits - 1 - b)) & 1
    packed = np.packbits(out)
    first, w = rows[:, 0].astype(f'>i{bits // 8}').tobytes(), bits // 8
    return [first[w * r:w * (r + 1)] + packed[base[r]:base[r + 1]].tobytes() for r in range(R)]


def compress(data: np.ndarray, steps=16.0):
    """``(cards, table, heap)`` of a FITS binary table that holds the image ``data`` compressed, one
    tile per image row: what ``fits_file.CompressedImageHDU`` writes.

    Decimal pixels are rounded to 1/``steps`` of their row's noise with subtractive dithering and
    Rice coded; NaN and exact 0 stay what they are, and a row without noise is kept exactly. 16
    steps add 1.8% of the noise, 8 add 3.6%. The method and constants are cfitsio's
    (``fpack -q 16``), and the same pixels always give the same bytes. ``steps`` None keeps
    decimal pixels exactly (GZIP_2). Whole numbers are always exact."""
    from concurrent.futures import ThreadPoolExecutor

    from src.fits_file import Card
    data = np.asarray(data)
    kind = data.dtype.newbyteorder('=').str[1:]
    if kind not in ('i2', 'i4', 'f4', 'f8') or data.ndim < 1 or data.size == 0:
        raise ValueError(f'cannot compress an image of type {data.dtype} and shape {data.shape}')
    n = data.shape[-1]
    rows = np.ascontiguousarray(data).reshape(-1, n)
    floats, size = kind[0] == 'f', int(kind[1])
    if floats and steps is not None and not 1 <= steps <= 1000:
        raise ValueError(f'noise steps must be from 1 to 1000, not {steps}')
    exact = floats and steps is None
    width = 8 if not floats or exact else 32                   # bytes in a table row
    where = np.zeros((len(rows), 2, 2), np.int64)               # per row: (length, start) of each column
    scales = np.zeros((len(rows), 2), np.float64)
    heap: List[bytes] = []
    used = 0

    def add(r, column, content):
        nonlocal used
        where[r, column] = len(content), used
        heap.append(content)
        used += len(content)
    if exact:
        def shuffled(r):
            b = rows[r].astype(f'>{kind}').view(np.uint8).reshape(n, size).T
            return gzip.compress(b.tobytes(), 1, mtime=0)
        with ThreadPoolExecutor(4) as pool:
            for r, content in enumerate(pool.map(shuffled, range(len(rows)))):
                add(r, 0, content)
    else:
        seed = 0
        if floats:                                             # differs between stacks, so their rounding does not line up
            flat, total, step = rows.reshape(-1), 0, 97 * (1 << 14)
            for a in range(0, data.nbytes, step):              # every 97th byte of the pixels as FITS stores them
                b0 = a // size
                part = flat[b0:(a + step + size - 1) // size + 1].astype(f'>{kind}').view(np.uint8)[a - b0 * size:]
                total += int(part[:min(step, data.nbytes - a)][::97].sum(dtype=np.int64))
            seed = total % _N_RANDOM + 1
        for r0 in range(0, len(rows), _ROWS):
            part = rows[r0:r0 + _ROWS]
            whole = np.zeros(part.shape, np.int32)
            keep = np.ones(len(part), bool)
            if floats:
                for k, row in enumerate(part):
                    got = _quantise(row, (r0 + k + seed - 1) % _N_RANDOM, float(steps), whole[k])
                    keep[k] = got is not None
                    if got:
                        scales[r0 + k] = got
            else:
                whole[:] = part
            coded = iter(_rice_encode(whole[keep], 16 if size == 2 else 32) if keep.any() else [])
            for k in range(len(part)):
                if keep[k]:
                    add(r0 + k, 0, next(coded))
                else:
                    add(r0 + k, 1, gzip.compress(part[k].astype(f'>{kind}').tobytes(), 6, mtime=0))
    if used > 2 ** 31 - 1:
        raise ValueError('the compressed image is over 2 GB')
    table = np.zeros((len(rows), width), np.uint8)
    table[:, :8] = where[:, 0].astype('>i4').view(np.uint8).reshape(-1, 8)
    if width == 32:
        table[:, 8:16] = where[:, 1].astype('>i4').view(np.uint8).reshape(-1, 8)
        table[:, 16:] = scales.astype('>f8').view(np.uint8).reshape(-1, 16)
    axes = data.shape[::-1]
    cards = [Card('XTENSION', 'BINTABLE'), Card('BITPIX', 8), Card('NAXIS', 2), Card('NAXIS1', width),
             Card('NAXIS2', len(rows)), Card('PCOUNT', used), Card('GCOUNT', 1), Card('TFIELDS', 4 if width == 32 else 1),
             Card('TTYPE1', 'COMPRESSED_DATA'), Card('TFORM1', f'1PB({where[:, 0, 0].max()})')]
    if width == 32:
        cards += [Card('TTYPE2', 'GZIP_COMPRESSED_DATA'), Card('TFORM2', f'1PB({where[:, 1, 0].max()})'),
                  Card('TTYPE3', 'ZSCALE'), Card('TFORM3', '1D'), Card('TTYPE4', 'ZZERO'), Card('TFORM4', '1D')]
    cards += [Card('ZIMAGE', True, 'this table holds a compressed image'), Card('ZSIMPLE', True),
              Card('ZBITPIX', {'i2': 16, 'i4': 32, 'f4': -32, 'f8': -64}[kind]), Card('ZNAXIS', len(axes))]
    cards += [Card(f'ZNAXIS{i + 1}', a) for i, a in enumerate(axes)]
    cards += [Card(f'ZTILE{i + 1}', n if i == 0 else 1) for i in range(len(axes))]
    cards.append(Card('ZCMPTYPE', 'GZIP_2' if exact else 'RICE_1'))
    if not exact:
        cards += [Card('ZNAME1', 'BLOCKSIZE'), Card('ZVAL1', _BLOCKSIZE), Card('ZNAME2', 'BYTEPIX'),
                  Card('ZVAL2', 2 if size == 2 else 4)]
    if width == 32:
        cards += [Card('ZQUANTIZ', 'SUBTRACTIVE_DITHER_2', f'steps of noise/{steps:g}'), Card('ZDITHER0', seed),
                  Card('ZBLANK', _NULL)]
    return cards, table, heap
