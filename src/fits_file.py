"""FITS files: headers, images, and the binary tables and compressed images people bring along.

Reads and writes what the app needs, under the names and behaviour of ``astropy.io.fits`` that the
code (``from src import fits_file as fits``) was written against: ``open``, ``getheader``,
``getdata``, ``Header``, ``PrimaryHDU``, ``ImageHDU``, ``HDUList``. ``tests/test_fits_file.py``
checks that files come out byte for byte like astropy's and read back the same.

An opened file keeps no handle: pixels are read when ``hdu.data`` is first used. Unscaled pixels
stay big-endian, as stored. Compressed images are in ``src/fits_tiles.py``.
"""
from __future__ import annotations

import bz2
import gzip
import io
import lzma
import math
import os
import re
import zipfile
from typing import Any, Dict, Iterable, Iterator, List, Optional, Tuple

import numpy as np

BLOCK = 2880
CARD = 80
_COMMENTARY = ('', 'COMMENT', 'HISTORY', 'END')

# --------------------------------------------------------------------- cards

_STANDARD_KEY = re.compile(r'[A-Z0-9_-]{0,8}\Z')
_LONG_KEY = re.compile(r'[ -<>-~]+\Z')
_PRINTABLE = re.compile(r'[ -~]*\Z')
_NUMBER = r'[+-]? *(?:\.\d+|\d+(?:\.\d*)?) *(?:[deDE] *[+-]? *\d+)?'
_VALUE = re.compile(r" *(?:'(?P<text>(?:[ -~]+?|''|) *?)'(?=$|/| )|(?P<bool>[FT])(?=$|/| )|(?P<number>" + _NUMBER
                    + r'))? *(?:/ *(?P<comment>.*))?$', re.S)


def _number(text: str):
    text = text.replace(' ', '').upper().replace('D', 'E')
    try:
        return int(text)
    except ValueError:
        return float(text)


def _float_text(value) -> str:
    text = str(value).replace('e', 'E')
    if len(text) > 20:
        e = text.find('E')
        text = text[:20] if e < 0 else text[:20 - (len(text) - e)] + text[e:]
    return text


def _split_words(s: str, width: int, first_width: Optional[int] = None) -> List[str]:
    """``s`` in parts of at most ``width``, cut after a blank where there is one."""
    parts, start, limit = [], 0, width if first_width is None else first_width
    while True:
        if start + limit > len(s):
            end = len(s)
        else:
            end = s.rfind(' ', start, start + limit) + 1
            if end <= start:
                end = min(start + limit, len(s))
        parts.append(s[start:end])
        if end >= len(s):
            return parts
        start, limit = end, width


class Card:
    """One header entry. A card read from a file keeps its text until it is changed."""

    __slots__ = ('keyword', 'comment', '_value', '_image', '_number_text')

    def __init__(self, keyword: str = '', value: Any = None, comment: Optional[str] = None):
        key = str(keyword).strip()
        if key.upper().startswith('HIERARCH '):
            key = key[9:].strip()
        if _STANDARD_KEY.match(key.upper()):
            key = key.upper()
        elif not _LONG_KEY.match(key):
            raise ValueError(f'Illegal keyword name: {keyword!r}.')
        self.keyword = key
        self._image: Optional[str] = None
        self._number_text: Optional[str] = None
        self._value = _checked_value('' if value is None and key in _COMMENTARY else value)
        self.comment = _checked_comment(comment)

    @classmethod
    def parse(cls, image: str) -> 'Card':
        """A card from its 80 characters (more with ``CONTINUE`` cards)."""
        card = cls.__new__(cls)
        card._image, card._number_text, card.comment = image, None, ''
        first = image[:CARD]
        key = first[:8].strip().upper()
        if key in _COMMENTARY:
            card.keyword, card._value = key, ''.join(
                image[i + 8:i + CARD] for i in range(0, len(image), CARD)).rstrip()
            return card
        if key == 'HIERARCH' and first[8] == ' ' and '=' in first:
            key, rest = first[9:].split('=', 1)
            key = key.strip()
        elif '=' in first[:9]:
            at = first.index('=')
            key, rest = first[:at].strip().upper(), first[at + 1:]
        else:                                   # not a value card: its text is all there is
            card.keyword, card._value = key, first[8:].rstrip()
            return card
        card.keyword = key
        m = _VALUE.match(rest.rstrip())
        if m is None:
            card._value = rest.split('/')[0].strip() or None
            card.comment = rest.split('/', 1)[1].strip() if '/' in rest else ''
            return card
        text, comments = m.group('text'), [m.group('comment') or '']
        for i in range(CARD, len(image), CARD):
            more = _VALUE.match(image[i + 8:i + CARD].strip())
            if text is None or more is None:
                break
            text = (text.rstrip()[:-1] if text.rstrip().endswith('&') else text) + (more.group('text') or '')
            comments.append(more.group('comment') or '')
        if len(image) > CARD and text is not None and text.rstrip().endswith('&'):
            text = text.rstrip()[:-1]
        if text is not None:
            card._value = text.replace("''", "'")
        elif m.group('bool'):
            card._value = m.group('bool') == 'T'
        elif m.group('number'):
            card._value = _number(m.group('number'))
            card._number_text = m.group('number').strip()
        else:
            card._value = None
        card.comment = ' '.join(c.rstrip() for c in comments if c).rstrip()
        return card

    @property
    def value(self):
        v = self._value
        return v.rstrip() if isinstance(v, str) else v

    @property
    def is_blank(self) -> bool:
        return not self.keyword and not self._value and not self.comment

    def set(self, value, comment: Optional[str] = None) -> None:
        value, old = _checked_value(value), self.value
        if isinstance(old, str) and isinstance(value, str):
            changed = old != value.rstrip()
        elif isinstance(old, bool) or isinstance(value, bool):
            changed = old is not value
        else:
            changed = not isinstance(value, type(old)) or old != value
        if changed:
            self._value, self._image, self._number_text = value, None, None
        if comment is not None and _checked_comment(comment) != self.comment:
            self.comment, self._image = _checked_comment(comment), None

    def copy(self) -> 'Card':
        new = Card.__new__(Card)
        for name in Card.__slots__:
            setattr(new, name, getattr(self, name))
        return new

    def __iter__(self):
        return iter((self.keyword, self.value, self.comment))

    def __repr__(self) -> str:
        return f'Card({self.keyword!r}, {self.value!r}, {self.comment!r})'

    @property
    def image(self) -> str:
        """The card as written: 80 characters, or a multiple for a long text."""
        if self._image is None:
            self._image = self._format()
        return self._image

    def _format(self) -> str:
        key, value = self.keyword, self._value
        if key in _COMMENTARY:
            return f'{key:8}{value}'[:CARD].ljust(CARD)
        head = f'{key:8}= ' if _STANDARD_KEY.match(key) else f'HIERARCH {key} = '
        if isinstance(value, str):
            text = "'{:8}'".format(value.replace("'", "''")) if value else "''"
            text = f'{text:20}' if value else text
        elif isinstance(value, (bool, np.bool_)):
            text = f"{'T' if value else 'F':>20}"
        elif isinstance(value, (int, np.integer)):
            text = f'{int(value):>20d}'
        elif value is None:
            text = ''
        else:
            text = f'{self._number_text or _float_text(value):>20}'
        if len(key) > 8:
            text = text.strip()
        if len(head) + len(text) == CARD + 1 and head.startswith('HIERARCH'):
            head = head[:-3] + '= '
        out = head + text + (f' / {self.comment}' if self.comment else '')
        if len(out) <= CARD:
            return out.ljust(CARD)
        if isinstance(value, str) and len(text) > CARD - len(head):
            return self._format_long(head, value.replace("'", "''"))
        return out[:CARD]                       # only the end of the comment is lost

    def _format_long(self, head: str, value: str) -> str:
        words, out = _split_words(value, 67, 77 - len(head)), []
        for i, word in enumerate(words):
            more = '&' if self.comment or i < len(words) - 1 else ''
            out.append(f"{head if i == 0 else 'CONTINUE  '}'{word}{more}'".ljust(CARD))
        words = _split_words(self.comment, 64) if self.comment else []
        for i, word in enumerate(words):
            out.append(f"CONTINUE  '{'&' if i < len(words) - 1 else ''}' / {word}".ljust(CARD))
        return ''.join(out)


def _checked_value(value):
    if isinstance(value, np.bool_):
        return bool(value)
    if value is None or isinstance(value, (bool, int, np.integer)):
        return value
    if isinstance(value, (float, np.floating)):
        if not np.isfinite(value):
            raise ValueError(f'Floating point {value!r} values are not allowed in FITS headers.')
        return value
    if isinstance(value, str):
        if not _PRINTABLE.match(value):
            raise ValueError('FITS header values must contain standard printable ASCII characters; '
                             f'{value!r} contains others.')
        return value
    raise ValueError(f'Illegal value: {value!r}.')


def _checked_comment(comment) -> str:
    comment = '' if comment is None else str(comment)
    if not _PRINTABLE.match(comment):
        raise ValueError('FITS header comments must contain standard printable ASCII characters; '
                         f'{comment!r} contains others.')
    return comment.rstrip()


# --------------------------------------------------------------------- headers

class _Lines(list):
    """The values of all COMMENT (or HISTORY) cards; as text, one per line."""

    def __str__(self) -> str:
        return '\n'.join(self)


class _Comments:
    def __init__(self, header: 'Header'):
        self._header = header

    def __getitem__(self, keyword: str) -> str:
        return self._header._card(keyword).comment

    def __setitem__(self, keyword: str, comment: str) -> None:
        card = self._header._card(keyword)
        card.set(card._value, comment)


def _normal(keyword) -> str:
    key = str(keyword).strip().upper()
    return key[9:].strip() if key.startswith('HIERARCH ') else key


class Header:
    """An ordered set of cards, used like a dict: ``h['EXPTIME'] = (10.0, 'seconds')``."""

    def __init__(self, cards=()):
        self.cards: List[Card] = []
        self._index: Optional[Dict[str, Card]] = None
        source = getattr(cards, 'cards', None)
        if source is None:
            source = cards.items() if hasattr(cards, 'items') else cards
        for card in source:
            if isinstance(card, Card):
                self.cards.append(card.copy())
            else:                               # a tuple, or another library's card
                keyword, value, *comment = card
                if type(value).__name__ == 'Undefined':
                    value = None
                self.cards.append(Card(keyword, value, comment[0] if comment else None))

    # ---- lookup
    def _first(self) -> Dict[str, Card]:
        if self._index is None:
            self._index = {}
            for card in self.cards:
                self._index.setdefault(_normal(card.keyword), card)
        return self._index

    def _card(self, keyword) -> Card:
        if isinstance(keyword, (int, np.integer)):
            return self.cards[keyword]
        try:
            return self._first()[_normal(keyword)]
        except KeyError:
            raise KeyError(f'Keyword {keyword!r} not found.') from None

    def _position(self, keyword) -> int:
        if isinstance(keyword, (int, np.integer)):
            return int(keyword)
        card = self._card(keyword)
        return next(i for i, c in enumerate(self.cards) if c is card)

    def __contains__(self, keyword) -> bool:
        return isinstance(keyword, str) and _normal(keyword) in self._first()

    def __getitem__(self, keyword):
        if isinstance(keyword, str) and _normal(keyword) in _COMMENTARY:
            self._card(keyword)
            return _Lines(c.value for c in self.cards if c.keyword == _normal(keyword))
        return self._card(keyword).value

    def get(self, keyword, default=None):
        return self[keyword] if keyword in self else default

    def __iter__(self) -> Iterator[str]:
        return (c.keyword for c in self.cards)

    def keys(self) -> List[str]:
        return list(self)

    def values(self) -> list:
        return [c.value for c in self.cards]

    def items(self) -> List[Tuple[str, Any]]:
        return [(c.keyword, c.value) for c in self.cards]

    def __len__(self) -> int:
        return len(self.cards)

    @property
    def comments(self) -> _Comments:
        return _Comments(self)

    def copy(self) -> 'Header':
        return Header(self)

    __copy__ = copy

    def __deepcopy__(self, memo) -> 'Header':
        return Header(self)

    def __repr__(self) -> str:
        return '\n'.join(c.image.rstrip() for c in self.cards)

    # ---- change
    def __setitem__(self, keyword, value) -> None:
        comment = None
        if isinstance(value, tuple):
            value, comment = value if len(value) == 2 else (value[0] if value else None, None)
        key = _normal(keyword)
        if key in _COMMENTARY:
            text = '' if value is None else str(value)
            new = [Card(key, text[i:i + 72]) for i in range(0, max(1, len(text)), 72)]
            if key in self:
                at = max(i for i, c in enumerate(self.cards) if c.keyword == key) + 1
            else:
                at = len(self.cards) - self._blanks_at_end()
            for i, card in enumerate(new):
                self._put(at + i, card)
        elif key in self:
            self._card(key).set(value, comment)
        else:
            self.append((keyword, value, comment))

    def append(self, card) -> None:
        """Add a card behind the last one that is not blank, COMMENT or HISTORY."""
        card = card if isinstance(card, Card) else Card(*card)
        at = len(self.cards)
        while at and self.cards[at - 1].keyword in _COMMENTARY:
            at -= 1
        self._put(at, card)

    def set(self, keyword: str, value=None, comment: Optional[str] = None, before=None, after=None) -> None:
        """Set a card (None keeps what it has) and move it before or after another."""
        if keyword in self:
            card = self._card(keyword)
            card.set(card._value if value is None else value, comment)
        else:
            card = Card(keyword, value, comment)
            if before is None and after is None:
                self.append(card)
                return
        if before is None and after is None:
            return
        if any(c is card for c in self.cards):
            old = self._position(keyword)
            at = self._position(before) if before is not None else self._position(after) + 1
            if old == (at - 1 if before is not None else at):
                return
            del self.cards[old]
            self._index = None
        self._put(self._position(before) if before is not None else self._position(after) + 1, card)

    def _blanks_at_end(self) -> int:
        n = 0
        while n < len(self.cards) - 1 and self.cards[-1 - n].is_blank:
            n += 1
        return n

    def _put(self, at: int, card: Card) -> None:
        at_end = at >= len(self.cards)
        self.cards.insert(at, card)
        self._index = None
        if not at_end:                          # it takes the room of a blank card at the end
            for _ in range(min(self._blanks_at_end(), len(card.image) // CARD)):
                self.cards.pop()

    def __delitem__(self, keyword) -> None:
        if isinstance(keyword, str) and keyword not in self:
            raise KeyError(f'Keyword {keyword!r} not found.')
        if isinstance(keyword, str):
            key = _normal(keyword)
            self.cards = [c for c in self.cards if _normal(c.keyword) != key]
        else:
            del self.cards[keyword]
        self._index = None

    def remove(self, keyword: str, ignore_missing: bool = False, remove_all: bool = False) -> None:
        if keyword not in self:
            if ignore_missing:
                return
            raise KeyError(f'Keyword {keyword!r} not found.')
        if remove_all:
            del self[keyword]
        else:
            del self[self._position(keyword)]

    def pop(self, keyword: str, *default):
        if keyword not in self and default:
            return default[0]
        value = self[keyword]
        self.remove(keyword)
        return value

    def update(self, other) -> None:
        for card in getattr(other, 'cards', None) or (other.items() if hasattr(other, 'items') else other):
            keyword, value, *comment = card
            self[keyword] = (value, comment[0] if comment else None) if not isinstance(value, tuple) else value

    def without_structure(self) -> 'Header':
        """A copy without the cards that describe the data block."""
        new = self.copy()
        new.cards = [c for c in new.cards if not _STRUCTURE.match(c.keyword)]
        return new

    # ---- text
    def tostring(self) -> str:
        text = ''.join(c.image for c in self.cards) + 'END'.ljust(CARD)
        return text + ' ' * (-len(text) % BLOCK)

    @classmethod
    def fromstring(cls, text: str) -> 'Header':
        header = cls()
        images = [text[i:i + CARD].ljust(CARD) for i in range(0, len(text), CARD)]
        i = 0
        while i < len(images) and images[i][:8] != 'END     ':
            j = i + 1
            while j < len(images) and images[j].startswith('CONTINUE') and images[j][8:10] != '= ':
                j += 1
            header.cards.append(Card.parse(''.join(images[i:j])))
            i = j
        return header


_STRUCTURE = re.compile(r'(?:SIMPLE|XTENSION|BITPIX|NAXIS\d*|EXTEND|PCOUNT|GCOUNT|GROUPS|BSCALE|BZERO|TFIELDS|THEAP|'
                        r'(?:TFORM|TSCAL|TZERO|TNULL|TTYPE|TUNIT|TDISP|TDIM|TBCOL)\d+)\Z')

# --------------------------------------------------------------------- pixels

_DTYPE = {8: '>u1', 16: '>i2', 32: '>i4', 64: '>i8', -32: '>f4', -64: '>f8'}
_BITPIX = {'uint8': 8, 'int8': 8, 'int16': 16, 'uint16': 16, 'int32': 32, 'uint32': 32, 'int64': 64,
           'uint64': 64, 'float32': -32, 'float64': -64}
_ZERO = {'int8': -128, 'uint16': 1 << 15, 'uint32': 1 << 31, 'uint64': 1 << 63}     # stored offset


def _physical(raw: np.ndarray, bitpix: int, bscale, bzero, blank) -> np.ndarray:
    """Pixel values from stored numbers: float32 (float64 from 32 and 64 bits), or the unsigned
    type when the scaling only shifts it into FITS's signed one."""
    if bitpix < 0:
        blank = None
    if bscale == 1 and bzero == 0 and blank is None:
        return raw
    if bitpix < 0:
        data = raw if raw.flags.writeable else raw.copy()
    else:
        whole = next((k for k, z in _ZERO.items() if bscale == 1 and z == bzero and _BITPIX[k] == bitpix), None)
        if whole is not None:
            data = raw.astype(raw.dtype.newbyteorder('=')).view(f'u{raw.dtype.itemsize}')
            data ^= data.dtype.type(1 << (bitpix - 1))
            data = data.view(whole)
            if blank is None:
                return data
            bscale, bzero = 1, 0
        data = np.array(data if whole else raw, dtype=np.float64 if bitpix > 16 else np.float32)
    if bscale != 1:
        np.multiply(data, bscale, data)
    if bzero != 0:
        data += bzero
    if blank is not None:
        data[raw == blank] = np.nan
    return data


def _chunks(a: np.ndarray, limit: int = 1 << 24) -> Iterator[np.ndarray]:
    """``a`` in storage order, in contiguous pieces of about ``limit`` bytes."""
    if a.ndim > 1 and a[0].nbytes > limit:
        for part in a:
            yield from _chunks(part, limit)
        return
    step = max(1, limit // max(1, a[0].nbytes if a.ndim > 1 else a.itemsize))
    for i in range(0, len(a), step):
        yield np.ascontiguousarray(a[i:i + step])


class _Source:
    """Where an opened file's bytes are: a path, or all of them in memory."""

    def __init__(self, path: Optional[str], content: Optional[bytes]):
        self.path, self.content = path, content
        self.size = os.path.getsize(path) if content is None else len(content)

    def read(self, offset: int, dtype, count: int, memmap: bool = False) -> np.ndarray:
        dtype = np.dtype(dtype)
        if offset + count * dtype.itemsize > self.size:
            raise OSError(f'the file is cut off: {max(0, self.size - offset)} of '
                          f'{count * dtype.itemsize} data bytes are there')
        if self.content is not None:
            return np.frombuffer(self.content, dtype, count, offset).copy()
        if memmap and count:
            try:
                return np.memmap(self.path, dtype, 'c', offset, (count,))
            except OSError:
                # a file system that cannot map files (a browser's folder of the person's
                # files, errno ENODEV; some network shares): read the bytes instead
                pass
        return np.fromfile(self.path, dtype, count, offset=offset)


class HDU:
    """A header and its data block. This class: a kind of extension the app does not read."""

    def __init__(self, header: Optional[Header] = None):
        self.header = header if header is not None else Header()
        self._data: Optional[np.ndarray] = None
        self._source: Optional[_Source] = None
        self._offset = 0
        self._memmap = False

    @property
    def data(self):
        return self._data

    @property
    def data_offset(self) -> Optional[int]:
        """Where the data block starts in the file on disk; None for one read from memory."""
        return self._offset if self._source is not None and self._source.content is None else None

    @property
    def name(self) -> str:
        return str(self.header.get('EXTNAME', 'PRIMARY' if isinstance(self, PrimaryHDU) else ''))


def _size(header: Header) -> int:
    """Bytes in the data block, without its padding."""
    axes = [int(header[f'NAXIS{i + 1}']) for i in range(int(header.get('NAXIS', 0) or 0))]
    if not axes:
        return 0
    n = 1
    for a in axes:
        n *= a
    return abs(int(header['BITPIX'])) // 8 * int(header.get('GCOUNT', 1)) * (int(header.get('PCOUNT', 0)) + n)


class _ImageHDU(HDU):
    _first_card: tuple = ()

    def __init__(self, data=None, header=None):
        super().__init__(Header([self._first_card, ('BITPIX', 8, 'array data type'),
                                 ('NAXIS', 0, 'number of array dimensions')]))
        if isinstance(self, ImageHDU):
            self.header.cards += [Card('PCOUNT', 0, 'number of parameters'), Card('GCOUNT', 1, 'number of groups')]
        if header is not None:
            self.header.cards += (header if isinstance(header, Header) else Header(header)).without_structure().cards
        self.header._index = None

    @classmethod
    def _opened(cls, header: Header, source: _Source, offset: int, memmap: bool) -> '_ImageHDU':
        hdu = cls.__new__(cls)
        HDU.__init__(hdu, header)
        hdu._source, hdu._offset, hdu._memmap = source, offset, memmap
        return hdu

    def _stored(self) -> Optional[np.ndarray]:
        """The numbers as stored, before BSCALE, BZERO and BLANK."""
        h = self.header
        shape = tuple(int(h[f'NAXIS{i}']) for i in range(int(h.get('NAXIS', 0) or 0), 0, -1))
        if not shape or 0 in shape:
            return None
        count = math.prod(shape)
        return self._source.read(self._offset, _DTYPE[int(h['BITPIX'])], count, self._memmap).reshape(shape)

    @property
    def data(self) -> Optional[np.ndarray]:
        if self._data is None and self._source is not None:
            h, raw = self.header, self._stored()
            if raw is None:
                return None
            scale, zero = h.get('BSCALE', 1), h.get('BZERO', 0)
            self._data = _physical(raw, int(h['BITPIX']), scale, zero, h.get('BLANK'))
            if (scale != 1 or zero != 0) and self._data.dtype.kind != 'u':
                self._describe_unscaled(self._data.dtype)
        return self._data

    @data.setter
    def data(self, data) -> None:
        if data is not None:
            data = np.asarray(data)
            if data.shape == ():
                raise TypeError('an image needs at least one dimension')
            if data.dtype.name not in _BITPIX:
                raise TypeError(f'FITS has no {data.dtype.name} pixels')
            if data.dtype.name not in _ZERO:
                for key in ('BSCALE', 'BZERO'):
                    self.header.remove(key, ignore_missing=True)
        self._data, self._source = data, None
        self.update_header()

    def _describe_unscaled(self, dtype) -> None:
        h = self.header
        for key in ('BSCALE', 'BZERO'):
            if key in h:
                h.remove(key)
                h.cards.append(Card())          # the header keeps its length
        h['BITPIX'] = _BITPIX[dtype.name]
        h.pop('BLANK', None)

    def update_header(self) -> None:
        """Make the header describe the pixels."""
        h, a = self.header, self._data
        if a is None and self._source is not None:
            return
        old = int(h.get('NAXIS', 0) or 0)
        axes = [] if a is None else list(a.shape[::-1])
        h.set('BITPIX', _BITPIX[a.dtype.name] if a is not None else h.get('BITPIX', 8), after=0)
        h.set('NAXIS', len(axes), after='BITPIX')
        for i, n in enumerate(axes):
            key = f'NAXIS{i + 1}'
            if key in h:
                h[key] = n
            else:
                h.set(key, n, after=f'NAXIS{i or ""}')
        for i in range(len(axes) + 1, old + 1):
            h.remove(f'NAXIS{i}', ignore_missing=True)
        if a is not None and a.dtype.name in _ZERO:
            h.set('BSCALE', 1, after='GCOUNT' if 'GCOUNT' in h else None)
            h.set('BZERO', _ZERO[a.dtype.name], after='BSCALE')
        if 'EXTEND' in h and isinstance(self, PrimaryHDU):
            h.set('EXTEND', after=f'NAXIS{len(axes) or ""}')

    def _write(self, out) -> None:
        a = self.data
        self.update_header()
        out.write(self.header.tostring().encode('ascii'))
        if a is None:
            return
        for part in _chunks(a):
            if part.dtype.name in _ZERO:
                part = part.view(part.dtype.str.replace('i', 'u'))
                part = part ^ part.dtype.type(1 << (8 * part.itemsize - 1))
            out.write(part.astype(part.dtype.newbyteorder('>'), copy=False).data)
        out.write(b'\0' * (-a.nbytes % BLOCK))

    def writeto(self, path, overwrite: bool = False) -> None:
        HDUList([self]).writeto(path, overwrite=overwrite)


class PrimaryHDU(_ImageHDU):
    _first_card = ('SIMPLE', True, 'conforms to FITS standard')

    def __init__(self, data=None, header=None):
        super().__init__(data, header)
        self.data = data
        if header is None:
            self.header.set('EXTEND', True, after=f"NAXIS{self.header['NAXIS'] or ''}")


class ImageHDU(_ImageHDU):
    _first_card = ('XTENSION', 'IMAGE', 'Image extension')

    def __init__(self, data=None, header=None, name: Optional[str] = None):
        super().__init__(data, header)
        if name:
            self.header['EXTNAME'] = name.upper() if 'EXTNAME' in self.header else (name.upper(), 'extension name')
        self.data = data


class Table:
    """Rows of a binary table: ``field(0)`` or ``field('NAME')`` is a column."""

    _CODES = {'L': 'S1', 'X': 'u1', 'B': 'u1', 'I': '>i2', 'J': '>i4', 'K': '>i8', 'A': 'S', 'E': '>f4', 'D': '>f8',
              'C': '>c8', 'M': '>c16', 'P': '>i4', 'Q': '>i8'}

    def __init__(self, header: Header, source: _Source, offset: int):
        self.header = header
        self.names: List[str] = []
        self.forms: List[str] = []
        kinds, starts, at = [], [], 0
        for i in range(1, int(header['TFIELDS']) + 1):
            repeat, code = re.match(r'\s*(\d*)([A-Z])', str(header[f'TFORM{i}'])).groups()
            n = int(repeat) if repeat else 1
            if code == 'X':
                n = (n + 7) // 8
            elif code in 'PQ':
                n *= 2
            kind = np.dtype(f'S{n}') if code == 'A' else np.dtype((self._CODES[code], (n,) if n != 1 else ()))
            kinds.append(kind)
            starts.append(at)
            at += kind.itemsize
            self.names.append(str(header.get(f'TTYPE{i}', f'col{i}')))
            self.forms.append(str(header[f'TFORM{i}']))
        width, self.n = int(header['NAXIS1']), int(header['NAXIS2'])
        dtype = np.dtype({'names': [f'f{i}' for i in range(len(kinds))], 'formats': kinds, 'offsets': starts,
                          'itemsize': width})
        self._rows = source.read(offset, np.uint8, width * self.n).view(dtype)
        self._heap = (source, offset + int(header.get('THEAP', width * self.n)),
                      int(header.get('PCOUNT', 0)) - (int(header.get('THEAP', width * self.n)) - width * self.n))

    def __len__(self) -> int:
        return self.n

    def heap(self) -> np.ndarray:
        source, offset, count = self._heap
        return source.read(offset, np.uint8, count)

    def field(self, which) -> np.ndarray:
        if isinstance(which, str):
            which = [n.upper() for n in self.names].index(which.upper())
        col = self._rows[f'f{which}']
        scale, zero = (self.header.get(f'{k}{which + 1}', d) for k, d in (('TSCAL', 1), ('TZERO', 0)))
        return col if scale == 1 and zero == 0 else col * float(scale) + float(zero)

    __getitem__ = field


class TableHDU(HDU):
    @property
    def data(self) -> Optional[Table]:
        if self._data is None:
            self._data = Table(self.header, self._source, self._offset)
        return self._data


class CompressedImageHDU(_ImageHDU):
    """An image stored tile by tile in a binary table (``.fits.fz``).

    To write one: ``write_fits(HDUList([PrimaryHDU(), CompressedImageHDU(data, header, steps)]), path)``.
    ``steps`` is how finely decimal pixels are kept, in parts of their noise; None keeps them exactly
    (``fits_tiles.compress``)."""

    _first_card = ('SIMPLE', True, 'conforms to FITS standard')
    _table_header = None

    def __init__(self, data=None, header=None, steps: Optional[float] = 16.0):
        super().__init__(header=header)
        self.data, self.steps = data, steps

    def _write(self, out) -> None:
        from src.fits_tiles import compress, table_keyword
        if self._table_header is not None:                   # read from a file: written as an ordinary image
            return super()._write(out)
        a = self.data
        if a is None:
            raise ValueError('a compressed image needs pixels')
        unsigned = a.dtype.name in _ZERO                     # stored as signed, with a BZERO
        if unsigned:
            kind = a.dtype.newbyteorder('=')
            a = (a.astype(kind).view(f'u{kind.itemsize}') ^ np.array(1 << (8 * kind.itemsize - 1), f'u{kind.itemsize}'))
            a = a.view(f'i{kind.itemsize}')
        cards, table, heap = compress(a, self.steps)
        header = self.header.without_structure()
        kept = [c for c in header.cards if not table_keyword(c.keyword)]
        if unsigned:
            cards += [Card('BSCALE', 1), Card('BZERO', _ZERO[self.data.dtype.name])]
        header.cards = cards + kept
        header._index = None
        out.write(header.tostring().encode('ascii'))
        out.write(table.data)
        for part in heap:
            out.write(part)
        out.write(b'\0' * (-(table.nbytes + sum(map(len, heap))) % BLOCK))

    @classmethod
    def _opened(cls, header, source, offset, memmap):
        from src.fits_tiles import image_header
        hdu = super()._opened(image_header(header), source, offset, memmap)
        hdu._table_header = header
        return hdu

    def _stored(self) -> np.ndarray:
        from src.fits_tiles import decompress
        return decompress(Table(self._table_header, self._source, self._offset), self._table_header)


class HDUList(list):
    """The HDUs of a file."""

    def __init__(self, hdus: Iterable[HDU] = ()):
        super().__init__([hdus] if isinstance(hdus, HDU) else hdus)

    def __getitem__(self, key):
        if isinstance(key, str):
            for hdu in self:
                if hdu.name.upper() == key.upper():
                    return hdu
            raise KeyError(f'Extension {key!r} not found.')
        return super().__getitem__(key)

    def __enter__(self) -> 'HDUList':
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def close(self) -> None:
        """Nothing is held open; here because files are used in ``with`` blocks."""

    def writeto(self, path, overwrite: bool = False) -> None:
        if len(self) > 1 and not self[0].header.get('EXTEND'):
            self[0].header.set('EXTEND', True, after=f"NAXIS{self[0].header['NAXIS'] or ''}")
        if hasattr(path, 'write'):
            for hdu in self:
                hdu._write(path)
            return
        path = os.fspath(path)
        if not overwrite and os.path.exists(path):
            raise OSError(f'File {path!r} already exists.')
        with _create(path) as out:
            for hdu in self:
                hdu._write(out)


def _create(path: str):
    """``path`` open for writing, compressed when its name says so."""
    ext = os.path.splitext(path)[1].lower()
    if ext == '.gz':
        return gzip.open(path, 'wb', compresslevel=6)
    if ext == '.bz2':
        return bz2.open(path, 'wb')
    if ext == '.xz':
        return lzma.open(path, 'wb')
    if ext == '.zip':
        return _ZipMember(path)
    return io.open(path, 'wb')


class _ZipMember:
    def __init__(self, path: str):
        self._zip = zipfile.ZipFile(path, 'w', zipfile.ZIP_DEFLATED)
        self._file = self._zip.open(os.path.basename(path)[:-4] or 'image.fits', 'w', force_zip64=True)

    def __enter__(self):
        return self._file

    def __exit__(self, *exc) -> None:
        self._file.close()
        self._zip.close()


# --------------------------------------------------------------------- reading

def _uncompressed(f, magic: bytes) -> Optional[bytes]:
    """The content of a compressed file, None for a plain one."""
    if magic.startswith(b'\x1f\x8b\x08'):
        return gzip.GzipFile(fileobj=f).read()
    if magic.startswith(b'BZh'):
        return bz2.BZ2File(f).read()
    if magic.startswith(b'\xfd7zXZ'):
        return lzma.LZMAFile(f).read()
    if magic.startswith(b'PK\x03\x04'):
        with zipfile.ZipFile(f) as z:
            names = z.namelist()
            if len(names) != 1:
                raise OSError('a zip file must hold a single FITS file')
            return z.read(names[0])
    if magic.startswith(b'\x1f\x9d'):
        raise OSError('.Z (LZW) compressed files are not supported')
    return None


def _read_header(f) -> Optional[Header]:
    """The header at the file's position, which moves to its data; None at the end of the file."""
    blocks = []
    while True:
        block = f.read(BLOCK)
        if not blocks and not block.strip(b'\0 '):
            return None
        if len(block) < BLOCK and b'END' not in block:
            raise OSError('Header missing END card.')
        if not blocks and not re.match(rb'SIMPLE  =|XTENSION=', block):
            raise OSError('No SIMPLE card found, this file does not appear to be a valid FITS file.')
        blocks.append(block)
        if any(block[i:i + 8] in (b'END     ', b'END') for i in range(0, len(block), CARD)):
            text = b''.join(blocks).replace(b'\0', b' ').decode('ascii', 'replace').replace('\ufffd', '?')
            return Header.fromstring(text)


def open(name, mode: str = 'readonly', memmap: bool = False, lazy_load_hdus=None) -> HDUList:  # noqa: A001
    """The HDUs of a file (a path or an open binary file). ``memmap`` maps unscaled pixels from
    disk instead of reading them."""
    if mode != 'readonly':
        raise ValueError('files are opened for reading only; see rewrite_header')
    if hasattr(name, 'read'):
        return _open_stream(name, None, False)
    path = os.fspath(name)
    with io.open(path, 'rb') as f:
        return _open_stream(f, path, bool(memmap))


def _open_stream(f, path: Optional[str], memmap: bool) -> HDUList:
    start = f.tell() if path is None else 0
    magic = f.read(6)
    if not magic:
        raise OSError('Empty or corrupt FITS file')
    f.seek(start)
    content = _uncompressed(f, magic)
    if content is None and path is None:
        content = f.read()
    if content is not None:
        f = io.BytesIO(content)
    source = _Source(path, content)
    hdus = HDUList()
    while True:
        try:
            header = _read_header(f)
            if header is None:
                break
            offset, size = f.tell(), _size(header)
        except (OSError, KeyError, TypeError, ValueError):
            if not hdus:
                raise
            break                               # what follows the last good HDU is not FITS
        kind = str(header.get('XTENSION', '')).strip()
        if not hdus:
            cls = PrimaryHDU
        elif kind == 'IMAGE':
            cls = ImageHDU
        elif kind == 'BINTABLE':
            cls = CompressedImageHDU if header.get('ZIMAGE') is True else TableHDU
        else:
            cls = HDU
        if issubclass(cls, _ImageHDU):
            hdu = cls._opened(header, source, offset, memmap)
        else:
            hdu = cls(header)
            hdu._source, hdu._offset = source, offset
        hdus.append(hdu)
        f.seek(offset + size + -size % BLOCK)
    if not hdus:
        raise OSError('Empty or corrupt FITS file')
    return hdus


def getheader(path, ext: int = 0) -> Header:
    return open(path)[ext].header


def getdata(path, ext: Optional[int] = None) -> np.ndarray:
    """The pixels of HDU ``ext``; by default the primary's, or the first extension's when the
    primary has none."""
    hdus = open(path)
    data = hdus[ext or 0].data
    if data is None and ext is None and len(hdus) > 1:
        data = hdus[1].data
    if data is None:
        raise IndexError(f'No data in HDU #{ext or 0}.')
    return data


def rewrite_header(path: str, header: Header) -> None:
    """Replace the primary header of an uncompressed file; the data stay as they are."""
    import shutil

    from src.utils import atomic_path
    with atomic_path(path) as tmp:
        with io.open(path, 'rb') as old, io.open(tmp, 'wb') as new:
            _read_header(old)
            new.write(header.tostring().encode('ascii'))
            shutil.copyfileobj(old, new, 1 << 22)
