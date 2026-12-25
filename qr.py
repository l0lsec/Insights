"""A QR code for a web address, drawn as SVG. No dependency, and nothing sent to a service.

It covers what an address needs: text as bytes, medium error correction, up to 213
letters. scripts/check_tiktok.py reads the codes back with a reader written the
other way round, and on macOS with the system's own.
"""

from __future__ import annotations

# For versions 1 to 10 at medium error correction: check bytes in a block, blocks, and all bytes.
_CHECK = (10, 16, 26, 18, 24, 16, 18, 22, 22, 26)
_BLOCKS = (1, 1, 1, 2, 2, 4, 4, 4, 5, 5)
_TOTAL = (26, 44, 70, 100, 134, 172, 196, 242, 292, 346)
_ALIGN = ((), (6, 18), (6, 22), (6, 26), (6, 30), (6, 34), (6, 22, 38), (6, 24, 42), (6, 26, 46), (6, 28, 50))
_MASKS = (
    lambda r, c: (r + c) % 2, lambda r, c: r % 2, lambda r, c: c % 3, lambda r, c: (r + c) % 3,
    lambda r, c: (r // 2 + c // 3) % 2, lambda r, c: r * c % 2 + r * c % 3,
    lambda r, c: (r * c % 2 + r * c % 3) % 2, lambda r, c: ((r + c) % 2 + r * c % 3) % 2,
)


def _times(a: int, b: int) -> int:
    """Multiply in the field QR codes calculate in."""
    result = 0
    while b:
        if b & 1:
            result ^= a
        a, b = (a << 1) ^ (0x11D if a & 0x80 else 0), b >> 1
    return result


def _check_bytes(data: list, count: int) -> list:
    """The bytes that let a reader repair a damaged code."""
    divisor, root = [1], 1              # highest power first
    for _ in range(count):
        divisor = [_times(a, root) ^ b for a, b in zip([0, *divisor], [*divisor, 0])]
        root = _times(root, 2)
    rest = [*data, *([0] * count)]
    for i in range(len(data)):
        factor = rest[i]
        for j, value in enumerate(divisor):
            rest[i + j] ^= _times(value, factor)
    return rest[len(data):]


def _bits(value: int, length: int) -> list:
    return [value >> i & 1 for i in range(length - 1, -1, -1)]


def _coded(value: int, data_bits: int, generator: int) -> int:
    """A number followed by its own check bits, for the format and version areas."""
    extra = generator.bit_length() - 1
    rest = value << extra
    for i in range(data_bits - 1, -1, -1):
        if rest >> (i + extra) & 1:
            rest ^= generator << i
    return value << extra | rest


def _codewords(text: str) -> tuple:
    """``(version, bytes in the order they are drawn)``."""
    raw = text.encode("utf-8")
    for version in range(1, 11):
        room = _TOTAL[version - 1] - _CHECK[version - 1] * _BLOCKS[version - 1]
        counter = 8 if version < 10 else 16
        if 4 + counter + 8 * len(raw) <= 8 * room:
            break
    else:
        raise ValueError("That address is too long for a code.")
    bits = [0, 1, 0, 0, *_bits(len(raw), counter)] + [bit for byte in raw for bit in _bits(byte, 8)]
    bits += [0] * min(4, 8 * room - len(bits))
    bits += [0] * (-len(bits) % 8)
    data = [int("".join(map(str, bits[i:i + 8])), 2) for i in range(0, len(bits), 8)]
    data += [(0xEC, 0x11)[i % 2] for i in range(room - len(data))]
    count, size = _BLOCKS[version - 1], room // _BLOCKS[version - 1]
    longer = room % count                # the last blocks hold one byte more
    blocks, at = [], 0
    for number in range(count):
        length = size + (number >= count - longer)
        blocks.append(data[at:at + length])
        at += length
    checks = [_check_bytes(block, _CHECK[version - 1]) for block in blocks]
    drawn = [block[i] for i in range(size + 1) for block in blocks if i < len(block)]
    return version, drawn + [check[i] for i in range(_CHECK[version - 1]) for check in checks]


def _frame(version: int) -> tuple:
    """The parts every code has: ``(modules, which are fixed)``."""
    size = 17 + 4 * version
    dark, fixed = [[0] * size for _ in range(size)], [[False] * size for _ in range(size)]

    def put(row, column, value):
        if 0 <= row < size and 0 <= column < size:
            dark[row][column], fixed[row][column] = int(value), True
    for i in range(size):
        put(6, i, i % 2 == 0)
        put(i, 6, i % 2 == 0)
    for row, column in ((3, 3), (3, size - 4), (size - 4, 3)):          # the three corners
        for r in range(-4, 5):
            for c in range(-4, 5):
                put(row + r, column + c, max(abs(r), abs(c)) not in (2, 4))
    places = _ALIGN[version - 1]
    for row in places:
        for column in places:
            if (row, column) not in ((6, 6), (6, size - 7), (size - 7, 6)):
                for r in range(-2, 3):
                    for c in range(-2, 3):
                        put(row + r, column + c, max(abs(r), abs(c)) != 1)
    if version >= 7:
        for i, bit in enumerate(_bits(_coded(version, 6, 0x1F25), 18)[::-1]):
            put(i // 3, size - 11 + i % 3, bit)
            put(size - 11 + i % 3, i // 3, bit)
    _put_format(put, size, 0)
    return dark, fixed


def _put_format(put, size: int, mask: int) -> None:
    """Which error correction (medium is 00) and mask a reader has to expect, twice."""
    bits = _bits(_coded(mask, 5, 0x537) ^ 0x5412, 15)[::-1]
    for i in range(6):
        put(i, 8, bits[i])
    put(7, 8, bits[6])
    put(8, 8, bits[7])
    put(8, 7, bits[8])
    for i in range(9, 15):
        put(8, 14 - i, bits[i])
    for i in range(8):
        put(8, size - 1 - i, bits[i])
    for i in range(8, 15):
        put(size - 15 + i, 8, bits[i])
    put(size - 8, 8, 1)


def _penalty(dark: list) -> int:
    """How hard a code is to read: long runs, big blocks, false corners, too much of one color."""
    size, score = len(dark), 0
    for lines in (dark, [list(column) for column in zip(*dark)]):
        for line in lines:
            text = "".join(map(str, line))
            for run in text.replace("01", "0 1").replace("10", "1 0").split():
                score += len(run) - 2 if len(run) >= 5 else 0
            score += 40 * sum(text.startswith(p, i) for p in ("10111010000", "00001011101") for i in range(size - 10))
    score += 3 * sum(dark[r][c] == dark[r][c + 1] == dark[r + 1][c] == dark[r + 1][c + 1] for r in range(size - 1) for c in range(size - 1))
    share = sum(map(sum, dark)) * 100 / size / size
    return score + 10 * int(abs(share - 50) / 5)


def modules(text: str) -> list:
    """The code as rows of 0 and 1, without the white edge."""
    version, words = _codewords(text)
    stream = [bit for word in words for bit in _bits(word, 8)]
    dark, fixed = _frame(version)
    size, at = len(dark), 0
    for right in range(size - 1, 0, -2):
        right -= right <= 6             # the column of the timing pattern is skipped
        upward = (right + 1) & 2 == 0
        for step in range(size):
            row = size - 1 - step if upward else step
            for column in (right, right - 1):
                if not fixed[row][column]:
                    dark[row][column] = stream[at] if at < len(stream) else 0
                    at += 1
    best = None
    for mask, rule in enumerate(_MASKS):
        tried = [[value ^ (not fixed[r][c] and rule(r, c) == 0) for c, value in enumerate(row)] for r, row in enumerate(dark)]
        tried = [[int(value) for value in row] for row in tried]

        def put(row, column, value):
            tried[row][column] = int(value)
        _put_format(put, size, mask)
        score = _penalty(tried)
        if best is None or score < best[0]:
            best = score, tried
    return best[1]


def svg(text: str, label: str = "QR code") -> str:
    """The code as an SVG picture with the white edge readers need. ``label`` must be safe text."""
    rows = modules(text)
    size = len(rows) + 8
    path = "".join(f"M{c + 4} {r + 4}h1v1h-1z" for r, row in enumerate(rows) for c, value in enumerate(row) if value)
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {size} {size}" role="img" aria-label="{label}" shape-rendering="crispEdges">'
            f'<path fill="#ffffff" d="M0 0h{size}v{size}H0z"/><path fill="#000000" d="{path}"/></svg>')
