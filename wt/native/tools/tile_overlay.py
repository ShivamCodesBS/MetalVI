#!/usr/bin/env python3
"""The shadow tiles' lists over a dumped frame's picture.

Usage: python3 -I tile_overlay.py <dir> <class frame> <picture.bmp> [<shadow.bmp> ...]

<dir> holds classes-<frame>.bin / .flags (a dumped frame with XH_GPU_SCREENSHOT set). Writes
<dir>/overlay-<frame>.bmp: the picture with each 16-pixel tile tinted by its list (none: dark
blue, raster 2: green, raster 3: yellow, other raster: grey, ray 18: red, ray 19: magenta, ray
20/21: cyan). For every further BMP (a shadow image of the same frame, any size), prints the
mean / min / max of its first channel over the tiles of each list.
"""
import struct, sys
from pathlib import Path

def lists_of(word, flags):
    # As hairshadow::lists_of (eae3498e).
    if word & 1 == 0:
        return None, None
    bit = lambda b: (word >> b) & 1 != 0
    s4 = not bit(9) and (word & 16 != 0 or (flags >> 8) & 1 != 0)
    b10, b11 = bit(10), bit(11)
    if not bit(1):
        raster = {(False, True): 6, (True, True): 15}.get((b11, b10)) or (
            (3 if s4 else 1) if not b11 else (12 if s4 else 10))
    elif s4:
        raster = {(False, False): 2, (False, True): 5, (True, False): 11, (True, True): 14}[(b11, b10)]
    else:
        raster = 13 if b10 else 9
    ray = 18 + int(bit(6)) + (2 if bit(13) else 0) if word & 0x2004 else None
    return raster, ray

def read_bmp(path):
    b = Path(path).read_bytes()
    off, w, h, bpp = struct.unpack_from("<I", b, 10)[0], *struct.unpack_from("<iiHH", b, 18)[:2], struct.unpack_from("<H", b, 28)[0]
    top_down = h < 0
    h = abs(h)
    step = bpp // 8
    row = (w * step + 3) & ~3
    px = []
    for y in range(h):
        r = y if top_down else h - 1 - y
        base = off + r * row
        px.append([tuple(b[base + x * step: base + x * step + 3]) for x in range(w)])  # B, G, R
    return w, h, px

def write_bmp(path, w, h, px):
    row = (w * 3 + 3) & ~3
    out = bytearray(b"BM" + struct.pack("<IHHI", 54 + row * h, 0, 0, 54) + struct.pack("<IiiHHIIiiII", 40, w, -h, 1, 24, 0, row * h, 0, 0, 0, 0))
    for y in range(h):
        line = bytearray()
        for p in px[y]:
            line += bytes(p)
        out += line + b"\0" * (row - len(line))
    Path(path).write_bytes(out)

TINT = {None: (120, 30, 0), 2: (0, 200, 0), 3: (0, 220, 220), "raster": (150, 150, 150), 18: (0, 0, 230), 19: (220, 0, 220), 20: (220, 220, 0), 21: (220, 220, 0)}

def main():
    d, frame, picture, shadows = Path(sys.argv[1]), int(sys.argv[2]), sys.argv[3], sys.argv[4:]
    words = list(struct.unpack(f"<{len((d / f'classes-{frame:06}.bin').read_bytes()) // 4}I", (d / f"classes-{frame:06}.bin").read_bytes()))
    flags = struct.unpack("<I", (d / f"classes-{frame:06}.flags").read_bytes())[0]
    across = 80 if len(words) == 3600 else round((len(words) * 16 / 9) ** 0.5)
    down = len(words) // across
    def key(i):
        raster, ray = lists_of(words[i], flags)
        if ray is not None:
            return ray
        if raster is None:
            return None
        return raster if raster in (2, 3) else "raster"
    w, h, px = read_bmp(picture)
    for y in range(h):
        for x in range(w):
            t = (y * down // h) * across + x * across // w
            tint = TINT[key(t)]
            px[y][x] = tuple((3 * c + t2) // 4 for c, t2 in zip(px[y][x], tint))
    write_bmp(d / f"overlay-{frame:06}.bmp", w, h, px)
    print(f"wrote {d / f'overlay-{frame:06}.bmp'}")
    for s in shadows:
        sw, sh, spx = read_bmp(s)
        acc = {}
        for y in range(sh):
            for x in range(sw):
                k = key((y * down // sh) * across + x * across // sw)
                v = spx[y][x][2]
                a = acc.setdefault(str(k), [0, 0, 255, 0])
                a[0] += v; a[1] += 1; a[2] = min(a[2], v); a[3] = max(a[3], v)
        print(s)
        for k, (total, n, lo, hi) in sorted(acc.items()):
            print(f"  list {k:>6}: texels {n:7} mean {total / n / 255:.3f} min {lo / 255:.3f} max {hi / 255:.3f}")

if __name__ == "__main__":
    main()
