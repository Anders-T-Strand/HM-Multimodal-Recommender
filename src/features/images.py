"""
Decode every article image once into a 224x224 uint8 memmap indexed by item id.

Missing images stay all-zero and are flagged in `has_image.npy`.
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image
from tqdm import tqdm

SIZE = 224
PAD_VALUE = 255


def load_square(path: Path, size: int = SIZE) -> np.ndarray:
    with Image.open(path) as im:
        im.draft("RGB", (size * 2, size * 2))  # JPEG DCT downscale while decoding: much faster
        im = im.convert("RGB")
        w, h = im.size
        side = max(w, h)
        canvas = Image.new("RGB", (side, side), (PAD_VALUE,) * 3)
        canvas.paste(im, ((side - w) // 2, (side - h) // 2))
        return np.asarray(canvas.resize((size, size), Image.Resampling.BICUBIC), dtype=np.uint8)


def _work(args: tuple[str, int, list[tuple[int, str]]]) -> list[int]:
    cache_path, n_items, jobs = args
    mm = np.lib.format.open_memmap(cache_path, mode="r+")
    done = []
    for item, path in jobs:
        try:
            mm[item] = load_square(Path(path))
            done.append(item)
        except (OSError, ValueError):
            pass  # unreadable file: treated like a missing image
    mm.flush()
    del mm
    return done


def build_image_cache(paths: list[Path | None], cache_path: Path, workers: int = 16, chunk: int = 500) -> np.ndarray:
    """paths[i] is the image for item i, or None. Returns the has_image mask."""
    n = len(paths)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    mm = np.lib.format.open_memmap(cache_path, mode="w+", dtype=np.uint8, shape=(n, SIZE, SIZE, 3))
    del mm
    jobs = [(i, str(p)) for i, p in enumerate(paths) if p is not None]
    chunks = [jobs[i:i + chunk] for i in range(0, len(jobs), chunk)]
    has_image = np.zeros(n, dtype=bool)
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futures = ex.map(_work, [(str(cache_path), n, c) for c in chunks])
        for done in tqdm(futures, total=len(chunks), desc="decode images", unit="chunk"):
            has_image[done] = True
    return has_image


def open_image_cache(cache_path: Path) -> np.ndarray:
    return np.load(cache_path, mmap_mode="r")
