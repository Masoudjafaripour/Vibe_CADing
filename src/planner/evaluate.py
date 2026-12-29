"""Runs the planner on a set of objects in parallel, prints what was measured and renders a contact sheet.

    python src/planner/evaluate.py --out results/planner [--server URL] ["A road bike" ...]
"""
import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).parent))
import planner  # noqa: E402

OBJECTS = ["A road bike", "A desk lamp with a jointed arm", "A dining chair", "A wheelbarrow", "A kick scooter", "A shopping cart",
           "A coffee table with four legs", "A baby stroller", "A floor fan on a stand", "A telescope on a tripod"]


def render(parts, yaw, pitch, size=420):
    """Point-splat renderer: enough to see the shape, no graphics libraries needed."""
    img = np.full((size, size, 3), 250.0)
    if not parts:
        return Image.fromarray(img.astype(np.uint8))
    tri = [(p["vertices"][p["triangles"]], p["colors"][p["triangles"][:, 0]]) for p in parts]
    T, C = np.concatenate([t for t, _ in tri]), np.concatenate([c for _, c in tri])
    n = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-9
    w = np.random.default_rng(0).dirichlet((1, 1, 1), 6)  # six points per triangle
    P = np.einsum("sk,tkd->tsd", w, T).reshape(-1, 3)
    N, C = np.repeat(n, 6, 0), np.repeat(C, 6, 0)
    a, b = np.radians(yaw), np.radians(pitch)
    R = np.array([[1, 0, 0], [0, np.cos(b), -np.sin(b)], [0, np.sin(b), np.cos(b)]]) @ \
        np.array([[np.cos(a), 0, -np.sin(a)], [0, 1, 0], [np.sin(a), 0, np.cos(a)]])
    lo, hi = P.min(0), P.max(0)
    Q, N = (P - (lo + hi) / 2) @ R.T, N @ R.T
    s = 0.92 * size / max(np.ptp(Q[:, 0]), np.ptp(Q[:, 1]))
    x, y = (size / 2 + Q[:, 0] * s).astype(int).clip(0, size - 1), (size / 2 - Q[:, 1] * s).astype(int).clip(0, size - 1)
    shade = 0.35 + 0.65 * np.clip(N @ np.array([0.35, 0.6, 0.72]), 0, 1)
    order = np.argsort(Q[:, 2])
    img[y[order], x[order]] = (C * shade[:, None] * 255)[order]
    return Image.fromarray(img.astype(np.uint8))


def one(job):
    request, url = job
    t = time.time()
    lines = []
    try:
        r = planner.Planner(planner.server(url), log=lambda *a, **k: lines.append(" ".join(map(str, a)))).run(request)
        mesh = planner.Planner.build(r["plan"], r["specs"], 160)
        views = [render(mesh["parts"], 0, 0), render(mesh["parts"], 35, 22)]
    except Exception as e:  # one failure must not hide the other objects
        return request, None, lines + [repr(e)], None, time.time() - t
    return request, r, lines, views, time.time() - t


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("objects", nargs="*", default=OBJECTS)
    ap.add_argument("--server", default="http://127.0.0.1:8123", help="comma-separated: the objects are spread over them")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cells, servers = [], a.server.split(",")
    print(f'{"object":34}{"parts":>6}{"joints":>8}{"open":>6}{"hits":>6}{"calls":>7}{"tokens":>8}{"context":>9}{"time":>7}')
    with ProcessPoolExecutor(len(a.objects)) as pool:
        for request, r, lines, views, dt in pool.map(one, [(o, servers[i % len(servers)]) for i, o in enumerate(a.objects)]):
            slug = "_".join(request.lower().split())
            (out / f"{slug}.log").write_text("\n".join(lines))
            if not r:
                print(f"{request:34} FAILED {lines[-1][:120]}")
                continue
            (out / f"{slug}.json").write_text(json.dumps(r, indent=1))
            tokens = sum(t["tokens"] for t in r["trace"])
            print(f'{request:34}{len(r["specs"]):6}{r["joints"]:8}{r["open_joints"]:6}{r["collisions"]:6}{len(r["trace"]):7}{tokens:8}{r["max_context"]:9}{dt:6.0f}s', flush=True)
            cell = Image.new("RGB", (840, 440), "white")
            cell.paste(views[0], (0, 20)), cell.paste(views[1], (420, 20))
            ImageDraw.Draw(cell).text((8, 4), request, fill="black")
            cells.append(cell)
    if cells:
        cols = 2
        sheet = Image.new("RGB", (840 * cols, 440 * -(-len(cells) // cols)), "white")
        for i, c in enumerate(cells):
            sheet.paste(c, (840 * (i % cols), 440 * (i // cols)))
        sheet.save(out / "sheet.png")
