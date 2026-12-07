"""Download CC0 PBR textures from Poly Haven for the dataset generator.

Pulls diffuse, normal and roughness maps at 1k and writes a manifest, so the
Blender generator can pick a random material per object. Everything here is
CC0: no attribution required, but the source is recorded anyway.
"""
import os
import json
import time
import argparse
import urllib.request

API = "https://api.polyhaven.com"
DL = "https://dl.polyhaven.org/file/ph-assets/Textures/jpg/1k"

# categories worth having: the things procedural shaders cannot fake
WANTED = {
    "fabric": 18, "wood": 14, "stone": 12, "metal": 10,
    "concrete": 8, "organic": 12, "ground": 10, "tiles": 8,
    "plaster": 6, "bricks": 6,
}


UA = "one-pass-neural-upscaler/0.2 (dataset fetch)"


def get(url):
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=60) as r:
        return r.read()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.dirname(
        os.path.abspath(__file__))), "data", "pbr"))
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    print("fetching asset list...")
    assets = json.loads(get(f"{API}/assets?t=textures"))
    print(f"{len(assets)} assets total")

    by_cat = {}
    for aid, a in assets.items():
        for c in a.get("categories", []):
            by_cat.setdefault(c, []).append(aid)

    picked = []
    for cat, n in WANTED.items():
        ids = by_cat.get(cat, [])[:n]
        picked += [(cat, i) for i in ids]
        print(f"  {cat}: {len(ids)}")
    if args.limit:
        picked = picked[:args.limit]

    manifest = []
    for idx, (cat, aid) in enumerate(picked):
        dst = os.path.join(args.out, aid)
        if os.path.exists(os.path.join(dst, "done.txt")):
            manifest.append(dict(id=aid, cat=cat, dir=aid))
            continue
        os.makedirs(dst, exist_ok=True)
        try:
            files = json.loads(get(f"{API}/files/{aid}"))
        except Exception as e:
            print(f"  [{idx}] {aid} files FAIL {e}")
            continue
        got = {}
        for mapname, fname in (("Diffuse", "diff"), ("nor_gl", "nor"), ("rough_ao", "rough")):
            node = files.get(mapname)
            info = node.get("1k", {}).get("jpg") if isinstance(node, dict) else None
            if not info:
                continue
            path = os.path.join(dst, f"{aid}_{fname}_1k.jpg")
            if not os.path.exists(path):
                try:
                    data = get(info["url"])
                    open(path, "wb").write(data)
                except Exception as e:
                    print(f"    {fname} FAIL {e}")
                    continue
            got[fname] = os.path.basename(path)
        if "diff" in got:
            open(os.path.join(dst, "done.txt"), "w").write("ok\n")
            manifest.append(dict(id=aid, cat=cat, dir=aid, **got))
            print(f"  [{idx+1}/{len(picked)}] {aid} ({cat}) {len(got)} maps")
        else:
            print(f"  [{idx+1}/{len(picked)}] {aid} skipped (no diffuse)")

    with open(os.path.join(args.out, "manifest.json"), "w") as fh:
        json.dump(dict(source="https://polyhaven.com", license="CC0",
                       count=len(manifest), items=manifest), fh, indent=2)
    print(f"done: {len(manifest)} materials in {args.out}")


if __name__ == "__main__":
    main()
