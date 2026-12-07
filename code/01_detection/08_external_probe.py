"""Probe for the AneuX external check: look before we build.

Prints, in a few minutes and with almost no download:
  1. can this machine reach Zenodo at all?
  2. the real folder/file layout inside the 6.3 GB models zip
  3. the clinical table columns (which aneurysm belongs to which vessel)
  4. one aneurysm + its parent vessel: size, triangle area, same coordinates?
  5. (optional) IntrA mesh size and triangle area, to compare resolution

Usage: python3 external_probe.py [--intra-root /path/to/IntrA]
"""

import argparse
import struct
import collections
import csv
import io
import os
import sys
import traceback

import numpy as np

import rzip

BASE = os.environ.get("ANEUX_BASE", "https://zenodo.org/records/6678442/files/")
MODELS = BASE + os.environ.get("ANEUX_MODELS", "models-v1.0.zip?download=1")
DATA = BASE + os.environ.get("ANEUX_DATA", "data-v1.0.zip?download=1")


def say(*a):
    print(*a, flush=True)


def tri_stats(v, f):
    a = 0.5 * np.linalg.norm(np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]), axis=1)
    ext = v.max(0) - v.min(0)
    return {"points": len(v), "triangles": len(f), "mean_tri_area": float(a.mean()),
            "total_area": float(a.sum()), "bbox_diag": float(np.linalg.norm(ext)),
            "bbox": [round(float(x), 2) for x in ext]}


def read_vtp(path):
    try:
        import pyvista as pv
    except ImportError:
        os.system(f"{sys.executable} -m pip -q install pyvista")
        import pyvista as pv
    m = pv.read(path).triangulate()
    f = m.faces.reshape(-1, 4)[:, 1:] if m.n_cells else np.zeros((0, 3), int)
    return np.asarray(m.points, dtype=np.float64), np.asarray(f, dtype=np.int64)


def step(title, fn):
    say(f"\n--- {title}")
    try:
        return fn()
    except Exception as e:  # noqa: BLE001
        say(f"FAILED: {type(e).__name__}: {e}")
        say(traceback.format_exc()[-700:])
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--intra-root", default=None)
    args = ap.parse_args()
    state = {}

    def s1():
        state["rm"] = rzip.Remote(MODELS)
        state["rd"] = rzip.Remote(DATA)
        for k in ("rm", "rd"):
            r = state[k]
            say(f"  {k}: HTTP {r.status}, size {r.size}, Content-Range '{r.content_range}', Accept-Ranges {r.accept_ranges}, final host {r.final_url.split('/')[2]}")
        say(f"Zenodo reachable. models zip {state['rm'].size/1e9:.2f} GB, data zip {state['rd'].size/1e6:.1f} MB")
    step("1. reach Zenodo", s1)
    if "rm" not in state:
        say("\nBLOCKED: cannot read from Zenodo here. Send this output as is.")
        return

    def s2():
        d = {}
        try:
            es = rzip.list_entries(state["rm"], d)
        except Exception:
            say(f"  zip directory facts: {d}")
            try:
                off = 0
                for _ in range(6):
                    h = state["rm"].read(off, 30)
                    nl, el = struct.unpack("<HH", h[26:30])
                    cs = struct.unpack("<I", h[18:22])[0]
                    fl = struct.unpack("<H", h[6:8])[0]
                    nm = state["rm"].read(off + 30, nl).decode("utf-8", "replace")
                    say(f"  local entry at {off}: {nm} csize {cs} flags {fl} sig {h[:4].hex()}")
                    if cs == 0xFFFFFFFF or (fl & 8):
                        break
                    off += 30 + nl + el + cs
            except Exception as e2:  # noqa: BLE001
                say(f"  local header scan failed: {e2}")
            raise
        say(f"  zip directory facts: {d}")
        state["es"] = es
        say(f"{len(es)} entries in models zip")
        grp = collections.Counter()
        size = collections.Counter()
        for e in es:
            parts = e["name"].split("/")
            ext = os.path.splitext(e["name"])[1]
            key = "/".join(parts[:-1][:4]) + f"  *{ext}"
            grp[key] += 1
            size[key] += e["usize"]
        for k, n in sorted(grp.items()):
            say(f"  {n:5d} files  {size[k]/1e6:9.1f} MB  {k}")
        for k in sorted(grp)[:40]:
            ex = next(e["name"] for e in es if ("/".join(e["name"].split("/")[:-1][:4]) + f"  *{os.path.splitext(e['name'])[1]}") == k)
            say(f"  e.g. {ex}")
    step("2. models zip layout", s2)

    def s3():
        es = rzip.list_entries(state["rd"])
        for e in es:
            if e["name"].endswith("clinical.csv"):
                raw = rzip.read_entry(state["rd"], e).decode("utf-8", "replace")
                rows = list(csv.DictReader(io.StringIO(raw)))
                state["clin"] = rows
                say(f"{e['name']}: {len(rows)} rows, columns: {list(rows[0].keys())}")
                for r in rows[:3]:
                    say("  ", {k: r[k] for k in list(r)[:10]})
                say("  rows per source:", dict(collections.Counter(r.get("source") for r in rows)))
                say("  distinct vesselFileID:", len({r.get("vesselFileID") for r in rows}))
                break
        else:
            say("no clinical.csv found; entries:", [e["name"] for e in es][:10])
    step("3. clinical table", s3)

    def s4():
        es, rows = state["es"], state["clin"]
        by_name = {os.path.basename(e["name"]): e for e in es}
        pick = None
        for r in rows:
            if r.get("source") != "aneurisk":
                continue
            vid, did = r.get("vesselFileID"), r.get("dataset")
            ves = [e for e in es if "vessels" in e["name"] and "area-005" in e["name"] and str(vid) in e["name"]]
            ane = [e for e in es if "aneurysms" in e["name"] and "area-005" in e["name"] and str(did) in e["name"]]
            if ves and ane:
                pick = (r, ves[0], ane[0])
                break
        if not pick:
            say("could not match an aneurysm to a vessel automatically (see layout above)")
            return
        r, ve, ae = pick
        say("matched:", r.get("dataset"), "->", r.get("vesselFileID"))
        say("  vessel  :", ve["name"], f"{ve['usize']/1e6:.1f} MB")
        say("  aneurysm:", ae["name"], f"{ae['usize']/1e6:.1f} MB")
        paths = {}
        for tag, e in (("vessel", ve), ("aneurysm", ae)):
            p = f"/tmp/probe_{tag}.vtp"
            open(p, "wb").write(rzip.read_entry(state["rm"], e))
            paths[tag] = p
        vv, vf = read_vtp(paths["vessel"]); av, af = read_vtp(paths["aneurysm"])
        say("  vessel stats  :", tri_stats(vv, vf))
        say("  aneurysm stats:", tri_stats(av, af))
        sub = av[:: max(1, len(av) // 300)]
        d = np.sqrt(((sub[:, None, :] - vv[None, :: max(1, len(vv) // 6000), :]) ** 2).sum(-1)).min(1)
        say(f"  aneurysm-to-vessel distance: median {np.median(d):.3f}, max {d.max():.3f} "
            f"(small = same coordinate frame, dome sits on the vessel)")
    if "es" in state and "clin" in state:
        step("4. one aneurysm and its vessel", s4)

    def s5():
        import glob
        for rel, lab in (("generated/vessel", "healthy segments"), ("generated/aneurysm", "aneurysm segments"),
                         ("annotated/obj", "annotated aneurysm")):
            files = sorted(glob.glob(os.path.join(args.intra_root, rel, "**", "*.obj"), recursive=True))[::max(1, 1 + 0)][:40]
            ds = []
            for p in files:
                from prepare_intra import read_obj
                v, f = read_obj(p)
                if len(f):
                    ds.append(tri_stats(v, f))
            if ds:
                say(f"  IntrA {lab} ({len(ds)} files): median mean-tri-area {np.median([d['mean_tri_area'] for d in ds]):.4f}, "
                    f"median bbox diag {np.median([d['bbox_diag'] for d in ds]):.2f}, "
                    f"median triangles {np.median([d['triangles'] for d in ds]):.0f}")
    if args.intra_root:
        step("5. IntrA mesh size / resolution", s5)
    say("\nDONE - paste everything above back.")


if __name__ == "__main__":
    main()
