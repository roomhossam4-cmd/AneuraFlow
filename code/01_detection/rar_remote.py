"""Pull only some files out of a HUGE remote .rar (RAR5, not solid) without
downloading the whole thing.

A RAR5 file is a chain of blocks: [header][packed data][header][packed data]...
So we read each small header with an HTTP Range request, skip over the
packed data, and only download the data of the files we want. Then we write
a small valid .rar made of the original blocks (copied byte for byte, so
the checksums still match) and let 7-Zip unpack it.

Used by external_check.py to get the AHMU 3D models (.stl) out of the
10 GB patients.rar and 5 GB controls.rar without the CT images.
"""

import os
import time
import urllib.error
import urllib.request

SIG = b"Rar!\x1a\x07\x01\x00"


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *a, **k):
        return None


def _resolve(url):
    """Follow the redirect once (Figshare -> storage URL)."""
    op = urllib.request.build_opener(_NoRedirect)
    req = urllib.request.Request(url, headers={"Range": "bytes=0-0"})
    try:
        op.open(req, timeout=60)
        return url
    except urllib.error.HTTPError as e:
        if e.code in (301, 302, 303, 307, 308) and e.headers.get("Location"):
            return e.headers["Location"]
        if e.code == 206:
            return url
        raise


class RemoteFile:
    def __init__(self, url):
        self.url = url
        self.real = _resolve(url)
        self.calls = 0

    def read(self, start, length):
        for attempt in range(6):
            try:
                req = urllib.request.Request(
                    self.real,
                    headers={"Range": f"bytes={start}-{start + length - 1}"})
                with urllib.request.urlopen(req, timeout=120) as r:
                    data = r.read()
                self.calls += 1
                return data
            except urllib.error.HTTPError as e:
                if e.code == 416:      # past the end
                    return b""
                if e.code in (401, 403):   # signed link expired
                    self.real = _resolve(self.url)
                elif attempt == 5:
                    raise
            except Exception:
                if attempt == 5:
                    raise
            time.sleep(1 + attempt)
        return b""


def _vint(buf, pos):
    val, shift = 0, 0
    while True:
        b = buf[pos]
        pos += 1
        val |= (b & 0x7F) << shift
        if not b & 0x80:
            return val, pos
        shift += 7


def list_blocks(rf, max_blocks=100000, log=None, state=None, budget_s=None):
    """Walk the archive. Returns (main_block, [entries], end_block).
    entry = dict(name, offset, total, packed, size, is_file)."""
    if rf.read(0, 8) != SIG:
        raise ValueError("not a RAR5 archive")
    off, entries, main, end = 8, [], None, None
    if state:                                  # resume (used for testing)
        off, entries, main = state["off"], state["entries"], state["main"]
    t0 = time.time()
    for n in range(max_blocks):
        if budget_s and time.time() - t0 > budget_s:
            if state is not None:
                state.update(off=off, entries=entries, main=main)
            return main, entries, None
        buf = rf.read(off, 4096)
        if len(buf) < 8:
            break
        hsize, p = _vint(buf, 4)
        need = p + hsize
        if need > len(buf):
            buf = rf.read(off, need)
        htype, q = _vint(buf, p)
        flags, q = _vint(buf, q)
        if flags & 1:
            _, q = _vint(buf, q)
        dsize = 0
        if flags & 2:
            dsize, q = _vint(buf, q)
        total = p + hsize + dsize
        if htype == 1:
            main = (off, p + hsize)
        elif htype == 5:
            end = (off, p + hsize)
            if state is not None:
                state.update(off=off, entries=entries, main=main, end=end)
            break
        elif htype == 2:
            fflags, q = _vint(buf, q)
            usize, q = _vint(buf, q)
            _, q = _vint(buf, q)                 # attributes
            if fflags & 2:
                q += 4
            if fflags & 4:
                q += 4
            _, q = _vint(buf, q)                 # compression info
            _, q = _vint(buf, q)                 # host os
            nlen, q = _vint(buf, q)
            name = buf[q:q + nlen].decode("utf-8", "replace")
            entries.append({"name": name, "offset": off, "hdr": p + hsize,
                            "packed": dsize, "size": usize,
                            "is_dir": bool(fflags & 1)})
        off += total
        if log and n % 100 == 0:
            log(f"  ...read {n} headers")
    return main, entries, end


def extract_selected(url, want, out_dir, work_dir, sevenzip, log=print):
    """want(name)->bool. Downloads only the matching files and unpacks them."""
    import subprocess
    rf = RemoteFile(url)
    main, entries, end = list_blocks(rf, log=log)
    chosen = [e for e in entries if not e["is_dir"] and want(e["name"])]
    mb = sum(e["packed"] for e in chosen) / 1e6
    log(f"archive has {len(entries)} entries; taking {len(chosen)} files "
        f"({mb:.0f} MB to download)")
    os.makedirs(work_dir, exist_ok=True)
    mini = os.path.join(work_dir, "mini_" + str(abs(hash(url))) + ".rar")
    with open(mini, "wb") as f:
        f.write(SIG)
        f.write(rf.read(main[0], main[1]))
        for e in chosen:
            f.write(rf.read(e["offset"], e["hdr"] + e["packed"]))
        if end:
            f.write(rf.read(end[0], end[1]))
    os.makedirs(out_dir, exist_ok=True)
    r = subprocess.run([sevenzip, "x", "-y", f"-o{out_dir}", mini],
                       capture_output=True, text=True)
    os.remove(mini)
    if r.returncode not in (0, 1):
        raise RuntimeError("7-Zip failed:\n" + r.stdout[-800:] + r.stderr[-800:])
    return [e["name"] for e in chosen]
