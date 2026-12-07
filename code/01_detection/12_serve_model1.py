"""Flask page for Model 1: upload one vessel patch (.obj) and get a score.

Two ways to use this file:

  A) Stand alone (easiest, good for a first test):
        pip install flask            # once
        MODEL1_CKPT_DIR=weights python3 flask_model1.py
     then open the forwarded port 5001, page at /model1/.

  B) Inside the AneuraFlow app: two lines in app.py
        from flask_model1 import model1_bp
        app.register_blueprint(model1_bp)      # page at /model1/

The score is an UNCALIBRATED PATCH SCORE, not a probability for a person
and not a diagnosis. The page keeps one short line saying so under the
score, on purpose.

Checkpoints are looked up in this order:
  1. $MODEL1_CKPT_DIR (a folder)
  2. any ./model1-results-*/ or ../model1-results-*/ or ./weights folder
  3. model1*.pt in the current folder
"""

import glob
import json
import os
import tempfile

from flask import Blueprint, Flask, current_app, request

import numpy as np

from predict import find_checkpoints, score_obj
from prepare_intra import read_obj

MAX_MB = 32
TTA = 8
MAX_TRIANGLES = 40000      # what the browser is asked to draw
MAX_OBJ_FACES = 3000000    # refuse absurd files before parsing them  # same rotation averaging as the reported run

model1_bp = Blueprint("model1", __name__, url_prefix="/model1")


NAV_PILL = (
    "<a id='model1-nav-pill' href='{url}' style=\"position:fixed;right:18px;"
    "bottom:18px;z-index:9999;background:#3f8cff;color:#fff;text-decoration:none;"
    "padding:12px 16px;border-radius:999px;font:600 14px -apple-system,"
    "BlinkMacSystemFont,'Segoe UI',sans-serif;box-shadow:0 6px 18px "
    "rgba(0,0,0,.35)\">Model 1 &rarr;</a>"
)


@model1_bp.record_once
def _install_nav_pill(state):
    """Put a small 'Model 1' button on every other page of the host app.

    This is how the link appears in the AneuraFlow site without editing any
    template. Turn it off with app.config["MODEL1_NAV_PILL"] = False.
    """
    app = state.app
    if not app.config.get("MODEL1_NAV_PILL", True):
        return
    prefix = (state.blueprint.url_prefix or "/model1").rstrip("/")

    @app.after_request
    def _add_pill(resp):
        try:
            if resp.direct_passthrough or resp.mimetype != "text/html":
                return resp
            if request.path.startswith(prefix):
                return resp
            html = resp.get_data(as_text=True)
            if "model1-nav-pill" in html or "</body>" not in html:
                return resp
            resp.set_data(html.replace(
                "</body>", NAV_PILL.format(url=prefix + "/") + "</body>", 1))
        except Exception:  # never break the host app's page
            pass
        return resp


def home_link():
    """'back to the site' link, only when the host app has a home page."""
    try:
        if any(r.rule == "/" for r in current_app.url_map.iter_rules()):
            return "<div class='sub'><a href='/'>&larr; AneuraFlow</a></div>"
    except Exception:  # noqa: BLE001
        pass
    return ""


def _ckpt_paths():
    env = os.environ.get("MODEL1_CKPT_DIR")
    if env and os.path.isdir(env):
        return find_checkpoints(ckpt_dir=env)
    for pat in ("model1-results-*", "../model1-results-*", "weights", "models"):
        for d in sorted(glob.glob(pat)):
            if os.path.isdir(d):
                hits = sorted(glob.glob(os.path.join(d, "*.pt")))
                if hits:
                    return hits
    return find_checkpoints(ckpt_dir=".")


CSS = """
body{font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',sans-serif;
margin:0;padding:18px;background:#0f1116;color:#e9ecf1;line-height:1.55}
.wrap{max-width:640px;margin:0 auto}
h1{font-size:22px;margin:0 0 4px}
.sub{color:#98a2b3;font-size:14px;margin-bottom:18px}
.card{background:#171a21;border:1px solid #262b36;border-radius:14px;
padding:16px;margin-bottom:14px}
.big{direction:ltr;display:inline-block;font-size:42px;font-weight:700;
letter-spacing:-1px;margin:6px 0}
.bar{direction:ltr;height:10px;background:#262b36;border-radius:6px;
overflow:hidden;margin:10px 0}
.bar>i{display:block;height:100%;background:#3f8cff}
.mono{font-family:ui-monospace,Menlo,monospace;font-size:12px;color:#98a2b3;
white-space:pre-wrap;word-break:break-word;direction:ltr;text-align:left}
button{background:#3f8cff;color:#fff;border:0;border-radius:10px;
padding:13px 18px;font-size:16px;font-weight:600;width:100%}
input[type=file]{width:100%;padding:12px;background:#0f1116;
border:1px dashed #39404e;border-radius:10px;color:#e9ecf1;margin-bottom:12px}
a{color:#8ab4ff}
ul{padding-left:20px;margin:6px 0}
"""


# ---------------------------------------------------------------- 3D view
# ------------------------------------------------- relative WSS estimate
def _centerline(v, k=40):
    """A polyline through the patch: bin the vertices along the dominant
    direction and take each bin's centroid. For a vessel segment the
    centroid of a cross-section sits on the lumen axis."""
    c = v.mean(0)
    d = np.linalg.svd(v - c, full_matrices=False)[2][0]
    t = (v - c) @ d
    edges = np.linspace(t.min(), t.max(), k + 1)
    pts = []
    for i in range(k):
        m = (t >= edges[i]) & (t <= edges[i + 1])
        if m.sum() >= 10:
            pts.append(v[m].mean(0))
    P = np.array(pts)
    for _ in range(2):                       # light smoothing
        if len(P) > 3:
            P[1:-1] = 0.25 * P[:-2] + 0.5 * P[1:-1] + 0.25 * P[2:]
    return P


def _local_radius(v, f=None):
    """Distance from each surface point to the patch centerline - the local
    lumen radius. No flow, no solver, just geometry."""
    P = _centerline(v)
    best = np.full(len(v), np.inf)
    for i in range(len(P) - 1):
        a, ab = P[i], P[i + 1] - P[i]
        L2 = float(ab @ ab)
        if L2 < 1e-12:
            continue
        t = np.clip(((v - a) @ ab) / L2, 0.0, 1.0)
        d = np.linalg.norm(v - (a + t[:, None] * ab), axis=1)
        best = np.minimum(best, d)
    return np.maximum(best, 1e-6)


def _wss_map(v, f):
    """Relative wall shear stress, WSS ~ 1/r^3 (Poiseuille), normalised so
    the patch median radius has WSS = 1."""
    r = _local_radius(v, f)
    r_med = float(np.median(r))
    wss = np.clip((r_med / r) ** 3, 0.02, 50.0)
    a = np.linalg.norm(np.cross(v[f[:, 1]] - v[f[:, 0]],
                                v[f[:, 2]] - v[f[:, 0]]), axis=1)
    w = wss[f].mean(1)
    low = float(a[w < 0.5].sum() / max(a.sum(), 1e-12))
    return wss, {"min": float(wss.min()), "mean": float(wss.mean()),
                 "max": float(wss.max()), "low": low}


def _decimate(verts, faces, max_faces):
    """Vertex-clustering decimation: cheap, no extra dependency."""
    if len(faces) <= max_faces:
        return verts, faces, len(faces)
    lo = verts.min(0)
    diag = float(np.linalg.norm(verts.max(0) - lo)) or 1.0
    for g in (72, 56, 44, 34, 26, 20, 15, 11, 8, 6, 4):
        cell = diag / g
        keys = np.floor((verts - lo) / max(cell, 1e-9)).astype(np.int64)
        _, inv = np.unique(keys, axis=0, return_inverse=True)
        n = int(inv.max()) + 1
        newv = np.zeros((n, 3))
        cnt = np.zeros(n)
        np.add.at(newv, inv, verts)
        np.add.at(cnt, inv, 1)
        newv /= cnt[:, None]
        nf = inv[faces]
        keep = ((nf[:, 0] != nf[:, 1]) & (nf[:, 1] != nf[:, 2]) &
                (nf[:, 0] != nf[:, 2]))
        nf = nf[keep]
        _, uniq = np.unique(np.sort(nf, axis=1), axis=0, return_index=True)
        nf = nf[np.sort(uniq)]
        if len(nf) <= max_faces or g == 4:
            return newv, nf, len(faces)
    return verts, faces, len(faces)


def _viewer_html(verts, faces):
    """Plotly mesh3d, same library the WSS viewer uses."""
    v, f, n_original = _decimate(verts, faces, MAX_TRIANGLES)
    c = v.mean(0)
    r = float(np.abs(v - c).max()) or 1.0
    v = (v - c) / r
    data = {
        "x": [round(float(t), 4) for t in v[:, 0]],
        "y": [round(float(t), 4) for t in v[:, 1]],
        "z": [round(float(t), 4) for t in v[:, 2]],
        "i": f[:, 0].astype(int).tolist(),
        "j": f[:, 1].astype(int).tolist(),
        "k": f[:, 2].astype(int).tolist(),
    }
    wss, st = _wss_map(v, f)
    data["wss"] = [round(float(t), 3) for t in wss]
    data["cmax"] = round(float(np.percentile(wss, 95)), 3)
    note = (f"showing {len(f):,} of {n_original:,} triangles"
            + (" (decimated for the browser)" if len(f) < n_original else ""))
    stats = (f"min {st['min']:.2f} &middot; mean {st['mean']:.2f} &middot; "
             f"max {st['max']:.2f} (x median) &middot; "
             f"{100 * st['low']:.0f}% below half the median")
    return (
        "<div class='card'><b>Uploaded patch</b>"
        "<div id='viewer' style='width:100%;height:450px'></div>"
        "<div class='mono' style='margin-top:8px'>"
        "<b style='color:#e9ecf1'>Relative WSS estimate "
        "(geometric, not CFD)</b></div>"
        f"<div class='mono'>{stats}</div>"
        f"<div class='mono'>{note} &middot; drag to rotate, scroll to zoom</div>"
        "</div>"
        "<script src='https://cdn.plot.ly/plotly-2.35.2.min.js'></script>"
        "<script>var M=" + json.dumps(data) + ";"
        "Plotly.newPlot('viewer',[{type:'mesh3d',x:M.x,y:M.y,z:M.z,i:M.i,j:M.j,"
        "k:M.k,intensity:M.wss,cmin:0,cmax:M.cmax,colorscale:'Viridis',"
        "showscale:true,opacity:1,flatshading:false,"
        "lighting:{ambient:0.55,diffuse:0.95,specular:0.12,roughness:0.85},"
        "colorbar:{tickfont:{color:'#98a2b3'},thickness:10,len:0.7,"
        "outlinewidth:0},"
        "hoverinfo:'skip'}],{margin:{l:0,r:0,t:0,b:0},"
        "paper_bgcolor:'#171a21',plot_bgcolor:'#171a21',"
        "scene:{bgcolor:'#171a21',aspectmode:'data',dragmode:'orbit',"
        "xaxis:{visible:false},yaxis:{visible:false},zaxis:{visible:false},"
        "camera:{eye:{x:2.0,y:1.6,z:1.4},up:{x:0,y:0,z:1}}}},"
        "{displayModeBar:false,responsive:true});</script>"
    )


def page(body):
    return (
        "<!doctype html><html lang='en'><head><meta charset='utf-8'>"
        "<meta name='viewport' content='width=device-width,initial-scale=1'>"
        "<title>AneuraFlow — Model 1</title><style>" + CSS + "</style></head>"
        "<body><div class='wrap'>" + body + "</div></body></html>"
    )


@model1_bp.route("/", methods=["GET"])
def form():
    body = (
        home_link() +
        "<h1>Model 1 — Aneurysm patch score</h1>"
        "<div class='sub'>Upload one vessel patch (.obj), the same kind of "
        "file IntrA ships.</div>"
        "<div class='card'><form method='post' action='score' "
        "enctype='multipart/form-data'>"
        "<input type='file' name='patch' accept='.obj' required>"
        "<button type='submit'>Score patch</button></form></div>"
        "<div class='card'><b>What works here</b><ul>"
        "<li>A .obj mesh of one vessel segment, cropped around a suspect "
        "region</li>"
        "<li>Same preprocessing as training: 1024 surface points + "
        "normals</li>"
        "<li>The score is averaged over the five cross-validation "
        "models</li></ul></div>"
    )
    return page(body)


@model1_bp.route("/score", methods=["POST"])
def score():
    up = request.files.get("patch")
    if up is None or not up.filename:
        return page("<div class='card'>No file received. "
                    "<a href='.'>Back</a></div>")
    if not up.filename.lower().endswith(".obj"):
        return page("<div class='card'>The file has to be a .obj mesh. "
                    "<a href='.'>Back</a></div>")
    tmp = tempfile.NamedTemporaryFile(suffix=".obj", delete=False)
    up.save(tmp.name)
    mesh = ""
    try:
        verts, faces = read_obj(tmp.name)
        if len(faces) > MAX_OBJ_FACES:
            raise ValueError(f"this mesh has {len(faces):,} triangles, which is "
                             f"more than this page draws")
        if len(faces) > 0:
            mesh = _viewer_html(verts, faces)
        out = score_obj(_ckpt_paths(), tmp.name, tta=TTA,
                        display_name=up.filename)
    except Exception as exc:  # noqa: BLE001 - show the reason to the user
        return page("<div class='card'>Could not read this file: "
                    "<div class='mono'>" + str(exc) +
                    "</div><a href='.'>Back</a></div>")
    finally:
        os.unlink(tmp.name)

    pct = 100 * out["score"]
    rows = "".join(
        f"<div class='mono'>{m['checkpoint']}  {m['model']}  "
        f"{m['channels']}ch  score {m['score']:.3f}</div>"
        for m in out["per_model"])
    body = (
        home_link() +
        "<h1>Result</h1>"
        "<div class='sub'>" + out["obj"] + "</div>"
        "<div class='card'><div>Aneurysm-pattern score</div>"
        f"<div class='big'>{pct:.0f} <span style='font-size:18px;"
        f"color:#98a2b3'>/ 100</span></div>"
        f"<div class='bar'><i style='width:{pct:.1f}%'></i></div>"
        "<div class='mono'>raw " + f"{out['score']:.4f}" +
        (f"  |  std over {out['n_models']} models {out['score_std']:.3f}"
         if out["n_models"] > 1 else "") +
        f"  |  TTA {out['tta']}</div></div>"
        + mesh +
        "<div class='card'><b>Fold models</b>" + rows + "</div>"
        "<div class='card'><a href='.'>Score another file</a></div>"
    )
    return page(body)


@model1_bp.route("/health", methods=["GET"])
def health():
    try:
        paths = _ckpt_paths()
        return {"ok": True, "checkpoints": [os.path.basename(p) for p in paths],
                "n": len(paths), "tta": TTA}
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "error": str(exc)}


def main():
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = MAX_MB * 1024 * 1024
    app.register_blueprint(model1_bp)
    print("checkpoints:", [os.path.basename(p) for p in _ckpt_paths()])
    print("open the forwarded port 5001, page is at /model1/")
    app.run(host="0.0.0.0", port=5001, debug=False)


if __name__ == "__main__":
    main()
