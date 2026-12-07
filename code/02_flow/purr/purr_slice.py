"""Slice-holdout run. Reuses purr_run.py; only the split changes."""
import argparse, json, numpy as np, torch
from purr_run import load, metrics, nearest, make
torch.set_num_threads(1)

def split(X):
    ext = X.max(0) - X.min(0); ax = int(np.argmax(ext))
    u = np.unique(X[:, ax]); idx = np.searchsorted(u, X[:, ax])
    c = np.bincount(idx, minlength=len(u)); sac = int(np.argmax(c))
    lo, hi = max(0, sac - 1), min(len(u) - 1, sac + 1)
    return (idx >= lo) & (idx <= hi), ax, [lo, sac, hi]

def run(case, steps, width, div_w, seed, lbfgs):
    xyz, V, mask = load(case)
    sp = np.linalg.norm(V, axis=2)
    ph = int(sp[:, mask].mean(1).argmax())
    X, Y = xyz[mask], V[ph][mask]
    held, ax, sl = split(X)
    tr, te = np.where(~held)[0], np.where(held)[0]
    mu, sd = X.mean(0), X.std(0) + 1e-9; Xn = (X - mu) / sd
    xt, yt = torch.tensor(Xn[tr]), torch.tensor(Y[tr])
    torch.manual_seed(seed); net = make(width)
    opt = torch.optim.Adam(net.parameters(), 1e-3)
    for _ in range(steps):
        opt.zero_grad(); loss = ((net(xt) - yt) ** 2).mean()
        if div_w > 0:
            xc = xt.clone().requires_grad_(True); v = net(xc)
            dv = sum(torch.autograd.grad(v[:, k].sum(), xc, create_graph=True)[0][:, k] for k in range(3))
            loss = loss + div_w * (dv ** 2).mean()
        loss.backward(); opt.step()
    if lbfgs:
        lb = torch.optim.LBFGS(net.parameters(), lr=0.5, max_iter=200, history_size=50)
        def cl():
            lb.zero_grad(); l = ((net(xt) - yt) ** 2).mean(); l.backward(); return l
        lb.step(cl)
    with torch.no_grad():
        P = net(torch.tensor(Xn[te])).numpy()
    out = dict(experiment="slice", case=case, phase=ph, n_train=int(len(tr)), n_test=int(len(te)),
               axis=ax, slices=sl, steps=steps, width=width, div_w=div_w, seed=seed, lbfgs=bool(lbfgs))
    out["pinn"] = metrics(P, Y[te]); out["nearest"] = metrics(nearest(X[tr], Y[tr], X[te]), Y[te])
    return out

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", default="ICA007,BAS111")
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--width", type=int, default=192)
    ap.add_argument("--div", type=float, default=1e-3)
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--lbfgs", action="store_true")
    a = ap.parse_args()
    for c in a.cases.split(","):
        for s in [int(x) for x in a.seeds.split(",")]:
            r = run(c, a.steps, a.width, a.div, s, a.lbfgs)
            print(json.dumps(r), flush=True)
            open("results_slice.jsonl", "a").write(json.dumps(r) + "\n")
