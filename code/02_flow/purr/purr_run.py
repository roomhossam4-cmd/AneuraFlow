"""PURR real-patient reconstruction run. Own code. No WSS labels in any loss."""
import argparse, json, time, numpy as np, torch
torch.set_num_threads(1)

def load(case):
    d = np.load(f"data/{case}_mri.npz")
    return d["xyz"].astype(np.float32), d["V"].astype(np.float32), d["mask"].astype(bool)

def r2(p, t):
    sr = ((p - t) ** 2).sum(0); st = ((t - t.mean(0)) ** 2).sum(0)
    return 1 - sr / np.maximum(st, 1e-12)

def metrics(p, t):
    r = r2(p, t); n = np.linalg.norm(p, axis=1); m = np.linalg.norm(t, axis=1)
    cos = (p * t).sum(1) / (n * m + 1e-12)
    return dict(r2_mean=float(r.mean()), r2_u=float(r[0]), r2_v=float(r[1]), r2_w=float(r[2]),
                cos=float(np.nanmean(cos)), mag_ratio=float(n.mean() / (m.mean() + 1e-12)))

def nearest(xtr, ytr, xte):
    out = np.zeros((len(xte), 3))
    for i in range(0, len(xte), 512):
        d = ((xte[i:i+512, None, :] - xtr[None]) ** 2).sum(-1)
        out[i:i+512] = ytr[d.argmin(1)]
    return out

def make(width):
    return torch.nn.Sequential(torch.nn.Linear(3, width), torch.nn.Tanh(),
                               torch.nn.Linear(width, width), torch.nn.Tanh(),
                               torch.nn.Linear(width, width), torch.nn.Tanh(),
                               torch.nn.Linear(width, 3))

def run(case, frac, steps, width, div_w, seed, lbfgs):
    xyz, V, mask = load(case)
    sp = np.linalg.norm(V, axis=2)
    ph = int(sp[:, mask].mean(1).argmax())
    X, Y = xyz[mask], V[ph][mask]
    rs = np.random.RandomState(seed); idx = rs.permutation(len(X))
    ntr = max(4, int(frac * len(X))); tr, te = idx[:ntr], idx[ntr:]
    mu, sd = X.mean(0), X.std(0) + 1e-9
    Xn = (X - mu) / sd
    xt = torch.tensor(Xn[tr]); yt = torch.tensor(Y[tr])
    torch.manual_seed(seed); net = make(width)
    opt = torch.optim.Adam(net.parameters(), 1e-3)
    t0 = time.time()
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
    out = dict(case=case, phase=ph, n_lumen=int(len(X)), n_train=int(ntr), n_test=int(len(te)),
               steps=steps, width=width, div_w=div_w, seed=seed, lbfgs=bool(lbfgs),
               sec=round(time.time() - t0, 1))
    out["pinn"] = metrics(P, Y[te]); out["nearest"] = metrics(nearest(X[tr], Y[tr], X[te]), Y[te])
    return out

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", default="ICA007,BAS111")
    ap.add_argument("--frac", type=float, default=0.15)
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--width", type=int, default=64)
    ap.add_argument("--div", type=float, default=0.0)
    ap.add_argument("--seeds", default="0")
    ap.add_argument("--lbfgs", action="store_true")
    a = ap.parse_args()
    rows = []
    for c in a.cases.split(","):
        for s in [int(x) for x in a.seeds.split(",")]:
            r = run(c, a.frac, a.steps, a.width, a.div, s, a.lbfgs)
            rows.append(r); print(json.dumps(r), flush=True)
    with open("results.jsonl", "a") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
