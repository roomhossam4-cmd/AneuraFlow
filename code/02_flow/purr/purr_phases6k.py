"""All-phases model at full budget, fair slice hold-out (PURR-P7). Own code, from scratch.
Needs, in the same folder as this file: data/ICA007_mri.npz, data/BAS111_mri.npz, purr_run.py, purr_slice.py.
Every row carries net, nearest and kNN-8 on the identical test voxels. WSS labels are never used."""
import json, time, numpy as np, torch
from purr_run import load, metrics, nearest
from purr_slice import split
dev = "cuda" if torch.cuda.is_available() else "cpu"

def knn_mean(xtr, ytr, xte, k=8):
    out = np.zeros((len(xte), 3))
    for i in range(0, len(xte), 512):
        d = ((xte[i:i+512, None, :] - xtr[None]) ** 2).sum(-1)
        out[i:i+512] = ytr[np.argsort(d, axis=1)[:, :k]].mean(1)
    return out

def plain(in_dim, w):
    return torch.nn.Sequential(torch.nn.Linear(in_dim, w), torch.nn.Tanh(),
                               torch.nn.Linear(w, w), torch.nn.Tanh(),
                               torch.nn.Linear(w, w), torch.nn.Tanh(),
                               torch.nn.Linear(w, 3)).to(dev)

def run(case, steps, width, seed):
    xyz, V, mask = load(case)
    ph = int(np.linalg.norm(V, axis=2)[:, mask].mean(1).argmax())
    X, Vm, T = xyz[mask], V[:, mask], V.shape[0]
    held, ax, sl = split(X)
    tr, te = np.where(~held)[0], np.where(held)[0]
    base = (X - X.mean(0)) / (X.std(0) + 1e-9)
    F, Y = [], []
    for t in range(T):
        a = 2 * np.pi * t / T
        F.append(np.concatenate([base[tr], np.full((len(tr), 2), 0.0) + [np.sin(a), np.cos(a)]], 1))
        Y.append(Vm[t][tr])
    Xtr = torch.tensor(np.concatenate(F), dtype=torch.float32, device=dev)
    Ytr = torch.tensor(np.concatenate(Y), dtype=torch.float32, device=dev)
    print(case, "seed", seed, "train", len(Ytr), "test", len(te), "phases", T, "peak phase", ph, flush=True)
    torch.manual_seed(seed)
    net = plain(5, width)
    opt = torch.optim.Adam(net.parameters(), 1e-3)
    t0 = time.time()
    for i in range(steps):
        opt.zero_grad(); ((net(Xtr) - Ytr) ** 2).mean().backward(); opt.step()
        if i % 1500 == 0:
            print("  step", i, f"{time.time()-t0:.0f}s", flush=True)
    rows, nr, kr = [], [], []
    for t in range(T):
        a = 2 * np.pi * t / T
        Xte = torch.tensor(np.concatenate([base[te], np.full((len(te), 2), 0.0) + [np.sin(a), np.cos(a)]], 1),
                           dtype=torch.float32, device=dev)
        with torch.no_grad():
            P = net(Xte).cpu().numpy()
        Ye = Vm[t][te]
        rows.append(metrics(P, Ye))
        nr.append(metrics(nearest(X[tr], Vm[t][tr], X[te]), Ye))
        kr.append(metrics(knn_mean(X[tr], Vm[t][tr], X[te], 8), Ye))
    avg = lambda L, k: float(np.mean([d[k] for d in L]))
    out = dict(experiment="alt-phases6k", case=case, seed=seed, steps=steps, width=width, n_phases=T,
               n_train=int(len(Ytr)), n_test=int(len(te)), sec=round(time.time() - t0, 1),
               net={k: avg(rows, k) for k in ("r2_mean", "cos", "mag_ratio")},
               nearest={k: avg(nr, k) for k in ("r2_mean", "cos", "mag_ratio")},
               knn8={k: avg(kr, k) for k in ("r2_mean", "cos", "mag_ratio")},
               net_r2_range=[float(min(d["r2_mean"] for d in rows)), float(max(d["r2_mean"] for d in rows))])
    print(json.dumps(out), flush=True)
    open("results_phases6k.jsonl", "a").write(json.dumps(out) + "\n")
    return out

if __name__ == "__main__":
    print("device", dev, flush=True)
    for case in ("ICA007", "BAS111"):
        for seed in (0, 1, 2):
            run(case, 6000, 192, seed)
