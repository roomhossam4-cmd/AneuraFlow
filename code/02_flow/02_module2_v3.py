"""AneuraFlow Module 2 v3 (Colab GPU). Own code, written from scratch.
DATA: matched carotid CFD cases from Eulzer, Richter, Probst, Hundertmark, Lawonn (2024), "A Dataset of Reconstructed Carotid
Bifurcation Lumen and Plaque Models with Centerline Tree and Simulated Hemodynamics", Zenodo, doi:10.5281/zenodo.10695923, CC BY 4.0.
Velocity and wall shear (WSS) come from the SAME simulation and time step (systolic). SI units.
WHAT IS TRAINED ON: only sparse velocity points + incompressibility + no-slip at the wall. Wall-shear values are NEVER used
in training; they are only used to grade.
TWO TESTS per case and seed:
  A) 'sparse': random sparse velocity points are training data; every other CFD node is held out. Wall shear is graded at the wall
     nodes whose first-layer velocity node was held out.
  B) 'blocked': 2 of 10 spatial regions of the wall are cut out: no velocity point within 3 mm of those wall nodes is used in training.
     Wall shear is graded only in those unseen regions. (Harder, honest test.)
Same CFD simulation for training and grading; one flow state; no patient measurement; no clinical claim."""
import os, json, time, numpy as np, torch, torch.nn as nn
from scipy.spatial import cKDTree
from scipy.cluster.vq import kmeans2
STEPS = int(os.environ.get("STEPS", 15000)); LBI = int(os.environ.get("LBFGS", 300))
SEEDS = [int(s) for s in os.environ.get("SEEDS", "0").split(",")]
CASES = os.environ.get("CASES", "case_k_006_left,case_k_004_right,case_k_010_left").split(",")
WIDTH = int(os.environ.get("WIDTH", 256)); FRAC, NEARF, MU = 0.02, 0.3, 0.00345
DATA = os.environ.get("DATA", "."); dev = "cuda" if torch.cuda.is_available() else "cpu"
print("device:", dev, "| cases", CASES, "| seeds", SEEDS, "| steps", STEPS, "| width", WIDTH, flush=True)
ALL = np.load(os.path.join(DATA, "carotid_cases.npz"))

def run(case, seed, mode):
    xt, vel, xw, wss = [ALL[f"{case}__{k}"].astype(np.float64) for k in ("xt", "vs", "xw", "ws")]
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    dwall, _ = cKDTree(xw).query(xt); inter = np.where(dwall > 1e-9)[0]; near = dwall[inter] < 5e-4
    c = xt.mean(0); S = np.abs(xt - c).max(); US = float(np.abs(vel).max())
    tt = lambda a: torch.tensor(a, dtype=torch.float32, device=dev); nx = lambda x: (x - c) / S
    Xw, Xall = tt(nx(xw)), tt(nx(xt))
    sel = rng.uniform(size=len(inter)) < np.where(near, NEARF, FRAC)
    if mode == "blocked":
        lab = kmeans2(xw, 10, seed=seed + 1, minit="++")[1]; hb = rng.choice(10, 2, replace=False); hold = np.isin(lab, hb)
        far = cKDTree(xw[hold]).query(xt[inter])[0] > 3e-3; sel &= far        # drop training points near the held-out wall regions
    tr = inter[sel]; te = inter[~sel]
    Xtr, Vtr = tt(nx(xt[tr])), tt(vel[tr] / US)
    class Net(nn.Module):
        def __init__(s, h=WIDTH, n=5):
            super().__init__(); L = [nn.Linear(6, h), nn.Tanh()]
            for _ in range(n - 1): L += [nn.Linear(h, h), nn.Tanh()]
            L += [nn.Linear(h, 3)]; s.f = nn.Sequential(*L)
            for m in s.modules():
                if isinstance(m, nn.Linear): nn.init.xavier_normal_(m.weight); nn.init.zeros_(m.bias)
        def forward(s, X):
            dm = torch.cdist(X.detach(), Xw); xn = Xw[dm.argmin(1)]; d = torch.sqrt(((X - xn) ** 2).sum(1, keepdim=True) + 1e-14)
            return torch.tanh(d / 0.0015) * s.f(torch.cat([X, torch.tanh(d / 0.003), torch.tanh(d / 0.015), d], 1))
    net = Net().to(dev)
    def div(X):
        X = X.clone().requires_grad_(True); o = net(X)
        return sum(torch.autograd.grad(o[:, i].sum(), X, create_graph=True)[0][:, i] for i in range(3))
    def loss(Xc, Xb, Vb):
        ld = ((net(Xb) - Vb) ** 2).mean(); lc = (div(Xc) ** 2).mean(); return ld + 1e-4 * lc, ld.item(), lc.item()
    opt = torch.optim.Adam(net.parameters(), lr=1e-3); sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, STEPS, eta_min=1e-6); t0 = time.time()
    for it in range(STEPS):
        bi = torch.randint(0, len(Xtr), (4096,), device=dev); Xc = Xall[torch.randint(0, len(Xall), (2048,), device=dev)]
        opt.zero_grad(); l, ld, lc = loss(Xc, Xtr[bi], Vtr[bi]); l.backward(); opt.step(); sch.step()
        if it % max(1, STEPS // 8) == 0 or it == STEPS - 1: print(f"  {case} {mode} seed {seed} step {it} data {ld:.2e} div {lc:.2e} {time.time()-t0:.0f}s", flush=True)
    if LBI > 0:
        Xc = Xall[torch.randperm(len(Xall), device=dev)[:3000]]; ix = torch.randperm(len(Xtr), device=dev)[:8000]
        lb = torch.optim.LBFGS(net.parameters(), lr=1, max_iter=LBI, history_size=50, line_search_fn="strong_wolfe")
        def cl(): lb.zero_grad(); l, _, _ = loss(Xc, Xtr[ix], Vtr[ix]); l.backward(); return l
        lb.step(cl)
    def pred(X):
        with torch.no_grad(): return torch.cat([net(tt(nx(X))[i:i + 4096]) for i in range(0, len(X), 4096)]).cpu().numpy() * US
    pr = pred(xt[te]); ve = vel[te]
    d1, j1 = cKDTree(xt[inter]).query(xw); n1 = inter[j1]
    est = MU * np.linalg.norm(pred(xt[n1]), axis=1) / d1; raw = MU * np.linalg.norm(vel[n1], axis=1) / d1
    if mode == "sparse": m = ~np.isin(n1, tr)
    else: m = hold
    sc = lambda e: dict(pearson=float(np.corrcoef(e[m], wss[m])[0, 1]), rmse=float(np.sqrt(((e[m] - wss[m]) ** 2).mean())), mean_ratio=float(e[m].mean() / wss[m].mean()))
    return dict(case=case, seed=seed, mode=mode, n_train=int(len(tr)), vel_rel_L2=float(np.linalg.norm(pr - ve) / np.linalg.norm(ve)),
                vel_baseline=float(np.linalg.norm(ve - vel[tr].mean(0)) / np.linalg.norm(ve)), n_wall_graded=int(m.sum()),
                wss_cfd_mean=float(wss[m].mean()), wss_cfd_std=float(wss[m].std()), pinn=sc(est), ceiling_raw_cfd_first_layer=sc(raw), _est=est, _wss=wss, _m=m)

R = [run(c, s, md) for c in CASES for s in SEEDS for md in ("sparse", "blocked")]
print("\n================ RESULTS (wall shear graded against the dataset's own WSS; labels never used in training) ================")
for r in R:
    p, q = r["pinn"], r["ceiling_raw_cfd_first_layer"]
    print(f"{r['case']} seed {r['seed']} {r['mode']:7s}: velocity err {100*r['vel_rel_L2']:.1f}% (baseline {100*r['vel_baseline']:.0f}%) | WSS correlation {p['pearson']:.3f}, RMSE {p['rmse']:.2f} Pa (CFD std {r['wss_cfd_std']:.2f}), mean ratio {p['mean_ratio']:.2f} | data ceiling (raw CFD first layer) {q['pearson']:.3f}")
print("\nAverages over cases and seeds:")
for md in ("sparse", "blocked"):
    s = [r for r in R if r["mode"] == md]
    print(f"  {md}: velocity err {100*np.mean([r['vel_rel_L2'] for r in s]):.1f}%, WSS correlation {np.mean([r['pinn']['pearson'] for r in s]):.3f} (min {min(r['pinn']['pearson'] for r in s):.3f}), mean ratio {np.mean([r['pinn']['mean_ratio'] for r in s]):.2f}")
print("Caveat: training velocity and grading wall shear come from the same CFD simulation (Eulzer et al., CC BY 4.0). Not patient data. No clinical claim.")
json.dump([{k: v for k, v in r.items() if not k.startswith("_")} for r in R], open("module2_v3_results.json", "w"), indent=1)
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
fig, ax = plt.subplots(1, 2, figsize=(11, 4.6))
for a, md in zip(ax, ("sparse", "blocked")):
    r = [x for x in R if x["mode"] == md][0]; m = r["_m"]
    a.scatter(r["_wss"][m], r["_est"][m], s=3, alpha=.4); mx = float(np.percentile(r["_wss"][m], 99)); a.plot([0, mx], [0, mx], "k-"); a.set_xlim(0, mx); a.set_ylim(0, mx)
    a.set_xlabel("CFD wall shear (Pa)"); a.set_ylabel("PINN wall shear (Pa)"); a.set_title(f"{md}: {r['case']} seed {r['seed']}, corr {r['pinn']['pearson']:.2f}")
plt.tight_layout(); plt.savefig("module2_v3_figure.png", dpi=120)
try:
    from IPython.display import Image, display; display(Image("module2_v3_figure.png"))
except Exception: pass
