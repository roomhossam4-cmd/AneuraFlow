"""AneuraFlow Module 2 - Colab GPU run v2 (own code, written from scratch).
Fits a velocity field to sparse velocity points from the site's carotid CFD (time-2300) and grades it on HELD-OUT CFD
points and on the CFD wall shear (carotid_wss). SI units. Physics: incompressibility + no-slip at the wall.
The CFD snapshot is a transient blood/contrast mixture, so steady Navier-Stokes is NOT imposed.
Caveats printed at the end: training points and grading data come from the same CFD run; one time step; viscosity of
the CFD is unknown (swept below); no clinical claim."""
import os, sys, json, time, numpy as np, torch, torch.nn as nn
STEPS = int(os.environ.get("STEPS", 30000)); LBFGS_IT = int(os.environ.get("LBFGS", 500))
SEEDS = [int(s) for s in os.environ.get("SEEDS", "0,1,2").split(",")]
WIDTH = int(os.environ.get("WIDTH", 256)); DEPTH = int(os.environ.get("DEPTH", 5))
FRAC, NEARF = 0.05, 0.5          # training fraction: deep interior / inside the 1 mm wall layer (rest is held out)
MUS = [0.0030, 0.0035, 0.0040, 0.0045, 0.0050]   # viscosity sweep (Pa s), applied after training
DATA = os.environ.get("DATA", ".")
dev = "cuda" if torch.cuda.is_available() else "cpu"
print("device:", dev, "| steps", STEPS, "| seeds", SEEDS, "| width", WIDTH)
from scipy.spatial import cKDTree
W = np.loadtxt(os.path.join(DATA, "carotid_wss"), skiprows=1); T = np.loadtxt(os.path.join(DATA, "time-2300"), skiprows=1)
xw, wss_cfd, xt, vel = W[:, 1:4], W[:, 4], T[:, 1:4], T[:, 5:8]
dwall, _ = cKDTree(xw).query(xt)
inter = np.where(dwall > 1e-6)[0]; near = dwall[inter] < 1e-3
c = xt.mean(0); S = np.abs(xt - c).max(); US = 0.3
nx = lambda x: (x - c) / S
tt = lambda a: torch.tensor(a, dtype=torch.float32, device=dev)
Xw = tt(nx(xw)); Xall = tt(nx(xt))
# wall normals (local PCA of 12 nearest wall nodes), pointed into the fluid
_, nb = cKDTree(xw).query(xw, k=12); N = np.zeros_like(xw)
for i in range(len(xw)):
    N[i] = np.linalg.svd(xw[nb[i]] - xw[nb[i]].mean(0))[2][-1]
_, nbi = cKDTree(nx(xt[inter])).query(nx(xw), k=12)
dirn = nx(xt[inter])[nbi].mean(1) - nx(xw); N = N * np.sign((dirn * N).sum(1, keepdims=True))
d1, j1 = cKDTree(xt[inter]).query(xw); n1 = inter[j1]; X1 = tt(nx(xt[n1])); D1 = d1   # first CFD layer above each wall node (positions only)
Nt = tt(N); Xoff = Xw + Nt * (2e-5 / S)           # evaluate wall shear 0.02 mm inside the wall

class Net(nn.Module):
    def __init__(s, h=WIDTH, n=DEPTH):
        super().__init__(); L = [nn.Linear(6, h), nn.Tanh()]
        for _ in range(n - 1): L += [nn.Linear(h, h), nn.Tanh()]
        L += [nn.Linear(h, 3)]; s.f = nn.Sequential(*L)
        for m in s.modules():
            if isinstance(m, nn.Linear): nn.init.xavier_normal_(m.weight); nn.init.zeros_(m.bias)
    def forward(s, X):                              # velocity forced to 0 at the wall through tanh(d/DL)
        dm = torch.cdist(X.detach(), Xw); xn = Xw[dm.argmin(1)]
        d = torch.sqrt(((X - xn) ** 2).sum(1, keepdim=True) + 1e-12)
        return torch.tanh(d / 0.0015) * s.f(torch.cat([X, torch.tanh(d / 0.003), torch.tanh(d / 0.015), d], 1))

def run(seed):
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    sel = rng.uniform(size=len(inter)) < np.where(near, NEARF, FRAC); tr, te = inter[sel], inter[~sel]
    Xtr, Vtr = tt(nx(xt[tr])), tt(vel[tr] / US); net = Net().to(dev)
    def div(X):
        X = X.clone().requires_grad_(True); o = net(X)
        return sum(torch.autograd.grad(o[:, i].sum(), X, create_graph=True)[0][:, i] for i in range(3))
    def loss(Xc, Xb=None, Vb=None):
        Xb = Xtr if Xb is None else Xb; Vb = Vtr if Vb is None else Vb
        ld = ((net(Xb) - Vb) ** 2).mean(); lc = (div(Xc) ** 2).mean() * S ** 2
        return ld + 0.1 * lc, ld.item(), lc.item()
    opt = torch.optim.Adam(net.parameters(), lr=1e-3); sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, STEPS, eta_min=1e-6)
    t0 = time.time()
    for it in range(STEPS):
        bi = torch.randint(0, len(Xtr), (4096,), device=dev); Xc = Xall[torch.randint(0, len(Xall), (2048,), device=dev)]
        opt.zero_grad(); l, ld, lc = loss(Xc, Xtr[bi], Vtr[bi]); l.backward(); opt.step(); sch.step()
        if it % max(1, STEPS // 10) == 0 or it == STEPS - 1: print(f"seed {seed} step {it} data {ld:.2e} div {lc:.2e} {time.time()-t0:.0f}s", flush=True)
    if LBFGS_IT > 0:
        Xc = Xall[torch.randperm(len(Xall), device=dev)[:6000]]
        lb = torch.optim.LBFGS(net.parameters(), lr=1, max_iter=LBFGS_IT, history_size=50, line_search_fn="strong_wolfe")
        def cl(): lb.zero_grad(); l, _, _ = loss(Xc); l.backward(); return l
        lb.step(cl)
    with torch.no_grad(): pr = torch.cat([net(tt(nx(xt[te]))[i:i + 8192]) for i in range(0, len(te), 8192)]).cpu().numpy() * US
    ve = vel[te]; rel = float(np.linalg.norm(pr - ve) / np.linalg.norm(ve)); base = float(np.linalg.norm(ve - vel[tr].mean(0)) / np.linalg.norm(ve))
    Xg = Xoff.clone().requires_grad_(True); o = net(Xg)
    G = torch.stack([torch.autograd.grad(o[:, i].sum(), Xg, retain_graph=True)[0] for i in range(3)], 1) * (US / S)
    with torch.no_grad(): u1 = net(X1).cpu().numpy() * US
    g_pinn = np.linalg.norm(u1, axis=1) / D1          # PINN speed at the first-layer node / its distance to the wall (1/s)
    res = dict(seed=seed, n_train=int(len(tr)), n_heldout=int(len(te)), vel_rel_L2=rel, baseline=base, wss={})
    for mu in MUS:
        tr_ = mu * torch.bmm(G + G.transpose(1, 2), Nt.unsqueeze(-1)).squeeze(-1); tr_ = tr_ - (tr_ * Nt).sum(1, keepdim=True) * Nt
        ws = tr_.norm(dim=1).detach().cpu().numpy()
        res["wss"][str(mu)] = dict(pearson=float(np.corrcoef(ws, wss_cfd)[0, 1]), rmse=float(np.sqrt(((ws - wss_cfd) ** 2).mean())), mean=float(ws.mean()))
        if mu == 0.0035: ws_keep = ws
    res["_pr"], res["_te"], res["_ws"], res["_g"] = pr, te, ws_keep, g_pinn
    return res

results = [run(s) for s in SEEDS]
from scipy.cluster.vq import kmeans2
print("\n=========== RESULTS (held-out CFD points; CFD mean wall shear = %.3f Pa) ===========" % wss_cfd.mean())
for r in results:
    print(f"seed {r['seed']}: train pts {r['n_train']}, held-out pts {r['n_heldout']}, velocity error {100*r['vel_rel_L2']:.1f}% (constant-guess baseline {100*r['baseline']:.1f}%)")
    for mu, v in r["wss"].items(): print(f"   viscosity {mu}: wall-shear correlation {v['pearson']:.3f}, RMSE {v['rmse']:.3f} Pa, PINN mean {v['mean']:.3f} Pa")
print("Note: the viscosity sweep is a calibration against the CFD wall shear itself; report it as such, not as a blind prediction.")

# ---------- wall shear v2: shear-thinning law on the first-layer shear rate, graded on spatially blocked held-out wall nodes
# wss = a * g^b is FITTED on the training blocks' CFD wall-shear labels (a calibration; blood is shear-thinning, not Newtonian)
# and graded on 2 held-out spatial blocks at a time (10 k-means blocks of wall nodes, 5 folds), so no neighbouring wall node leaks.
lab = kmeans2(xw, 10, seed=1, minit="++")[1]
dN = np.linalg.norm(vel[n1], axis=1) / D1
def blocked(g, name):
    P = np.zeros(len(g)); fo = []
    for k in range(5):
        te_ = np.isin(lab, [2 * k, 2 * k + 1]); tr_ = ~te_ & (g > 1)
        b, a = np.polyfit(np.log(g[tr_]), np.log(wss_cfd[tr_] + 1e-3), 1)
        P[te_] = np.exp(a) * np.maximum(g[te_], 1) ** b; fo.append(np.corrcoef(P[te_], wss_cfd[te_])[0, 1])
    print(f"  {name}: pooled correlation {np.corrcoef(P, wss_cfd)[0,1]:.3f}, RMSE {np.sqrt(((P-wss_cfd)**2).mean()):.3f} Pa, mean ratio {P.mean()/wss_cfd.mean():.3f}, per-fold correlation {np.round(fo,2).tolist()}")
    return P
print("\n=========== WALL SHEAR v2 (held-out spatial blocks; CFD mean %.3f Pa, std %.3f) ===========" % (wss_cfd.mean(), wss_cfd.std()))
print("  Reference ceiling (no PINN): same law applied to the real CFD first-layer velocity:"); blocked(dN, "raw CFD velocity")
for r in results: blocked(r["_g"], f"PINN seed {r['seed']}")
gE = np.mean([r["_g"] for r in results], 0); PE = blocked(gE, f"PINN ensemble of {len(results)} seeds")
print("  Plain correlation of un-fitted shear rate with CFD wall shear: PINN ensemble %.3f | raw CFD velocity %.3f" % (np.corrcoef(gE, wss_cfd)[0, 1], np.corrcoef(dN, wss_cfd)[0, 1]))
print("Read this honestly: velocity points and wall shear come from the same CFD file; the raw-CFD line is the best this method can do on this data.")
json.dump([{k: v for k, v in r.items() if not k.startswith("_")} for r in results], open("module2_results.json", "w"), indent=1)
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
r = results[0]; ve = vel[r["_te"]]
fig, ax = plt.subplots(1, 3, figsize=(16, 4.6))
ax[0].scatter(np.linalg.norm(ve, axis=1), np.linalg.norm(r["_pr"], axis=1), s=2, alpha=.3); m = np.linalg.norm(ve, axis=1).max(); ax[0].plot([0, m], [0, m], "k-")
ax[0].set_xlabel("CFD speed (m/s)"); ax[0].set_ylabel("PINN speed (m/s)"); ax[0].set_title("Held-out points, seed %d" % r["seed"])
ax[1].scatter(wss_cfd, r["_ws"], s=3, alpha=.4); ax[1].plot([0, 4], [0, 4], "k-"); ax[1].set_xlim(0, 4); ax[1].set_ylim(0, 4)
ax[1].set_xlabel("CFD wall shear (Pa)"); ax[1].set_ylabel("PINN wall shear (Pa), viscosity 0.0035"); ax[1].set_title("Wall shear, 4,432 wall nodes")
ax[2].scatter(wss_cfd, PE, s=3, alpha=.4); ax[2].plot([0, 4], [0, 4], "k-"); ax[2].set_xlim(0, 4); ax[2].set_ylim(0, 4); ax[2].set_xlabel("CFD wall shear (Pa)"); ax[2].set_ylabel("v2 estimate (Pa), blocked held-out"); ax[2].set_title("v2: ensemble + shear-thinning law")
plt.tight_layout(); plt.savefig("module2_figure.png", dpi=120)
try:
    from IPython.display import Image, display; display(Image("module2_figure.png"))
except Exception: pass
