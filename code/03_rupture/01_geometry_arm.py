import numpy as np, pandas as pd
from scipy.optimize import minimize
import sys; sys.path.insert(0, '../04_figures')
from roc_core import auc_roc, roc_curve, bootstrap_auc

t = pd.read_csv('../../results/aneux_dev_table.csv')
foldcols = [c for c in t.columns if c.startswith('fold_r')]
# The geometric indices are the 170 columns the paper declares. age and male are clinical
# covariates, not indices, and are excluded here; including them silently made the model a
# 172-feature model and changed the number this script reports.
feat = [c for c in t.columns
        if c not in (['row_id', 'y', 'group', 'source', 'age', 'male'] + foldcols)]
X = t[feat].astype(float).values
y = t.y.values.astype(int)


def fit(Xtr, ytr, C=0.1):
    mu = np.nanmedian(Xtr, axis=0)
    mu = np.where(np.isnan(mu), 0, mu)
    Xf = np.where(np.isnan(Xtr), mu, Xtr)
    sd = Xf.std(axis=0)
    sd[sd == 0] = 1
    Z = (Xf - mu) / sd
    n, d = Z.shape
    Zb = np.hstack([np.ones((n, 1)), Z])

    def obj(w):
        z = Zb @ w
        ll = np.logaddexp(0, z) - ytr * z
        reg = 0.5 * np.sum(w[1:] ** 2)
        p = 1 / (1 + np.exp(-z))
        g = np.empty_like(w)
        # The objective is C * sum(logloss) + 0.5 * ||w||^2, so the gradient of the data term
        # carries the same C as the objective. The earlier version scaled the objective by C and
        # left the gradient unscaled, so L-BFGS-B followed a gradient that did not belong to the
        # function it was minimising and the declared C was not the effective regularisation.
        g[0] = C * (p - ytr).sum()
        g[1:] = C * (Z.T @ (p - ytr)) + w[1:]
        return C * ll.sum() + reg, g

    r = minimize(obj, np.zeros(d + 1), jac=True, method='L-BFGS-B',
                 options={'maxiter': 500})
    return r.x, mu, sd


def predict(w, mu, sd, Xte):
    Xf = np.where(np.isnan(Xte), mu, Xte)
    Z = (Xf - mu) / sd
    return 1 / (1 + np.exp(-(np.hstack([np.ones((len(Z), 1)), Z]) @ w)))


preds = np.zeros((len(foldcols), len(y)))
for r, fc in enumerate(foldcols):
    f = t[fc].values
    for k in range(5):
        tr = f != k
        te = f == k
        w, mu, sd = fit(X[tr], y[tr])
        preds[r, te] = predict(w, mu, sd, X[te])
    print('repeat', r, 'AUC', round(auc_roc(preds[r], y), 4), flush=True)

avg = preds.mean(axis=0)
per = [auc_roc(preds[r], y) for r in range(len(foldcols))]
print('averaged OOF AUC', round(auc_roc(avg, y), 4))
print('mean of repeat AUCs', round(float(np.mean(per)), 4), 'sd', round(float(np.std(per)), 4))
np.save('../../results/rupture_oof.npy', avg)
np.save('../../results/rupture_repeats.npy', preds)
np.save('../../results/rupture_y.npy', y)
print('CI', [round(x, 4) for x in bootstrap_auc(avg, y, t.group.values, n=500)])
