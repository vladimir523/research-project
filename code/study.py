"""Local study of correlation-block contributions. No external data or SSH.

Main: python study.py run --workers 4
Pilot: python study.py pilot
"""
import os
for _name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_name] = '1'

from pathlib import Path
from types import SimpleNamespace
from functools import lru_cache
import argparse
import concurrent.futures
import json
import platform
import time
import warnings

import numpy as np
import pandas as pd
import scipy
from scipy.special import expit, ndtr, ndtri, roots_hermitenorm, xlogy
from scipy.stats import qmc
import sklearn
from sklearn.mixture import GaussianMixture
from sklearn.metrics import adjusted_rand_score
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results'
OUT.mkdir(exist_ok=True)
MASTER = 20261117
REPEATS = 60
NS = (200, 600, 1800, 5400)
ANCHORS = (1., 2.5, 4.)
RHOS = (0., .4, .6)
DELTAS = (0., 2., 4.)
UI = [0, 1, 4, 5, 6]
WI = [2, 3]

def rng_for(seed, part):
    return np.random.default_rng(np.random.SeedSequence([MASTER, seed, part]))

def normal_samples(seed, part, n):
    rng = rng_for(seed, part)
    return rng.standard_normal((n, 8)), rng.integers(0, 2, n)

def transform(z, g, rho, anchor, delta=0):
    x = z.copy()
    rs = .8 * g
    rw = rho * g
    x[:, 1] = rs*z[:, 0] + np.sqrt(1-rs*rs)*z[:, 1]
    x[:, 3] = rw*z[:, 2] + np.sqrt(1-rw*rw)*z[:, 3]
    x[:, 4] += anchor*(g-.5)
    x[:, 7] += delta*(g-.5)
    return x

def lr(a, b, rho):
    return -.5*np.log1p(-rho*rho) - .5*(a*a+b*b-2*rho*a*b)/(1-rho*rho) + .5*(a*a+b*b)

def entropy(p):
    p = np.clip(p, 0, 1)
    return -xlogy(p, p) - xlogy(1-p, 1-p)

@lru_cache(maxsize=20)
def quadrature(order):
    x, w = roots_hermitenorm(order)
    return x, w/np.sqrt(2*np.pi)

def exact_mixture(rho, anchor):
    cov = np.repeat(np.eye(7)[None], 2, axis=0)
    cov[1, 0, 1] = cov[1, 1, 0] = .8
    cov[1, 2, 3] = cov[1, 3, 2] = rho
    means = np.zeros((2, 7))
    means[:, 4] = [-anchor/2, anchor/2]
    return SimpleNamespace(means_=means, covariances_=cov, precisions_=np.linalg.inv(cov),
                           weights_=np.array([.5, .5]))

def coefficients(model):
    p0, p1 = model.precisions_
    m0, m1 = model.means_
    q = -.5*(p1-p0)
    b = p1@m1-p0@m0
    c = (np.log(model.weights_[1]/model.weights_[0])
         -.5*(np.linalg.slogdet(model.covariances_[1])[1]-np.linalg.slogdet(model.covariances_[0])[1])
         -.5*(m1@p1@m1-m0@p0@m0))
    return q, b, c

def decision(model, x):
    q, b, c = coefficients(model)
    return (np.einsum('ni,ij,nj->n', x, q, x)+x@b+c > 0).astype(int)

def positive_quadratic(a, b, c):
    b, c = np.broadcast_arrays(b, c)
    if abs(a) < 1e-12:
        return np.where(abs(b)>1e-12, ndtr(c/np.maximum(abs(b), 1e-300)), (c>0).astype(float))
    discriminant = b*b-4*a*c
    root = np.sqrt(np.maximum(discriminant, 0))
    lo = np.minimum((-b-root)/(2*a), (-b+root)/(2*a))
    hi = np.maximum((-b-root)/(2*a), (-b+root)/(2*a))
    p = ndtr(lo)+ndtr(-hi) if a>0 else ndtr(hi)-ndtr(lo)
    return np.clip(np.where(discriminant>0, p, 1. if a>0 else 0.), 0, 1)

def conditional_probability(model, x, rho, order):
    """P(C=1|U,G). W values in x are ignored."""
    q, b, c = coefficients(model)
    u = x[:, UI]
    constant = np.einsum('ni,ij,nj->n', u, q[np.ix_(UI, UI)], u)+u@b[UI]+c
    linear = 2*u@q[np.ix_(UI, WI)]+b[WI]
    nodes, weights = quadrature(order)
    v = nodes[None, :]
    q11, q12, q22 = q[2,2], q[2,3], q[3,3]
    sd = np.sqrt(1-rho*rho)
    a = q22*sd*sd
    out = np.empty(len(x))
    for first in range(0, len(x), 128):
        last = min(first+128, len(x))
        l1 = linear[first:last, 0, None]
        l2 = linear[first:last, 1, None]
        bb = sd*(2*(q12+q22*rho)*v+l2)
        cc = ((q11+2*q12*rho+q22*rho*rho)*v*v
              +(l1+rho*l2)*v+constant[first:last, None])
        out[first:last] = positive_quadratic(a, bb, cc)@weights
    return out

def outer_points(seed, rho, anchor, power=11, part=300):
    """Stratified randomized QMC: 2**power points for each generating group."""
    rnd = int(rng_for(seed, part).integers(0, 2**31))
    z = ndtri(qmc.Sobol(8, scramble=True, seed=rnd).random_base2(power))
    x0 = transform(z, np.zeros(len(z), dtype=int), rho, anchor)
    x1 = transform(z, np.ones(len(z), dtype=int), rho, anchor)
    return np.concatenate((x0, x1))

def marker_entropy(prior_logit, q0, q1, delta, order=64):
    prior = expit(prior_logit)
    if delta == 0:
        return entropy((1-prior)*q0+prior*q1)
    nodes, w = quadrature(order)
    out = np.zeros(len(prior))
    for first in range(0, len(prior), 256):
        last = min(first+256, len(prior))
        p0 = expit(prior_logit[first:last, None]+delta*(nodes[None, :]-delta/2))
        p1 = expit(prior_logit[first:last, None]+delta*(nodes[None, :]+delta/2))
        h0 = entropy(q0[first:last, None]+(q1[first:last]-q0[first:last])[:,None]*p0)@w
        h1 = entropy(q0[first:last, None]+(q1[first:last]-q0[first:last])[:,None]*p1)@w
        out[first:last] = (1-prior[first:last])*h0+prior[first:last]*h1
    return out

def reference(model, x, rho, anchor, order=512, marker_order=64):
    prior_logit = lr(x[:,0], x[:,1], .8)+anchor*x[:,4]
    prior = expit(prior_logit)
    q0 = conditional_probability(model, x, 0, order)
    q1 = q0.copy() if rho == 0 else conditional_probability(model, x, rho, order)
    limit = float(np.mean((1-prior)*entropy(q0)+prior*entropy(q1)))
    values = np.array([marker_entropy(prior_logit, q0, q1, d, marker_order).mean() for d in DELTAS])
    return values, limit

def precise_reference(model, x, rho, anchor):
    lo, _ = reference(model, x, rho, anchor, 256)
    order = 512
    high, limit = reference(model, x, rho, anchor, order)
    err = float(np.max(np.abs(high-lo)))
    # Precision threshold is fixed before looking at the scientific effects.
    while err>5e-5 and order<4096:
        lo = high
        order *= 2
        high, limit = reference(model, x, rho, anchor, order)
        err = float(np.max(np.abs(high-lo)))
    return high, limit, order, err

def latent_reference(seed, rho, anchor, power=15):
    x = outer_points(seed, rho, anchor, power=power, part=301)
    # First and second halves represent G=0 and G=1; Z is transformed here.
    g = np.repeat([0, 1], len(x)//2)
    base = lr(x[:,0], x[:,1], .8)+anchor*x[:,4]
    w = lr(x[:,2], x[:,3], rho)
    values = []
    for d in DELTAS:
        reduced = base+d*(x[:,7]+d*(g-.5))
        full = reduced+w
        kl = expit(full)*w-np.logaddexp(0, full)+np.logaddexp(0, reduced)
        assert kl.min()>-1e-12
        values.append(float(np.maximum(kl, 0).mean()))
    return np.array(values)

def fit_model(x, seed, n_init=5, exact_init=None, tol=1e-4, max_iter=500):
    options = dict(n_components=2, covariance_type='full', n_init=n_init,
                   max_iter=max_iter, tol=tol, reg_covar=1e-5,
                   random_state=MASTER+seed)
    if exact_init is not None:
        options.update(n_init=1, means_init=exact_init.means_,
                       precisions_init=exact_init.precisions_, weights_init=exact_init.weights_)
    with warnings.catch_warnings(record=True) as records:
        warnings.simplefilter('always')
        model = GaussianMixture(**options).fit(x)
    return model, [str(w.message) for w in records]

def task(seed, rho, anchor, ns=NS, power=11, n_init=5, name='main'):
    threadpool_limits(1)
    begin = time.perf_counter()
    z, g = normal_samples(seed, 100, max(ns))
    train = transform(z, g, rho, anchor)[:, :7]
    ze, ge = normal_samples(seed, 200, 8192)
    test = transform(ze, ge, rho, anchor)[:, :7]
    x = outer_points(seed, rho, anchor, power)
    pop = exact_mixture(rho, anchor)
    cp = decision(pop, test)
    vp, lp, op, ep = precise_reference(pop, x, rho, anchor)
    vg = latent_reference(seed, rho, anchor)
    rows = []
    for n in ns:
        model, messages = fit_model(train[:n], seed, n_init)
        c = model.predict(test)
        assert np.array_equal(c, decision(model, test))
        vc, lc, order, err = precise_reference(model, x, rho, anchor)
        cov = model.covariances_
        cors = cov[:,2,3]/np.sqrt(cov[:,2,2]*cov[:,3,3])
        for k, d in enumerate(DELTAS):
            rows.append(dict(series=name, seed=seed, rho=rho, anchor=anchor, n=n, delta=d,
                V_G=vg[k], V_C=vc[k], V_star=vp[k],
                signed_gap=vc[k]-vg[k], absolute_gap=abs(vc[k]-vg[k]),
                training_component=vc[k]-vp[k], target_component=vp[k]-vg[k],
                V_C_limit=lc, V_star_limit=lp,
                ari=adjusted_rand_score(ge, c), ari_star=adjusted_rand_score(ge, cp),
                disagreement_star=min(np.mean(c!=cp), np.mean(c==cp)),
                fitted_W_correlation_difference=abs(cors[1]-cors[0]),
                converged=bool(model.converged_), iterations=model.n_iter_,
                lower_bound=model.lower_bound_, warning=' | '.join(messages),
                quadrature_order=order, quadrature_difference=err,
                population_quadrature_order=op, population_quadrature_difference=ep,
                outer_points=len(x), n_init=n_init))
    return rows, time.perf_counter()-begin

def pilot():
    rows = []
    t = time.perf_counter()
    for rho, anchor in [(0.,1.), (0.,2.5), (.4,1.), (.4,2.5)]:
        r, sec = task(90001, rho, anchor, ns=(600,5400), power=10, name='pilot')
        rows.extend(r)
        print(f'pilot rho={rho} anchor={anchor}: {sec:.2f}s', flush=True)
    pd.DataFrame(rows).to_csv(OUT/'pilot.csv', index=False)
    print(f'Pilot finished: {time.perf_counter()-t:.1f}s', flush=True)

def run(workers):
    config = dict(master_seed=MASTER, repeats=REPEATS, ns=NS, anchors=ANCHORS,
                  rhos=RHOS, deltas=DELTAS, outer_power=11, workers=workers,
                  execution='local only', data='real computed synthetic experiments, not illustrative',
                  python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__,
                  scipy=scipy.__version__, sklearn=sklearn.__version__)
    (OUT/'environment.json').write_text(json.dumps(config, indent=2), encoding='utf-8')
    checkpoint = OUT/'main_checkpoint.csv'
    rows = pd.read_csv(checkpoint).to_dict('records') if checkpoint.exists() else []
    done = {(int(r['seed']), float(r['rho']), float(r['anchor'])) for r in rows}
    jobs = [(s,r,a) for s in range(REPEATS) for a in ANCHORS for r in RHOS if (s,r,a) not in done]
    begin = time.perf_counter()
    total = len(jobs)
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(task, *job): job for job in jobs}
        for i, future in enumerate(concurrent.futures.as_completed(futures), 1):
            batch, sec = future.result()
            rows.extend(batch)
            if i%9 == 0 or i==total:
                pd.DataFrame(rows).to_csv(checkpoint, index=False)
                print(f'main {i}/{total} tasks; elapsed {time.perf_counter()-begin:.1f}s; last task {sec:.1f}s', flush=True)
    df = pd.DataFrame(rows).sort_values(['seed','anchor','rho','n','delta'])
    df.to_csv(OUT/'main.csv', index=False)
    checkpoint.unlink(missing_ok=True)
    print(f'COMPLETE {len(df)} rows in {time.perf_counter()-begin:.1f}s', flush=True)

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('command', choices=['pilot','run'])
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    if args.command == 'pilot':
        pilot()
    else:
        run(args.workers)
