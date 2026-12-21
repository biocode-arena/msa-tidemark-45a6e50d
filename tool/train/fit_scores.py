#!/usr/bin/env python3
"""Fit the residue pair model used by Tidemark from development references only.

usage: fit_scores.py <dev_dir> <out.txt> [family_to_leave_out ...]

Evidence : residue pairs in upper-case (core) reference columns.
Prior    : a log-linear model whose covariates are laboratory measurements of
           the amino acids (volume, octanol transfer energy, helix and strand
           stability), formal charge, simple chemistry flags and the number of
           nucleotide changes separating two residues in the genetic code.
Result   : joint pair probabilities q(a,b) as text, 20 rows, plus background.
No published substitution matrix or alignment-derived table enters the fit.
"""
import sys
from pathlib import Path
import numpy as np

AA = "ACDEFGHIKLMNPQRSTVWY"
IDX = {a: i for i, a in enumerate(AA)}

VOLUME = dict(A=88.6, R=173.4, N=114.1, D=111.1, C=108.5, Q=143.8, E=138.4, G=60.1, H=153.2, I=166.7,
              L=166.7, K=168.6, M=162.9, F=189.9, P=112.7, S=89.0, T=116.1, W=227.8, Y=193.6, V=140.0)
OCTANOL = dict(A=.31, R=-1.01, N=-.60, D=-.77, C=1.54, Q=-.22, E=-.64, G=0., H=.13, I=1.80, L=1.70, K=-.99,
               M=1.23, F=1.79, P=.72, S=-.04, T=.26, W=2.25, Y=.96, V=1.22)
HELIX = dict(A=0., L=.21, R=.21, M=.24, K=.26, Q=.39, E=.40, I=.41, W=.49, S=.50, Y=.53, F=.54, H=.61, V=.61,
             N=.65, T=.66, C=.68, D=.69, G=1.0, P=1.6)
STRAND = dict(T=1.1, I=1.0, Y=.96, F=.86, V=.82, M=.72, S=.70, W=.54, C=.52, L=.51, R=.45, K=.27, Q=.23, N=-.08,
              H=-.02, E=.01, A=0., D=-.94, G=-1.2, P=-1.8)
CHARGE = dict(D=-1., E=-1., K=1., R=1., H=.3)
AROMATIC = dict(F=1., W=1., Y=1., H=.5)
BRANCHED = dict(I=1., V=1., T=1.)
AMIDE_ACID = dict(D=1., E=1., N=1., Q=1.)
SMALL = dict(G=1., A=1., S=1., C=.7, T=.5, P=.5)

BASES = "TCAG"
CODE = "FFLLSSSSYY**CC*WLLLLPPPPHHQQRRRRIIIMTTTTNNKKSSRRVVVVAAAADDEEGGGG"


def codon_distance():
    where = {a: [] for a in AA}
    for n, a in enumerate(CODE):
        if a != "*":
            where[a].append((n // 16, n // 4 % 4, n % 4))
    d = np.zeros((20, 20))
    for i, a in enumerate(AA):
        for j, b in enumerate(AA):
            d[i, j] = min(sum(x != y for x, y in zip(u, v)) for u in where[a] for v in where[b])
    return d


def read(path):
    out = []
    for line in open(path):
        line = line.strip()
        if line.startswith(">"):
            out.append([line[1:].split()[0], ""])
        elif line:
            out[-1][1] += line
    return out


def covariates():
    cov = []
    for table in (VOLUME, OCTANOL, HELIX, STRAND, CHARGE, AROMATIC, BRANCHED, AMIDE_ACID, SMALL):
        f = np.array([table.get(a, 0.) for a in AA])
        f = (f - f.mean()) / f.std()
        cov.append(-np.abs(f[:, None] - f[None, :]))
        cov.append(-0.5 * (f[:, None] - f[None, :]) ** 2)
    cov.append(-codon_distance())
    cov.append(np.eye(20) * 2.0)
    for a in range(20):               # residue specific conservation, strongly shrunk
        e = np.zeros((20, 20))
        e[a, a] = 1.0
        cov.append(e)
    return np.array(cov)


def balance(k, p):
    """scale symmetric kernel k to have marginals p"""
    r = np.ones(20)
    for _ in range(200):
        r = np.sqrt(r * p / (k @ r))
    return k * r[:, None] * r[None, :]


def fit_prior(counts, p, cov, steps=60):
    """Damped Newton ascent of sum counts*log q(w) - ridge/2 |w|^2, with the
    distance slopes held non-negative (being less alike never raises a score)."""
    n = counts.sum()
    m = len(cov)
    free = m - 20
    ridge = np.full(m, 2.0)
    ridge[-20:] = 12.0
    w = np.zeros(m)
    flat = cov.reshape(m, -1)
    pp = np.outer(p, p)

    def model(w):
        return balance(pp * np.exp(np.tensordot(w, cov, 1)), p)

    def value(q, w):
        return (counts * np.log(q)).sum() - .5 * (ridge * w * w).sum()

    q = model(w)
    best = value(q, w)
    for _ in range(steps):
        g = flat @ (counts - n * q).ravel() - ridge * w
        mean = flat @ q.ravel()
        h = n * ((flat * q.ravel()) @ flat.T - np.outer(mean, mean)) + np.diag(ridge)
        active = np.ones(m, bool)
        active[:free] = ~((w[:free] <= 0) & (g[:free] <= 0))
        d = np.zeros(m)
        d[active] = np.linalg.solve(h[np.ix_(active, active)], g[active])
        t = 1.0
        while t > 1e-4:
            w2 = w + t * d
            w2[:free] = np.maximum(w2[:free], 0)
            q2 = model(w2)
            v2 = value(q2, w2)
            if v2 > best:
                break
            t *= .5
        else:
            break
        gain, w, q, best = v2 - best, w2, q2, v2
        if gain < 1e-7:
            break
    return q, w


def collect(dev, skip):
    counts = np.zeros((20, 20))
    bg = np.ones(20) * 5
    for d in sorted(Path(dev).iterdir()):
        if not d.is_dir() or d.name in skip:
            continue
        for _, s in read(d / "in.fasta"):
            for c in s.upper():
                if c in IDX:
                    bg[IDX[c]] += 1
        ref = [r for _, r in read(d / "ref.fasta")]
        fam = np.zeros((20, 20))
        for col in zip(*ref):
            res = [IDX[c] for c in col if c in IDX]          # upper case only
            for i in range(len(res)):
                for j in range(i):
                    fam[res[i], res[j]] += .5
                    fam[res[j], res[i]] += .5
        counts += fam * 2.0 / len(ref)     # a column of n rows carries about n-1 independent pairs
    return counts, bg / bg.sum()


def fit(dev, skip=(), shrink=2000.0):
    counts, bg = collect(dev, skip)
    marg = counts.sum(1) + 200 * bg
    p = marg / marg.sum()
    prior, w = fit_prior(counts, p, covariates())
    q = (counts + shrink * prior) / (counts.sum() + shrink)
    q = (q + q.T) / 2
    return q, q.sum(1), prior, w, counts


if __name__ == "__main__":
    q, p, prior, w, counts = fit(sys.argv[1], set(sys.argv[3:]))
    with open(sys.argv[2], "w") as fh:
        for row in q:
            fh.write(" ".join("%.6f" % v for v in row) + "\n")
        bg = collect(sys.argv[1], set(sys.argv[3:]))[1]
        fh.write(" ".join("%.6f" % v for v in bg) + "\n")       # composition of whole sequences
