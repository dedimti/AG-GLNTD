"""
test_smoke.py -- checks the implementation runs and that the structural claims of
the paper hold. Uses synthetic data, so it needs no downloads.

    python test_smoke.py
"""
import sys

import numpy as np
from numpy.linalg import eigvalsh, norm
from sklearn.preprocessing import normalize

from ag_glntd import DTYPE, ag_glntd, anchor_full, evalB

FAILURES = []


def check(label, ok, detail=""):
    print(f"  {'PASS' if ok else 'FAIL'}  {label}" + (f"  {detail}" if detail else ""))
    if not ok:
        FAILURES.append(label)


def make_views(k=6, per=60, n_views=3, dim=40, noise=0.45, seed=0):
    rng = np.random.default_rng(seed)
    labels = np.repeat(np.arange(k), per)
    views = []
    for _ in range(n_views):
        centres = rng.random((k, dim)).astype(DTYPE) * 3
        X = np.abs(np.vstack([centres[y] + noise * rng.standard_normal(dim).astype(DTYPE)
                              for y in labels]))
        views.append(normalize(X, axis=0).astype(DTYPE))
    return views, labels


def main():
    views, labels = make_views()
    k = len(np.unique(labels))

    print("\n[1] the model runs and recovers structure")
    B = ag_glntd(views, k, m=100, beta=1.0, gamma=10.0, seed=100)
    acc, nmi, _ = evalB(B, labels, k, 100)
    check("shape of B is (n, k)", B.shape == (len(labels), k), f"{B.shape}")
    check("B is non-negative", (B >= 0).all())
    check("B is finite", np.isfinite(B).all())
    check("clustering beats chance", acc > 1.5 / k, f"ACC={acc:.3f}")

    print("\n[2] the centred-Gram operator is negative semi-definite (Section 3.2)")
    for m in (50, 100, 200):
        Z = anchor_full(views, m, seed=0).astype(np.float64)
        n = Z.shape[0]
        cs = Z.sum(0, keepdims=True)
        Mt = (cs.T @ cs) / n - (Z.T @ Z)
        ev = eigvalsh((Mt + Mt.T) / 2)
        check(f"m={m}: max eigenvalue <= 0", ev.max() < 1e-5, f"{ev.max():+.2e}")

    print("\n[3] total-scatter identity: -Tr(H' M~ H) = ||B||^2 - n||b_bar||^2")
    Z = anchor_full(views, 100, seed=0).astype(np.float64)
    n = Z.shape[0]
    cs = Z.sum(0, keepdims=True)
    Mt = (cs.T @ cs) / n - (Z.T @ Z)
    rng = np.random.default_rng(1)
    for t in range(3):
        H = np.abs(rng.standard_normal((100, k))) + 0.1
        Bm = Z @ H
        lhs = -np.trace(H.T @ Mt @ H)
        rhs = norm(Bm) ** 2 - n * norm(Bm.mean(0)) ** 2
        check(f"trial {t + 1}", abs(lhs - rhs) / abs(rhs) < 1e-6,
              f"rel. error {abs(lhs - rhs) / abs(rhs):.2e}")

    print("\n[4] removing orthogonality collapses the partition (Table 7)")
    B_no_orth = ag_glntd(views, k, 100, 1.0, 10.0, seed=100, use_orth=False)
    acc_no, nmi_no, _ = evalB(B_no_orth, labels, k, 100)
    check("NMI collapses to ~0", nmi_no < 0.05, f"NMI={nmi_no:.4f}")
    check("ACC falls to about 1/k", acc_no < 2.0 / k, f"ACC={acc_no:.4f}")

    print("\n[5] damping restores monotone descent at large beta (Section 4.9)")
    from ag_glntd import EPS, nndsvd

    def violations(beta, eta, iters=150):
        Zl = anchor_full(views, 100, 0).astype(np.float64)
        nl = Zl.shape[0]
        csl = Zl.sum(0, keepdims=True)
        Mtl = (csl.T @ csl) / nl - (Zl.T @ Zl)
        Mp, Mn = np.maximum(Mtl, 0), np.maximum(-Mtl, 0)
        ZtZ = Zl.T @ Zl
        H = nndsvd(ZtZ, k, 0).astype(np.float64)
        Xt = [v.T.copy().astype(np.float64) for v in views]
        U = [nndsvd(Xt[i] @ (Zl @ H), k, 0).astype(np.float64) for i in range(len(Xt))]
        V = len(Xt)

        def J(H, U):
            Bj = Zl @ H
            rec = sum(norm(Xt[i] - U[i] @ Bj.T) ** 2 for i in range(V)) / V
            return rec + beta * np.trace(H.T @ Mtl @ H) + 10.0 * norm(H.T @ H - np.eye(k)) ** 2

        js = [J(H, U)]
        for _ in range(iters):
            Bj = Zl @ H
            BtB = Bj.T @ Bj
            for i in range(V):
                U[i] = (1 - eta) * U[i] + eta * (U[i] * ((Xt[i] @ Bj) / (U[i] @ BtB + EPS)))
            num = np.zeros_like(H)
            den = np.zeros_like(H)
            for i in range(V):
                num += Zl.T @ (Xt[i].T @ U[i]) / V
                den += ZtZ @ H @ (U[i].T @ U[i]) / V
            num += beta * (Mn @ H) + 2 * 10.0 * H
            den += beta * (Mp @ H) + 2 * 10.0 * (H @ (H.T @ H))
            H = np.maximum((1 - eta) * H + eta * (H * (num / (den + EPS))), 0)
            js.append(J(H, U))
        js = np.array(js)
        rel = np.diff(js) / (np.abs(js[:-1]) + 1e-12)
        return int((rel > 1e-9).sum())

    v_plain_small = violations(1.0, 1.0)
    v_plain_large = violations(10.0, 1.0)
    v_damp_large = violations(10.0, 0.5)
    check("plain update is monotone at beta=1", v_plain_small == 0, f"{v_plain_small}/150")
    check("plain update breaks at beta=10", v_plain_large > 10, f"{v_plain_large}/150")
    check("damped update holds at beta=10", v_damp_large == 0, f"{v_damp_large}/150")

    print("\n" + "=" * 62)
    if FAILURES:
        print(f"{len(FAILURES)} check(s) failed:")
        for f in FAILURES:
            print("  -", f)
        return 1
    print("all checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
