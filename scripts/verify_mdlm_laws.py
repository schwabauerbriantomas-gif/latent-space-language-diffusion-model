"""Numeric cross-check of the two laws proved in Lean (lean-verify/mdlm_laws/MdlmLaws.lean) — exact arithmetic (Fraction).

Law A (posterior_indep): with mask-only corruption q(x_t|x_0) = Π_i [α·1{x_t^i=x_0^i} + (1-α)·1{x_t^i=M}],
    the posterior p(x_0|x_t) does not depend on α. Checked exhaustively on A={0,1}, n=3: all 27 corrupted sequences
    x 8 clean sequences x 3 values of α, for 20 random data distributions p.
Law B (expected_weight / second_moment): discrete-time ELBO estimator, k ~ U{1..T}, mask prob k/T, weight T/k:
    E[w] = 1 exactly, E[w²] = H_T exactly, H_{2T} ≥ H_T + 1/2; plus the continuous-time integrals (floats).
Run: python scripts/verify_mdlm_laws.py
"""
import itertools, math, random
from fractions import Fraction as F

def q_kernel(alpha, x0, xt):                      # xt: tuple with None = masked
    p = F(1)
    for a, m in zip(x0, xt):
        p *= (1 - alpha) if m is None else (alpha if m == a else F(0))
    return p

def posterior(p, xt, alpha):
    w = {x0: p[x0] * q_kernel(alpha, x0, xt) for x0 in p}
    z = sum(w.values())
    return None if z == 0 else {x0: v / z for x0, v in w.items()}

A = (0, 1); n = 3
cleans = list(itertools.product(A, repeat=n))
corrupts = list(itertools.product((None,) + A, repeat=n))
rng = random.Random(0)
alphas = (F(1, 10), F(1, 2), F(9, 10))
checked = same = skipped = 0
for trial in range(20):
    p = {x0: F(rng.randint(0, 9)) for x0 in cleans}
    if sum(p.values()) == 0:
        continue
    z = sum(p.values()); p = {x0: v / z for x0, v in p.items()}
    for xt in corrupts:
        posts = [posterior(p, xt, a) for a in alphas]
        if posts[0] is None:
            skipped += 1; continue
        for i in range(1, len(alphas)):
            checked += 1
            same += posts[0] == posts[i]
        # factorization lemma: q = α^|S| (1-α)^(n-|S|) · agree
        for x0 in cleans:
            S = sum(m is not None for m in xt)
            agree = all(m is None or m == a for a, m in zip(x0, xt))
            for a in alphas:
                assert q_kernel(a, x0, xt) == a ** S * (1 - a) ** (n - S) * (1 if agree else 0)
print(f"Law A: posterior comparisons across α: {checked}, identical: {same}, zero-evidence observations skipped: {skipped}")

def harmonic(T):
    return sum(F(1, k) for k in range(1, T + 1))
for T in (1, 2, 5, 10, 100, 1000):
    ew = sum(F(1, T) * F(T, k) * F(k, T) for k in range(1, T + 1))
    e2 = sum(F(1, T) * F(T, k) ** 2 * F(k, T) for k in range(1, T + 1))
    assert ew == 1 and e2 == harmonic(T) and harmonic(T) + F(1, 2) <= harmonic(2 * T)
    print(f"Law B T={T:>5}: E[w]={ew} (exact 1)  E[w²]=H_T={float(e2):.4f}  Var=H_T-1={float(e2 - 1):.4f}  H_2T-H_T={float(harmonic(2*T) - harmonic(T)):.4f} ≥ 0.5")
print("continuous time (floats): E[w]=∫_ε^1 (1/t)·t dt = 1-ε ; E[w²]=∫_ε^1 (1/t²)·t dt = -ln ε")
for eps in (1e-1, 1e-2, 1e-3, 1e-6):
    print(f"   ε={eps:g}: E[w]={1 - eps:.6f}  E[w²]={-math.log(eps):.2f}")
