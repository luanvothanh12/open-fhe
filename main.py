"""
CKKS Weekly Report — Experiments 1–4
"""

import logging
import platform
import time
from datetime import datetime
from pathlib import Path

import numpy as np
from openfhe import (
    CCParamsCKKSRNS,
    GenCryptoContext,
    PKESchemeFeature,
    ScalingTechnique,
    SecurityLevel,
)

LOG_DIR = Path("logs")
LOG_DIR.mkdir(exist_ok=True)
LOG_PATH = LOG_DIR / f"ckks_experiments_{datetime.now():%Y%m%d_%H%M%S}.log"

logging.basicConfig(
    level=logging.INFO,
    format="%(message)s",                   # no timestamp prefix; keep output clean
    handlers=[
        logging.FileHandler(LOG_PATH, mode="w"),
        logging.StreamHandler(),
    ],
)
log = logging.info


def log_environment() -> None:
    """Write machine / software metadata so the log is self-describing."""
    import openfhe
    log("# " + "=" * 70)
    log(f"# CKKS experiments log")
    log(f"# timestamp   : {datetime.now().isoformat(timespec='seconds')}")
    log(f"# platform    : {platform.platform()}")
    log(f"# machine     : {platform.machine()} / {platform.processor() or 'unknown CPU'}")
    log(f"# python      : {platform.python_version()}")
    log(f"# openfhe     : {getattr(openfhe, '__version__', '1.5.1')}")
    log(f"# log file    : {LOG_PATH}")
    log("# " + "=" * 70)
    log("")


# CKKS context parameters — fixed for all four experiments
MULT_DEPTH = 5          # max sequential multiplications we can perform
SCALE_MOD_SIZE = 50     # bits of the scaling factor Δ ≈ 2^50 (precision)
FIRST_MOD_SIZE = 60     # bits of the top-of-chain modulus q_L
BATCH_SIZE = 8          # number of slots we actually populate with data


def build_context():
    """Create and configure the CKKS CryptoContext.

    This also generates:
      - the secret/public key pair (needed for encrypt/decrypt)
      - the evaluation (relinearization) key (needed for EvalMult)
      - rotation keys for shifts [1, 2, 4] (needed for the log-depth
        tree-sum used in Experiments 2 and 3)

    Context setup is a one-off cost: once we have the keys, we can do
    as many homomorphic operations as we want (up to the depth budget).
    """
    params = CCParamsCKKSRNS()
    params.SetMultiplicativeDepth(MULT_DEPTH)
    params.SetScalingModSize(SCALE_MOD_SIZE)
    params.SetFirstModSize(FIRST_MOD_SIZE)
    params.SetBatchSize(BATCH_SIZE)
    params.SetSecurityLevel(SecurityLevel.HEStd_128_classic)
    # FLEXIBLEAUTO tells OpenFHE to auto-manage rescaling after each
    # multiplication. The alternative (FIXEDMANUAL) would require us to
    # call Rescale() by hand after every EvalMult.
    params.SetScalingTechnique(ScalingTechnique.FLEXIBLEAUTO)

    cc = GenCryptoContext(params)
    # Enable the feature sets we need. PKE = public-key encrypt/decrypt;
    # LEVELEDSHE = homomorphic arithmetic on ciphertexts; ADVANCEDSHE
    # unlocks EvalPoly and other higher-level helpers.
    cc.Enable(PKESchemeFeature.PKE)
    cc.Enable(PKESchemeFeature.LEVELEDSHE)
    cc.Enable(PKESchemeFeature.ADVANCEDSHE)

    # ----- key generation, with per-step timing -----
    t0 = time.perf_counter()
    keys = cc.KeyGen()
    t_keygen = (time.perf_counter() - t0) * 1000

    t0 = time.perf_counter()
    # Relinearization key: lets EvalMult squash the 3-part tensor-product
    # ciphertext back down to the standard 2-part form.
    cc.EvalMultKeyGen(keys.secretKey)
    # Rotation keys: one per shift amount. We only need powers of two
    # (1, 2, 4) because the tree-sum over BATCH_SIZE=8 slots reduces
    # in log2(8) = 3 stages.
    cc.EvalRotateKeyGen(keys.secretKey, [1, 2, 4])
    t_evalkeys = (time.perf_counter() - t0) * 1000

    log(f"[ctx] ring dimension N       = {cc.GetRingDimension()}")
    log(f"[ctx] num available slots    = {cc.GetRingDimension() // 2}")
    log(f"[ctx] multiplicative depth   = {MULT_DEPTH}")
    log(f"[ctx] scaling mod size (Δ)   = 2^{SCALE_MOD_SIZE}")
    log(f"[ctx] first mod size (q_L)   = 2^{FIRST_MOD_SIZE}")
    log(f"[ctx] KeyGen                 = {t_keygen:.1f} ms")
    log(f"[ctx] EvalMult+RotateKeyGen  = {t_evalkeys:.1f} ms")
    log("")
    return cc, keys


def err_inf(actual, expected) -> float:
    """Element-wise infinity-norm error between two slot vectors.

    We truncate `actual` to `len(expected)` because CKKS ciphertexts
    always hold N/2 slots, most of which are zero (or contain leftover
    garbage from the encoding step) beyond our BATCH_SIZE.
    """
    a = np.array(actual[: len(expected)])
    e = np.array(expected)
    return float(np.max(np.abs(a - e)))


# Experiment 1 — encrypted vector addition and element-wise multiplication
def experiment_1(cc, keys) -> None:
    """Benchmark Add and Mult.

      * EvalAdd is polynomial-coefficient addition of two ciphertexts.
        Cost is O(N) adds; no noise growth; level stays the same.
      * EvalMult (under FLEXIBLEAUTO) is tensor → relinearize → rescale
        fused into one call. The relinearization key-switch is by far
        the dominant cost. Consumes one level.
    """
    log("=" * 60)
    log("Experiment 1: vector addition + element-wise multiplication")
    log("=" * 60)

    # Two small test vectors. BATCH_SIZE = 8 means only the first 8 slots
    # carry meaningful data; the remaining 8184 slots are zero-padded.
    x = [1.1, 2.2, 3.3, 4.4, 5.5, 6.6, 7.7, 8.8]
    y = [0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0]

    # Encode: vector → plaintext polynomial (no encryption yet).
    # The encoder scales by Δ and applies the inverse canonical embedding.
    ptx = cc.MakeCKKSPackedPlaintext(x)
    pty = cc.MakeCKKSPackedPlaintext(y)

    # Encrypt under the public key. This adds randomness (noise) so that
    # decryption recovers m + e_noise ≈ m/Δ. Fresh ciphertexts sit at the
    # top of the modulus chain (level 0 under OpenFHE's numbering, which
    # counts levels consumed rather than levels remaining).
    t0 = time.perf_counter()
    cx = cc.Encrypt(keys.publicKey, ptx)
    cy = cc.Encrypt(keys.publicKey, pty)
    t_enc = (time.perf_counter() - t0) * 1000 / 2   # per-ciphertext average

    # -- Addition --
    # Homomorphic add: (c0 + c0', c1 + c1').
    t0 = time.perf_counter()
    cadd = cc.EvalAdd(cx, cy)
    t_add = (time.perf_counter() - t0) * 1000

    # -- Multiplication --
    # This does three things:
    #   1. Tensor product: produces a 3-element ciphertext (d0, d1, d2).
    #   2. Relinearization: uses the evaluation key to collapse (d0,d1,d2)
    #      back to standard (c0, c1) form. This is a key-switch, which is
    #      the dominant cost component.
    #   3. Rescale: divide by one prime p in the modulus chain to cancel
    #      the scale-factor squaring (Δ² → Δ). This is what consumes a
    #      level of the depth budget.
    t0 = time.perf_counter()
    cmul = cc.EvalMult(cx, cy)
    t_mul = (time.perf_counter() - t0) * 1000

    # Decrypt: compute c0 + c1·s (mod q), then decode by the inverse
    # embedding and divide by the current scale.
    t0 = time.perf_counter()
    pt_add = cc.Decrypt(cadd, keys.secretKey)
    t_dec = (time.perf_counter() - t0) * 1000
    pt_mul = cc.Decrypt(cmul, keys.secretKey)

    # Truncate the decoded plaintext to BATCH_SIZE slots for clean printing.
    pt_add.SetLength(len(x))
    pt_mul.SetLength(len(x))
    got_add = pt_add.GetRealPackedValue()
    got_mul = pt_mul.GetRealPackedValue()

    # Plaintext reference for error computation.
    exp_add = [a + b for a, b in zip(x, y)]
    exp_mul = [a * b for a, b in zip(x, y)]

    log(f"encrypt (per ct)             = {t_enc:.2f} ms")
    log(f"EvalAdd                      = {t_add:.3f} ms")
    log(f"EvalMult (+relin +rescale)   = {t_mul:.2f} ms")
    log(f"decrypt                      = {t_dec:.2f} ms")
    log(f"err_inf add                  = {err_inf(got_add, exp_add):.2e}")
    log(f"err_inf mult                 = {err_inf(got_mul, exp_mul):.2e}")
    log(f"level of cx                  = {cx.GetLevel()}")
    log(f"level of cadd                = {cadd.GetLevel()}  (add does not consume a level)")
    log(f"level of cmul                = {cmul.GetLevel()}  (mult consumes one level)")
    log("")
    return cx, cy


# Experiment 2 — encrypted dot product
def experiment_2(cc, keys, cx, cy) -> None:
    """Compute <x, y> = Σ xᵢ·yᵢ entirely on ciphertexts.

    Strategy: element-wise multiply first, giving a ciphertext whose
    slots hold [x₀y₀, x₁y₁, …, x₇y₇]. Then collapse all 8 slots into
    slot 0 using a log-depth "rotate-and-add" tree:

        step 0:  [p0, p1, p2, p3, p4, p5, p6, p7]
        step 1 (rotate by 1 + add):
                 [p0+p1, p1+p2, …]           ← slot 0 = p0+p1
        step 2 (rotate by 2 + add):
                 [p0+p1+p2+p3, …]            ← slot 0 = sum of 4
        step 3 (rotate by 4 + add):
                 [Σ all pᵢ, …]               ← slot 0 = total sum

    After log₂(n) rotations every slot holds the full dot product.

    Cost budget: 1 × EvalMult + 3 × EvalRotate. Rotations are the same
    cost class as multiplications (both are dominated by key-switching).
    Rotations do NOT consume a level — only the one multiplication does.
    """
    log("=" * 60)
    log("Experiment 2: encrypted dot product")
    log("=" * 60)

    t0 = time.perf_counter()
    # Element-wise multiplication: slot i of cprod holds xᵢ · yᵢ.
    cprod = cc.EvalMult(cx, cy)

    # Tree-sum: after log₂(BATCH_SIZE) rotations, slot 0 holds Σ xᵢ·yᵢ.
    # Rotating by a power of 2 and adding gives us a doubling reduction.
    cacc = cprod
    rot_times = []
    for shift in [1, 2, 4]:
        ts = time.perf_counter()
        # EvalRotate applies the Galois automorphism X → X^(5^shift),
        # then key-switches back to the original secret key so we can
        # keep computing on the result.
        crot = cc.EvalRotate(cacc, shift)
        cacc = cc.EvalAdd(cacc, crot)
        rot_times.append((time.perf_counter() - ts) * 1000)
    t_dot = (time.perf_counter() - t0) * 1000

    # Decrypt — slot 0 now holds the full dot product, other slots hold
    # partial sums (we don't care about them here).
    pt_dot = cc.Decrypt(cacc, keys.secretKey)
    pt_dot.SetLength(1)
    got_dot = pt_dot.GetRealPackedValue()[0]

    # Plaintext reference
    x = [1.1, 2.2, 3.3, 4.4, 5.5, 6.6, 7.7, 8.8]
    y = [0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0]
    exp_dot = float(np.dot(x, y))

    log(f"full dot product             = {t_dot:.2f} ms")
    log(f"  per rotation (avg)         = {np.mean(rot_times):.2f} ms")
    log(f"got                          = {got_dot:.6f}")
    log(f"expected                     = {exp_dot:.6f}")
    log(f"err_abs                      = {abs(got_dot - exp_dot):.2e}")
    log(f"level of result              = {cacc.GetLevel()}  (1 mult only, rotations don't cost a level)")
    log("")


# Experiment 3 — pure slot summation via rotations (no multiplication)
def experiment_3(cc, keys, cx) -> None:
    """Sum all slots of an encrypted vector into slot 0.

    This is the same rotate-and-add tree as Experiment 2, but without
    the element-wise multiplication that preceded it. It is a reusable
    primitive: any CKKS algorithm that needs a reduction (sum, mean,
    dot product, squared-norm) uses this pattern.

    Cost: log₂(n) rotations + log₂(n) trivial additions. For n = 8
    slots, that's 3 rotations. For full N/2 = 8192 slots it would be
    log₂(8192) = 13 rotations — still efficient.
    """
    log("=" * 60)
    log("Experiment 3: slot summation via log2(n) rotations")
    log("=" * 60)

    t0 = time.perf_counter()
    csum = cx
    for shift in [1, 2, 4]:                 # log2(8) = 3 rotations
        crot = cc.EvalRotate(csum, shift)
        csum = cc.EvalAdd(csum, crot)
    t_sum = (time.perf_counter() - t0) * 1000

    pt_sum = cc.Decrypt(csum, keys.secretKey)
    pt_sum.SetLength(1)
    got_sum = pt_sum.GetRealPackedValue()[0]

    x = [1.1, 2.2, 3.3, 4.4, 5.5, 6.6, 7.7, 8.8]
    exp_sum = float(sum(x))

    log(f"slot-sum (3 rot + 3 add)     = {t_sum:.2f} ms")
    log(f"got                          = {got_sum:.6f}")
    log(f"expected                     = {exp_sum:.6f}")
    log(f"err_abs                      = {abs(got_sum - exp_sum):.2e}")
    log("")


# Experiment 4 — low-degree polynomial evaluation
def experiment_4(cc, keys) -> None:
    """Evaluate f(x) = 0.5 + 0.2x - 0.1x² + 0.05x³ on an encrypted vector.

    Two implementations compared:

    (a) Horner's method: ((c3·x + c2)·x + c1)·x + c0
        This is the textbook minimal-operation form. It uses 3
        sequential multiplications (one scalar·ct, two ct·ct) and 3
        additions. Multiplicative depth = 3.

    (b) cc.EvalPoly(ct, coeffs): library routine that uses the
        Paterson–Stockmeyer algorithm internally. For a degree-d
        polynomial it uses roughly O(√d) ciphertext multiplications
        via a baby-step/giant-step decomposition, at the cost of some
        setup overhead. At degree 3 the setup barely pays off; the
        advantage grows with d.

    Why this matters for privacy-preserving ML:
    non-polynomial activations (ReLU, sigmoid) cannot be evaluated in
    CKKS directly. We approximate them with polynomials, so polynomial
    evaluation cost is a lower bound on activation cost in encrypted NNs.
    """
    log("=" * 60)
    log("Experiment 4: polynomial evaluation of degree 3")
    log("=" * 60)

    coeffs = [0.5, 0.2, -0.1, 0.05]        # coefficients in increasing degree
    xs = [0.1, 0.3, 0.5, 0.7, 0.9, 1.1, 1.3, 1.5]
    pt_xs = cc.MakeCKKSPackedPlaintext(xs)
    c_xs = cc.Encrypt(keys.publicKey, pt_xs)

    # (a) manual Horner's method
    # Each step is annotated with the running polynomial being computed.
    t0 = time.perf_counter()
    acc = cc.EvalMult(c_xs, coeffs[3])         # acc = c3·x                  (depth 1; scalar mult)
    acc = cc.EvalAdd(acc, coeffs[2])            # acc = c3·x + c2
    acc = cc.EvalMult(acc, c_xs)                # acc = (c3·x + c2)·x        (depth 2; ct·ct)
    acc = cc.EvalAdd(acc, coeffs[1])            # acc += c1
    acc = cc.EvalMult(acc, c_xs)                # acc *= x                    (depth 3; ct·ct)
    acc = cc.EvalAdd(acc, coeffs[0])            # acc += c0
    t_horner = (time.perf_counter() - t0) * 1000

    pt_res = cc.Decrypt(acc, keys.secretKey)
    pt_res.SetLength(len(xs))
    got_poly = pt_res.GetRealPackedValue()
    # Plaintext reference. np.polyval takes highest-degree-first,
    # so we reverse the coefficient list.
    exp_poly = [np.polyval(coeffs[::-1], v) for v in xs]

    log(f"Horner eval (deg 3)          = {t_horner:.2f} ms")
    log(f"level of result              = {acc.GetLevel()} / {MULT_DEPTH} budget")
    log(f"err_inf                      = {err_inf(got_poly, exp_poly):.2e}")
    log(f"sample got[0..3]             = {[f'{v:.6f}' for v in got_poly[:4]]}")
    log(f"sample exp[0..3]             = {[f'{v:.6f}' for v in exp_poly[:4]]}")

    # (b) library EvalPoly (Paterson–Stockmeyer)
    t0 = time.perf_counter()
    c_poly = cc.EvalPoly(c_xs, coeffs)
    t_evalpoly = (time.perf_counter() - t0) * 1000

    pt_res2 = cc.Decrypt(c_poly, keys.secretKey)
    pt_res2.SetLength(len(xs))
    got_poly2 = pt_res2.GetRealPackedValue()

    log(f"EvalPoly (library)           = {t_evalpoly:.2f} ms")
    log(f"level after EvalPoly         = {c_poly.GetLevel()}")
    log(f"err_inf                      = {err_inf(got_poly2, exp_poly):.2e}")
    log("")


def main() -> None:
    log_environment()
    cc, keys = build_context()
    cx, cy = experiment_1(cc, keys)
    # experiment_2(cc, keys, cx, cy)
    # experiment_3(cc, keys, cx)
    # experiment_4(cc, keys)


if __name__ == "__main__":
    main()
