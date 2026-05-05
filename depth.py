"""
What happens if the circuit is deeper than the configured multiplicative depth.
"""
import numpy as np
from openfhe import (
    CCParamsCKKSRNS, GenCryptoContext, PKESchemeFeature,
    ScalingTechnique, SecurityLevel,
)

# Deliberately small depth budget
for depth_budget in [3, 5]:
    print(f"\n--- depth budget = {depth_budget} ---")
    params = CCParamsCKKSRNS()
    params.SetMultiplicativeDepth(depth_budget)
    params.SetScalingModSize(50)
    params.SetFirstModSize(60)
    params.SetBatchSize(8)
    params.SetSecurityLevel(SecurityLevel.HEStd_128_classic)
    params.SetScalingTechnique(ScalingTechnique.FLEXIBLEAUTO)
    cc = GenCryptoContext(params)
    cc.Enable(PKESchemeFeature.PKE)
    cc.Enable(PKESchemeFeature.LEVELEDSHE)
    cc.Enable(PKESchemeFeature.ADVANCEDSHE)
    keys = cc.KeyGen()
    cc.EvalMultKeyGen(keys.secretKey)

    x = [0.5] * 8
    c = cc.Encrypt(keys.publicKey, cc.MakeCKKSPackedPlaintext(x))

    # repeatedly square: each square doubles the "degree", consumes one level
    cur = c
    for i in range(1, depth_budget + 3):
        try:
            cur = cc.EvalMult(cur, cur)
            pt = cc.Decrypt(cur, keys.secretKey)
            pt.SetLength(1)
            got = pt.GetRealPackedValue()[0]
            expected = 0.5 ** (2 ** i)
            err = abs(got - expected) if expected > 1e-300 else abs(got)
            print(f"  squaring #{i}  level={cur.GetLevel()}  got={got:.6g}  exp={expected:.6g}  err={err:.2e}")
        except Exception as e:
            print(f"  squaring #{i}  EXCEPTION: {type(e).__name__}: {str(e)[:120]}")
            break
