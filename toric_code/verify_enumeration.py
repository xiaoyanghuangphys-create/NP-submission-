"""Check small toric-code estimators by direct summation over all 4x4 Ising spins."""

import numpy as np

import estimate_connected_x_by_distance as high
import estimate_connected_x_by_distance_low_T as low
import estimate_toric_code_success_exact as decoder


def main():
    L, p, count, seed = 4, 0.12, 4, 1
    beta = 0.5 * np.log((1 - p) / p)
    ids = np.arange(2 ** (L * L), dtype=np.uint32)[:, None]
    bits = ((ids >> np.arange(L * L, dtype=np.uint32)) & 1).astype(np.int8)
    spins = (1 - 2 * bits).reshape(-1, L, L)
    bonds = np.stack([spins * np.roll(spins, -1, axis=k) for k in (2, 1)], axis=1)
    tree = decoder.ExactRbimLogZ(L)
    rng = np.random.default_rng(seed)
    reference = []
    for i in range(count):
        errors = rng.random((2, L, L)) < p
        signed = bonds * (1 - 2 * errors.astype(np.int8))
        score = signed.sum(axis=(1, 2, 3))

        def z(flips=()):
            change = sum(signed[:, a, r, c] for a, r, c in flips)
            return np.exp(beta * (score - 2 * change)).sum()

        # Independent twist calculation for the four homology classes.
        x = [(1, 0, j) for j in range(L)]
        y = [(0, j, 0) for j in range(L)]
        sectors = np.array([z(), z(x), z(y), z(x + y)])
        logs = decoder.sector_log_zs(tree, *errors, p, beta, i)
        got = [logs[s] for s in ("00", "10", "01", "11")]
        np.testing.assert_allclose(got, np.log(sectors), atol=1e-10, rtol=0)
        np.testing.assert_allclose(decoder.success_probability_from_log_zs(logs),
                                   sectors.max() / sectors.sum(), atol=1e-10, rtol=0)

        e = [(0, -1, 0)]
        f = [[(0, -1, d)] for d in (1, 2)]
        loop = [(1, -1, j) for j in range(L)]
        defects = [e, *f, *(e + s for s in f), loop, loop[:L // 2]]
        reference.append(np.sqrt([z(s) / sectors[0] for s in defects]))

    ref = np.array(reference)
    corr = ref[:, 3:5].mean(axis=0) - ref[:, 0].mean() * ref[:, 1:3].mean(axis=0)
    for method in (high, low):
        # The low-temperature row-Schur pivot can be singular on this small torus.
        # Use the full-matrix low-temperature contraction for the independent check.
        options = {"row_schur_failure_mode": "raise", "use_reference": True, "max_resamples": 0} if method is low else {}
        samples = method.estimate_samples(L, p, count, 12, seed, 0, verbose=False, **options)
        d, xe, xf, xx, gamma, log_gamma, half, log_half, _ = samples
        np.testing.assert_array_equal(d, [1, 2])
        got = np.column_stack((xe, xf, xx, gamma, half))
        np.testing.assert_allclose(got, ref, atol=1e-10, rtol=1e-10)
        np.testing.assert_allclose([log_gamma, log_half], np.log(ref[:, -2:].T),
                                   atol=1e-10, rtol=1e-10)
        rows = method.summarize(*samples[:-1])
        np.testing.assert_allclose([row["connected"] for row in rows], corr,
                                   atol=1e-10, rtol=1e-10)
        label = "Direct low-T" if method is low else "High-T row-Schur"
        print(f"{label} max absolute ratio error = {np.abs(got - ref).max():.3e}")
    print("PASS: high-T row-Schur, direct low-T and four-sector decoding agree with enumeration.")


if __name__ == "__main__":
    main()
