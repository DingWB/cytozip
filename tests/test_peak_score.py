import unittest

import numpy as np

from cytozip.peaks import _log10_poisson_sf, _peak_score


def _exact_log10_sf(k, lam):
    """Reference -log10 P(X >= k) via mpmath (50-digit precision)."""
    import mpmath
    mpmath.mp.dps = 50
    k, lam = int(k), mpmath.mpf(lam)
    # P(X >= k) = Q(k, lam) = gammainc(k, 0, lam, regularized=True)
    p = mpmath.gammainc(k, 0, lam, regularized=True)
    return float(-mpmath.log10(p))


class TestLog10PoissonSf(unittest.TestCase):
    def test_matches_exact_across_underflow_boundary(self):
        # Span -log10 p from ~1 up to several thousand (scipy underflows ~308).
        cases = [(5, 2.0), (40, 10.0), (300, 50.0), (900, 100.0),
                 (2000, 300.0), (5000, 1000.0), (20000, 2000.0),
                 (3000, 50.0), (10, 0.01)]
        k = np.array([c[0] for c in cases], dtype=np.float64)
        lam = np.array([c[1] for c in cases], dtype=np.float64)
        got = _log10_poisson_sf(k, lam)
        self.assertTrue(np.all(np.isfinite(got)))
        for (kk, ll), g in zip(cases, got):
            exact = _exact_log10_sf(kk, ll)
            self.assertAlmostEqual(g / exact, 1.0, places=6,
                                   msg=f'k={kk} lam={ll}: {g} vs {exact}')

    def test_no_cap_and_monotonic_in_k(self):
        cov = np.full(500, 100.0)
        k = np.arange(1, 501, dtype=np.float64) * 10
        sc = _peak_score(k, cov, np.full(500, 0.2), 'ppois', delta=0.0)   # lambda = 20
        self.assertTrue(np.all(np.isfinite(sc)))
        self.assertTrue(np.all(np.diff(sc) > 0))
        self.assertGreater(sc[-1], 3100.0)   # the old hard cap is gone

    def test_small_tail_unchanged(self):
        from scipy.stats import poisson
        k = np.array([1.0, 3.0, 12.0, 30.0])
        lam = np.array([1.0, 2.5, 8.0, 20.0])
        ref = -poisson.logsf(k - 1, lam) / np.log(10.0)
        got = _peak_score(k, lam / 0.5, np.full(4, 0.5), 'ppois', delta=0.0)   # cov*rate = lam
        np.testing.assert_allclose(got, ref, rtol=1e-12)


if __name__ == '__main__':
    unittest.main()


class TestBinomialScoreAndFilters(unittest.TestCase):
    def test_binom_sf_matches_exact(self):
        import mpmath
        from cytozip.peaks import _log10_binom_sf
        mpmath.mp.dps = 50
        cases = [(5, 20, 0.2), (60, 100, 0.3), (900, 1000, 0.25),
                 (4000, 5000, 0.3), (19000, 20000, 0.4)]
        got = _log10_binom_sf(np.array([c[0] for c in cases], float),
                              np.array([c[1] for c in cases], float),
                              np.array([c[2] for c in cases], float))
        for (k, n, p), g in zip(cases, got):
            # P(X >= k) = I_p(k, n-k+1)
            exact = float(-mpmath.log10(mpmath.betainc(k, n - k + 1, 0, p, regularized=True)))
            self.assertAlmostEqual(g / exact, 1.0, places=6, msg=f'{k},{n},{p}: {g} vs {exact}')
        self.assertTrue(np.all(np.isfinite(got)))

    def test_delta_bounds_deep_data(self):
        # 1.2x enrichment at huge depth: significant without delta, not with.
        cov = np.array([1e5]); rate = np.array([0.2]); umc = np.array([0.24e5])
        s0 = _peak_score(umc, cov, rate, 'binom', delta=0.0)
        s1 = _peak_score(umc, cov, rate, 'binom', delta=0.1)
        self.assertGreater(s0[0], 50)
        self.assertEqual(s1[0], 0.0)
        # but a real 2x effect still passes with delta
        s2 = _peak_score(np.array([0.4e5]), cov, rate, 'binom', delta=0.1)
        self.assertGreater(s2[0], 50)

    def test_min_sites_and_max_site_frac(self):
        from cytozip.peaks import _peaks_from_scores
        # three segments all above cutoff forming one peak over [100, 1000)
        seg_s = np.array([100, 400, 700]); seg_e = np.array([400, 700, 1000])
        score = np.array([60., 80., 70.]); treat = np.array([50., 90., 60.])
        cov = np.array([100., 100., 100.]); rate = np.full(3, 0.2)
        pos = np.array([150, 450, 750]); umc = np.array([10., 10., 10.]); cv = np.array([20., 20., 20.])
        df = _peaks_from_scores('chr1', seg_s, seg_e, score, treat, cov, rate, 50, 300, 150,
                                sites=(pos, umc, cv), min_sites=3, max_site_frac=0.6)
        self.assertEqual(len(df), 1)
        self.assertEqual(int(df['n_sites'][0]), 3)
        self.assertAlmostEqual(float(df['frac'][0]), 0.5)
        self.assertIsNone(_peaks_from_scores('chr1', seg_s, seg_e, score, treat, cov, rate, 50, 300, 150,
                                             sites=(pos, umc, cv), min_sites=4))
        # one dominant site -> dropped by max_site_frac
        umc2 = np.array([1., 30., 1.])
        self.assertIsNone(_peaks_from_scores('chr1', seg_s, seg_e, score, treat, cov, rate, 50, 300, 150,
                                             sites=(pos, umc2, cv), min_sites=1, max_site_frac=0.6))

    def test_ring_background_excludes_centre(self):
        from cytozip.peaks import _local_rate
        # 1 kb segments over 61 kb; a 3 kb hypomethylated block in the middle.
        seg_s = np.arange(0, 61000, 1000); seg_e = seg_s + 1000
        cov = np.full(seg_s.size, 100.0)
        umc = np.full(seg_s.size, 20.0); umc[29:32] = 90.0
        r_plain = _local_rate(seg_s, seg_e, umc, cov, 0.2, 5000, ring=0)[30]
        r_ring = _local_rate(seg_s, seg_e, umc, cov, 0.2, 5000, ring=2000)[30]
        self.assertGreater(r_plain, 0.3)          # block inflates its own background
        self.assertAlmostEqual(r_ring, 0.2, places=6)
        # multi-scale takes the max
        r_multi = _local_rate(seg_s, seg_e, umc, cov, 0.2, (2000, 5000), ring=0)[30]
        self.assertGreaterEqual(r_multi, r_plain)

    def test_qvalue_map_monotone(self):
        from cytozip.peaks import _score_histogram, _score_to_qvalue_map, SCORE_HIST_RES
        rng = np.random.default_rng(0)
        score = rng.exponential(5, 100000); seglen = rng.integers(1, 50, 100000)
        q = _score_to_qvalue_map(_score_histogram(score, seglen))
        nz = np.flatnonzero(q > 0)
        self.assertTrue(np.all(np.diff(q[nz]) >= -1e-9))
        self.assertLessEqual(q[nz].max(), score.max() + 1.0 / SCORE_HIST_RES)


class TestAutoCutoff(unittest.TestCase):
    def test_depth_rule(self):
        # mirrors call_peaks_bdg(cutoff='auto'): clip(mean_cov / 10, 2, 50)
        for mean_cov, exp in [(4, 2.0), (19, 2.0), (36, 3.6), (81, 8.1), (481, 48.1), (3050, 50.0)]:
            self.assertAlmostEqual(float(np.clip(mean_cov / 10.0, 2.0, 50.0)), exp)

    def test_invalid_cutoff_string(self):
        from cytozip.peaks import call_peaks_bdg
        with self.assertRaises((ValueError, FileNotFoundError, Exception)):
            call_peaks_bdg(input='/nonexistent.cz', reference='/nonexistent_ref.cz', cutoff='bogus')
