"""Small float64 checks of the whitening decomposition used in experiments."""
import unittest
import torch


def factors(w, c, rank):
    l = torch.linalg.cholesky(c)
    u, s, v = torch.linalg.svd(w @ l, full_matrices=False)
    return (u[:, :rank] * s[:rank]) @ torch.linalg.solve_triangular(
        l.T, v[:rank].T, upper=True
    ).T


class WhiteningMath(unittest.TestCase):
    def setUp(self):
        g = torch.Generator().manual_seed(2026)
        self.x = torch.randn(37, 8, generator=g, dtype=torch.float64)
        self.w = torch.randn(6, 8, generator=g, dtype=torch.float64)
        self.c = self.x.T @ self.x / len(self.x)

    def test_full_rank_reconstructs_weight(self):
        torch.testing.assert_close(factors(self.w, self.c, 6), self.w)

    def test_weighted_error_matches_output_error(self):
        e = self.w - factors(self.w, self.c, 3)
        output_error = (self.x @ e.T).square().sum() / len(self.x)
        weighted_error = torch.trace(e @ self.c @ e.T)
        torch.testing.assert_close(output_error, weighted_error)

    def test_diagonal_whitening_equals_rms_scaling(self):
        c = torch.diag(self.c.diag())
        scale = c.diag().sqrt()
        u, s, v = torch.linalg.svd(self.w * scale, full_matrices=False)
        rms = (u[:, :3] * s[:3]) @ (v[:3] / scale)
        torch.testing.assert_close(factors(self.w, c, 3), rms)

    def test_whitened_error_equals_discarded_singular_energy(self):
        l = torch.linalg.cholesky(self.c)
        s = torch.linalg.svdvals(self.w @ l)
        err = ((self.w - factors(self.w, self.c, 3)) @ l).square().sum()
        torch.testing.assert_close(err, s[3:].square().sum())


if __name__ == '__main__':
    unittest.main()
