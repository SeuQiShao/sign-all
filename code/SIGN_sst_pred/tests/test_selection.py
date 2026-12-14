"""Run from SIGN_sst_pred with python -m unittest discover -s tests."""
import unittest
from types import SimpleNamespace

import torch

from utils_file import term_selection as selection


def fixture():
    args = SimpleNamespace(poly_p=4, poly_n=2, activate=False, agg="sum", seed=5,
                           T_max_k=torch.tensor([float("inf"), 2.4, 1.2, .6]),
                           keep_groups=2, auto_groups=False)
    # Nine state terms and five powers of t precede the sine and cosine blocks.
    f = torch.zeros(22)
    f[[0, 7, 10, 15, 16, 17, 19, 21]] = torch.arange(1., 9.) / 10
    c = torch.zeros(25)
    c[1] = -.2
    state = {"module.GSICell.wf_2": torch.arange(44.).view(-1, 1),
             "module.GSICell.wc_2": torch.arange(50.).view(-1, 1)}
    return args, dict(model_state_dict=state, f_mask=f[:, None], c_mask=c[:, None])


class TestSelection(unittest.TestCase):
    def test_refits_match_direct_least_squares(self):
        g = torch.Generator().manual_seed(20)
        x = torch.randn(80, 6, generator=g, dtype=torch.float64)
        x[:, 2] += x[:, 0] * 3
        y = x[:, 0] + 2*x[:, 2] - x[:, 5] + .01*x[:, 3]
        design = torch.cat([x, y[:, None]], dim=1)
        groups = {1: [1, 2], 2: [3, 4], 3: [5]}
        path = selection.eliminate(design.T @ design, 6, groups)
        for row in path:
            trials = []
            for k in groups:
                cols = [0] + [i for j in groups if j != k for i in groups[j]]
                a = x[:, cols]
                residual = a @ torch.linalg.lstsq(a, y).solution - y
                trials.append(((residual @ residual / (y @ y)).item(), k))
            error, removed = min(trials)
            self.assertEqual(removed, row["removed"])
            self.assertAlmostEqual(error, row["next_error"], places=10)
            del groups[removed]

    def test_projection_preserves_weights_and_masks(self):
        args, ck = fixture()
        state, f, c = selection.project(args, ck, [2, 3])
        old = ck["model_state_dict"]["module.GSICell.wf_2"].view(2, -1)
        new = state["module.GSICell.wf_2"].view(2, -1)
        for i, j in [(0, 0), (7, 7), (10, 10), (14, 16), (15, 17), (17, 21)]:
            self.assertTrue(torch.equal(new[:, i], old[:, j]))
            self.assertEqual(f[i], ck["f_mask"][j])
        self.assertEqual(new[0, 16], new[1, 16])
        self.assertEqual(f[16], 1.)
        self.assertTrue(torch.equal(c, ck["c_mask"]))
        self.assertTrue(torch.equal(state["module.GSICell.wc_2"], ck["model_state_dict"]["module.GSICell.wc_2"]))

    def test_no_holdout_leakage(self):
        args, ck = fixture()
        t = torch.arange(120) * .1
        y = torch.sin(2 * torch.pi * t / 1.2) + torch.cos(2 * torch.pi * t / .6)
        x = torch.cat([torch.zeros(1), y[:-1].cumsum(0)]) * .1
        batch = SimpleNamespace(t=t, x=x.view(1, -1, 1).repeat(2, 1, 1),
                                edge_index=torch.tensor([[0, 1], [1, 0]]))
        first = selection.select(args, batch, ck)
        self.assertEqual(first["selected"], [2, 3])
        batch.x[:, 96:] = float("nan")
        self.assertEqual(first, selection.select(args, batch, ck))
        args.keep_groups = 4
        with self.assertRaises(ValueError):
            selection.select(args, batch, ck)

    def test_auto_groups(self):
        path = [dict(groups=5-i, delta=v) for i, v in enumerate([.01, .02, .14, .15, .5])]
        self.assertEqual(selection.choose_count(path), 3)
