"""SI VII.D.2. Grouped backward elimination on the training derivatives."""
import math

import torch

from model import utils
from utils_file.data_loader import TRAIN

ACTIVE = 1e-4


def weights_and_masks(checkpoint, kind):
    """Return paired weights, effective masks and active support on CPU."""
    state = checkpoint["model_state_dict"]
    key, = [k for k in state if k.endswith(f"GSICell.w{kind}_2")]
    weights = state[key].reshape(2, -1)
    mask = checkpoint[f"{kind}_mask"].flatten()
    if weights.size(1) != len(mask) or not torch.isfinite(weights).all() or not torch.isfinite(mask).all():
        raise ValueError(f"Invalid {kind} weights or masks")
    active = ((weights[0] - weights[1]) * mask).abs() > ACTIVE
    return weights, mask, active


def library(args, checkpoint):
    periods = args.T_max_k
    params = (args.poly_p, args.poly_n, "cpu", args.activate)
    n_state = len(utils.fun_lib(None, *params, names=True))
    n_edge = len(utils.coupled_fun_lib(None, None, *params, names=True))
    n_time = len(utils.t_fun_lib(torch.empty(0), periods, "cpu", names=True))
    _, _, f = weights_and_masks(checkpoint, "f")
    _, _, c = weights_and_masks(checkpoint, "c")
    if len(f) != n_state + n_time or len(c) != n_edge:
        raise ValueError("Before checkpoint and basis dimensions disagree")
    # The time library ends in K sine columns followed by K cosine columns.
    start = len(f) - 2 * len(periods)
    groups = {}
    for k, period in enumerate(periods.tolist()):
        pair = (start + k, start + k + len(periods))
        active = [i for i in pair if f[i]]
        if active and math.isfinite(period):
            groups[k] = active
    # DC is not a seasonal frequency. Its constant contribution, if active,
    # belongs to the fixed support and is folded into the intercept on projection.
    return n_state, start, f, c, groups


@torch.no_grad()
def statistics(args, batch, n_state, f, c):
    """Accumulate [Theta,Y]'[Theta,Y] without a node x time x basis tensor."""
    x = batch.x[:, :TRAIN, 0].detach().cpu().double()
    t = batch.t.flatten()[:TRAIN].cpu().double()
    dt = t[1] - t[0]
    if dt <= 0 or not torch.allclose(t.diff(), dt.expand(TRAIN - 1), atol=2e-6):
        raise ValueError("Expected equally spaced training observations")
    src, dst = batch.edge_index.cpu()
    params = (args.poly_p, args.poly_n, "cpu", args.activate)
    times = utils.t_fun_lib(t[:-1], args.T_max_k.double(), "cpu", mask=f[n_state:])
    degree = torch.bincount(dst, minlength=len(x)).clamp_min(1)[:, None]
    # Columns are active state terms, coupling terms, Y, then active time terms.
    split = int(f[:n_state].sum() + c.sum()) + 1
    width = split + times.size(1)
    gram = torch.zeros(width, width, dtype=torch.float64)
    for i, row in enumerate(times):
        xi = x[:, i:i+1]
        state = utils.fun_lib(xi, *params, mask=f[:n_state])
        edge = utils.coupled_fun_lib(xi[dst], xi[src], *params, mask=c)
        coupled = x.new_zeros((len(x), edge.size(1))).index_add_(0, dst, edge)
        if args.agg == "mean":
            coupled /= degree
        y = (x[:, i+1:i+2] - xi) / dt
        block = torch.cat((state, coupled, y), dim=1)
        gram[:split, :split] += block.T @ block
        # Time features are shared by every node at this step.
        gram[:split, split:] += torch.outer(block.sum(0), row)
    gram[split:, :split] = gram[:split, split:].T
    gram[split:, split:] = len(x) * (times.T @ times)
    time_columns = dict(zip(f[n_state:].nonzero().flatten().add(n_state).tolist(),
                            range(split, width)))
    return gram, split - 1, time_columns


def eliminate(gram, target, groups):
    """Refit each remaining support via a scaled Gram pseudoinverse."""
    if gram[target, target] <= 0 or not torch.isfinite(gram).all():
        raise ValueError("Non-finite basis or zero derivative energy")
    scale = gram.diag().clamp_min(torch.finfo(gram.dtype).tiny).sqrt()
    corr = gram / scale[:, None] / scale[None, :]
    variable = {j for cols in groups.values() for j in cols}
    fixed = sorted(set(range(len(gram))) - variable - {target})

    def error(keys):
        cols = fixed + [j for k in keys for j in groups[k]]
        if not cols:
            return 1.0
        vals, vecs = torch.linalg.eigh(corr[cols][:, cols])
        keep = vals > max(1., vals[-1].item()) * 1e-11
        proj = vecs[:, keep].T @ corr[cols, target]
        return max(0., 1. - (proj.square() / vals[keep]).sum().item())

    retained = sorted(groups)
    current = error(retained)
    path = []
    while retained:
        trials = [(error([j for j in retained if j != k]), k) for k in retained]
        next_error, removed = min(trials, key=lambda item: (max(0., item[0] - current), item[1]))
        path.append(dict(groups=len(retained), retained=retained.copy(), removed=removed,
                         error=current, next_error=next_error, delta=max(0., next_error - current)))
        retained.remove(removed)
        current = next_error
    return path


def choose_count(path):
    """Optional heuristic. Compare each marginal cost to the largest earlier one.

    Exclude 1 -> 0, which removes all seasonality. Retain one group if there
    is no positive jump and two if exactly two candidates are available.
    """
    if len(path) <= 2:
        return len(path)
    peak = path[0]["delta"]
    jump, count = 0., 1
    for row in path[1:-1]:
        increase = row["delta"] - peak
        if increase > jump:
            jump, count = increase, row["groups"]
        peak = max(peak, row["delta"])
    return count


def select(args, batch, checkpoint):
    n_state, start, f, c, active = library(args, checkpoint)
    if not active or (not args.auto_groups and not 1 <= args.keep_groups <= len(active)):
        raise ValueError(f"Requested {args.keep_groups} groups, found {len(active)} active finite frequencies")
    gram, target, columns = statistics(args, batch, n_state, f, c)
    groups = {k: [columns[i] for i in indices] for k, indices in active.items()}
    path = eliminate(gram, target, groups)
    count = choose_count(path) if args.auto_groups else args.keep_groups
    choice = path[-count]
    previous = [row["delta"] for row in path if row["groups"] > count]
    selected = choice["retained"]
    year = float(batch.t.flatten()[1] - batch.t.flatten()[0]) * 12
    return dict(seed=args.seed, training_states=TRAIN, threshold=ACTIVE,
                keep_groups=count, auto_groups=args.auto_groups,
                active_fourier_terms=sum(map(len, active.values())),
                fixed_terms=int(f[:start].sum() + c.sum()),
                cycles_per_year=[year / float(p) for p in args.T_max_k],
                selected=selected, selected_cycles_per_year=[year / float(args.T_max_k[k]) for k in selected],
                delta=choice["delta"], ratio=choice["delta"] / max(previous) if any(previous) else None,
                path=path)


@torch.no_grad()
def project(args, checkpoint, selected):
    """Transfer retained SIGN parameters. No regression estimates enter Phase II."""
    _, start, _, _, _ = library(args, checkpoint)
    k = len(args.T_max_k)
    fw, fm, fa = weights_and_masks(checkpoint, "f")
    cw, cm, ca = weights_and_masks(checkpoint, "c")
    idx = list(range(start)) + [start + offset + i for offset in (0, k) for i in selected]
    weights = fw[:, idx].clone()
    mask = fm[idx] * fa[idx]
    for j in range(start, len(idx)):
        if not fa[idx[j]]:
            # Restore a missing quadrature with zero initial coefficient.
            weights[:, j] = weights[:, j].mean()
            mask[j] = 1.
    for i in torch.isinf(args.T_max_k).nonzero().flatten().tolist():
        j = start + k + i
        if fa[j]:
            dc = (fw[0, j] - fw[1, j]) * fm[j]
            intercept = (weights[0, 0] - weights[1, 0]) * mask[0]
            weights[0, 0], weights[1, 0], mask[0] = intercept + dc, 0., 1.
    state = {"module.GSICell.wf_2": weights.reshape(-1, 1),
             "module.GSICell.wc_2": cw.clone().reshape(-1, 1)}
    return state, mask[:, None], (cm * ca)[:, None]
