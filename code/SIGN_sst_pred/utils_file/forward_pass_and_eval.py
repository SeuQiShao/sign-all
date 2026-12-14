"""Prediction from the best checkpoint, with no parameter updates."""
import copy

import numpy as np
import torch

from model import model_loader, utils
from utils_file.data_loader import TRAIN


@torch.no_grad()
def forecast(args, full, checkpoint, mean, std):
    _, decoder, _, _ = model_loader.load_model(args)
    decoder.load_state_dict(checkpoint["model_state_dict"])
    decoder.eval()
    full = full.to(args.device)
    masks = {name: checkpoint[name].to(args.device) for name in ("f_mask", "c_mask")}

    # Preserve the original 119-step normalized trajectory export.
    pred, wc, wf = decoder(full.t, full, **masks)
    equation = utils.functions(args, args.poly_p, args.poly_n, wf, wc, activate=args.activate)[0]
    # Start the held-out forecast at observation 95 on the original clock.
    window = copy.copy(full)
    window.x = full.x[:, TRAIN-1:].clone()
    window.t = full.t[TRAIN-1:]
    aligned, _, _ = decoder(window.t, window, **masks)
    if not torch.isfinite(aligned).all() or not torch.isfinite(pred).all():
        raise FloatingPointError("Nonfinite forecast")
    print(f"Forecast shape={tuple(aligned.shape)}\n{equation}", flush=True)
    (args.output / "result.log").write_text(equation + "\n", encoding="utf-8")
    if args.save:
        for name, values in (("true_enso_dim_0", full.x[:, 1:]), ("pred_enso_dim_0", pred),
                             ("forecast_24", aligned * std + mean)):
            np.savetxt(args.output / f"{name}.csv", values[:, :, 0].T.cpu().numpy(), delimiter=",")
        np.savetxt(args.output / "enso_xy.csv", full.xy.cpu().numpy(), delimiter=",")
    return aligned
