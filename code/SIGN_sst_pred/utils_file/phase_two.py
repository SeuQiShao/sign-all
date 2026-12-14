"""Shared trajectory optimization for SIGN (Before) and SIGN (After)."""
import copy
import math

import torch
from torch.nn import functional as F
from torch.optim.lr_scheduler import StepLR

from model import model_loader
from utils_file.data_loader import load_file


def configure_before(args, checkpoint):
    """Restore the basis and seed without importing old paths or GPU settings."""
    required = {"model_state_dict", "periods", "f_mask", "c_mask", "args"}
    if not required.issubset(checkpoint):
        raise ValueError("Expected a complete Before checkpoint with periods and masks")
    if checkpoint.get("model") == "after":
        raise ValueError("Expected SIGN (Before), received SIGN (After)")
    cfg = checkpoint["args"]
    if args.seed is not None and args.seed != cfg["seed"]:
        raise ValueError("Seed does not match the Before checkpoint")
    for key in ("poly_p", "poly_n", "activate", "agg", "seed", "num_atoms"):
        setattr(args, key, cfg[key])
    if (cfg.get("decoder") != "DGSI" or cfg.get("UseEdgeAttr") or
            args.agg not in ("sum", "mean") or not cfg.get("t_basis", True)):
        raise ValueError("Expected a DGSI SST model with Fourier terms and unweighted edges")
    args.T_max_k = torch.as_tensor(checkpoint["periods"], dtype=torch.float32).flatten()
    args.k_num = len(args.T_max_k)


def checkpoint_data(args, decoder, optimizer, scheduler, masks, model, stage, epoch, mse):
    config = {k: getattr(args, k) for k in (
        "seed", "num_atoms", "decoder", "poly_p", "poly_n", "activate", "agg",
        "teacher", "time_stamp", "t_basis", "k_num", "UseEdgeAttr", "lr", "lr_decay", "gamma")}
    return dict(model=model, stage=stage, epoch=epoch, best_train_mse=mse,
                model_state_dict=decoder.state_dict(), optimizer_state_dict=optimizer.state_dict(),
                scheduler_state_dict=scheduler.state_dict() if scheduler else None,
                f_mask=masks[0].cpu(), c_mask=masks[1].cpu(), periods=args.T_max_k.cpu(),
                args=config)


def fit(args, batch, masks, model, epochs, decay_epochs, initial_state=None):
    # Projection changes the basis. Begin a new Adam run, then restore its
    # best weights, masks AND moments at the boundary between the two stages.
    _, decoder, optimizer, _ = model_loader.load_model(args)
    if initial_state is not None:
        decoder.load_state_dict(initial_state)
    batch = copy.copy(batch).to(args.device)
    target = batch.x[:, 1:, :1]
    t = batch.t[:batch.x.size(1)]
    stage1 = args.output / f"{model}_stage1.pt"
    final = args.output / f"{model}.pt"

    def rollout(eff):
        pred, wc, wf = decoder(t, batch, f_mask=eff[0], c_mask=eff[1])
        return F.mse_loss(pred, target), (wf.detach(), wc.detach())

    def log(line):
        print(line, flush=True)
        with (args.output / "train.log").open("a", encoding="utf-8") as stream:
            print(line, file=stream)

    if initial_state is not None:
        decoder.eval()
        with torch.no_grad():
            initial = rollout([m.to(args.device) for m in masks])[0].item()
        log(f"{model} projected_mse={initial:.10g}")

    def stage(base, count, path, scheduler=None, best=math.inf):
        stage_name = "decay" if scheduler else "constant"
        base = [m.to(args.device) for m in base]
        soft = [torch.ones_like(m) for m in base]
        if scheduler:
            torch.save(checkpoint_data(args, decoder, optimizer, scheduler, base,
                                       model, stage_name, 0, best), path)
        for epoch in range(1, count + 1):
            decoder.train()
            eff = [m * s for m, s in zip(base, soft)]
            optimizer.zero_grad(set_to_none=True)
            loss, coefficients = rollout(eff)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"{model} {stage_name} epoch {epoch} has nonfinite loss")
            loss.backward()
            optimizer.step()
            decoder.eval()
            with torch.no_grad():
                mse = rollout(eff)[0].item()
            if not math.isfinite(mse):
                raise FloatingPointError(f"{model} {stage_name} epoch {epoch} has nonfinite MSE")
            if scheduler:
                scheduler.step()
            if mse < best:
                best = mse
                torch.save(checkpoint_data(args, decoder, optimizer, scheduler, eff,
                                           model, stage_name, epoch, best), path)
            for scale, coef in zip(soft, coefficients):
                small = coef.abs() < max(.015 * coef.abs().max().item(), .005)
                scale[small] *= .9
            if epoch == 1 or epoch % 25 == 0 or epoch == count:
                log(f"{model} {stage_name} epoch={epoch} mse={mse:.10g} best={best:.10g} "
                      f"next_lr={optimizer.param_groups[0]['lr']:.8g}")
        return load_file(path)

    best = stage(masks, epochs, stage1 if decay_epochs else final)
    if not decay_epochs:
        return best
    decoder.load_state_dict(best["model_state_dict"])
    optimizer.load_state_dict(best["optimizer_state_dict"])
    for state in optimizer.state.values():
        if torch.is_tensor(state.get("step")):
            state["step"] = state["step"].cpu()
    scheduler = StepLR(optimizer, step_size=args.lr_decay, gamma=args.gamma)
    return stage((best["f_mask"], best["c_mask"]), decay_epochs, final,
                 scheduler, best["best_train_mse"])
