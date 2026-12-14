"""Train SIGN on SST, optionally eliminate Fourier groups and continue Phase II."""
import copy
import json

from model import utils
from utils_file import arg_parser, data_loader, logger, phase_two, primary_mask, term_selection
from utils_file.forward_pass_and_eval import forecast


def main():
    args = arg_parser.parse_args()
    before = None
    if args.before_checkpoint:
        before = data_loader.load_file(args.before_checkpoint)
        phase_two.configure_before(args, before)
    elif args.seed is None:
        args.seed = 5
    arg_parser.seed_all(args.seed)
    full, mean, std = data_loader.load_sst(args.root, args.num_atoms)
    train = copy.copy(full)
    train.x = full.x[:, :data_loader.TRAIN].clone()
    args.output.mkdir(parents=True, exist_ok=False)
    logger.record_run(args, mean, std)
    print(f"seed={args.seed} output={args.output} device={args.device}", flush=True)

    if before is None:
        args.T_max_k = utils.generate_season(
            args, train.x[:, :, 0].numpy(), train.t[:data_loader.TRAIN].numpy(), max_k=args.k_num)
        masks = primary_mask.generate_primary_mask(args, copy.copy(train))
        before = phase_two.fit(args, train, masks, "before", args.epochs, args.before_decay_epochs)

    final = before
    if args.select_terms:
        result = term_selection.select(args, train, before)
        (args.output / "selection.json").write_text(json.dumps(result, indent=2, allow_nan=False))
        print(f"cycles/year={result['selected_cycles_per_year']} delta={result['delta']:.8f} "
              f"ratio={result['ratio']}", flush=True)
        if args.selection_only:
            return
        selected = result["selected"]
        state, f_mask, c_mask = term_selection.project(args, before, selected)
        args.T_max_k = args.T_max_k[selected]
        args.k_num = len(selected)
        arg_parser.seed_all(args.seed)
        final = phase_two.fit(args, train, (f_mask, c_mask), "after",
                              args.refine_epochs, args.refine_decay_epochs, state)

    forecast(args, full, final, mean, std)


if __name__ == "__main__":
    main()
