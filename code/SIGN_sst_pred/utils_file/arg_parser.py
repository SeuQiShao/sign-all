import argparse
import torch
import datetime
from pathlib import Path
import random
import numpy as np


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1] / "SIGN_data/enso_71987")
    parser.add_argument("--output", type=Path, help="New directory for this run")
    parser.add_argument("--before-checkpoint", type=Path, help="Load a trusted full SIGN (Before) checkpoint")
    parser.add_argument("--before-decay-epochs", type=int, default=200, help="Set to 0 for the original single stage")
    parser.add_argument("--select-terms", action="store_true", help="Select Fourier groups and continue Phase II")
    parser.add_argument("--selection-only", action="store_true", help="Stop after writing the elimination path")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--keep-groups", type=int, default=2, help="Groups to retain on the fitted path (SI Table S25)")
    group.add_argument("--auto-groups", action="store_true", help="Explore a data-dependent stopping point")
    parser.add_argument("--refine-epochs", type=int, default=500)
    parser.add_argument("--refine-decay-epochs", type=int, default=200)
    parser.add_argument("--no-save", dest="save", action="store_false", help="Skip prediction CSV files")
    parser.add_argument("--seed", type=int, default=None, help="Random seed.")
    parser.add_argument(
        "--GPU_to_use", type=int, default=None, help="GPU to use for training"
    )


    parser.add_argument(
        "--poly_p", type=int, default=4, help="Polynomial of Library."
    )
    parser.add_argument(
        "--poly_n", type=int, default=2, help="Neg_Polynomial of Library."
    )
    parser.add_argument(
        "--activate", type=str, default=False, help="activation of Library."
    )

    parser.add_argument(
        "--t_basis", type=str, default=True, help="time of Library."
    )

    parser.add_argument(
        "--k_num", "--k-num", type=int, default=40, help="Fourier basis number."
    )
    parser.add_argument(
        "--five_points", type=bool, default=False, help="estimate diffs with five points."
    )

    parser.add_argument("--teacher", type=int, default=120, help="add teacher every t.")


    parser.add_argument(
        "--epochs", type=int, default=500, help="Number of epochs to train."
    )
    parser.add_argument(
        "--batch_size", type=int, default=40, help="Number of samples per batch."
    )
    parser.add_argument("--lam_c", type=float, default=1, help="lambda of w_f, w_c.")
    parser.add_argument("--lam_f", type=float, default=1, help="lambda of w_f, w_c.")
    parser.add_argument("--lam_s", type=float, default=1, help="lambda of similarity.")
    parser.add_argument(
        "--lr", type=float, default=0.005, help="Initial learning rate."
    )
    parser.add_argument(
        "--lr_decay",
        type=int,
        default=20,
        help="After how epochs to decay LR by a factor of gamma.",
    )
    parser.add_argument("--gamma", type=float, default=0.9, help="LR decay factor.")

    parser.add_argument(
        "--lasso_neighbor_num",
        type=int,
        default=100,
        help='lasso_neighbor_num'
    )
    parser.add_argument(
        "--lasso_node_num",
        type=int,
        default=200,
        help='lasso_node_num'
    )

    parser.add_argument(
        "--num_workers", type=int, default=0, help="Number of Workers."
    )
    parser.add_argument('--network', type=str,
                    choices=['random', 'power_law', 'small_world','from_file'], default='small_world')
    parser.add_argument('--ode_model', type=str,
                    choices=['enso', 'fish'], default='enso')
    parser.add_argument('--time_stamp', '--time-stamp', type=int, default=120, help="number of timesteps.") # 120 1470 294
    parser.add_argument('--time_interval', type=float, default=0.01, help="number of sample interval.")
    parser.add_argument('--num_atoms', '--num-atoms', type=int, default=71987) #37700 1686 57813 71987
    parser.add_argument('--dims', type=int, default=1)
    parser.add_argument('--save', type=lambda x: x.lower() not in ('false', '0'), default=True)


    parser.add_argument(
        "--decoder",
        type=str,
        default='DGSI',
        help="Type of decoder model (DGSI, CGSI).",
    )
    parser.add_argument(
        "--adjoint",
        type=bool,
        default='False',
        help="Type of decoder model (DGSI, CGSI).",
    )

    parser.add_argument(
        "--agg",
        type=str,
        default='sum',
        help="agg function: sum/mean.",
    )

    parser.add_argument(
        "--UseEdgeAttr",
        type=bool,
        default=False,
        help='use edge A'
    )

    parser.add_argument(
        "--UseLasso",
        type=bool,
        default=True,
        help='use Lasso'
    )


    parser.add_argument(
        "--dont_use_encoder",
        action="store_true",

        help="If true, replace encoder with distribution to be estimated",
        default=True,
    )
    parser.add_argument(
        "--lr_z",
        type=float,
        default=0.1,
        help="Learning rate for distribution estimation.",
    )


    parser.add_argument(
        "--save_folder",
        type=str,
        default="logs",
        help="Where to save the trained model, leave empty to not save anything.",
    )
    parser.add_argument(
        "--expername",
        type=str,
        default="",
        help="If given, creates a symlinked directory by this name in logdir"
        "linked to the results file in save_folder"
        "(be careful, this can overwrite previous results)",
    )
    parser.add_argument(
        "--sym_save_folder",
        type=str,
        default="../logs",
        help="Name of directory where symlinked named experiment is created."
    )
    parser.add_argument(
        "--load_folder",
        type=str,
        default='',

        help="Where to load pre-trained model if finetuning/evaluating. "
        + "Leave empty to train from scratch",
    )


    parser.add_argument(
        "--no_validate", action="store_true", default=False, help="Do not validate results throughout training."
    )
    parser.add_argument(
        "--no_cuda", action="store_true", default=False, help="Disables CUDA training."
    )
    parser.add_argument("--var", type=float, default=1e-3, help="Output variance.")

    parser.add_argument(
        "--invariant",
        type=bool,
        default=True,
        help="Use invariant data.",
    )


    args = parser.parse_args()
    args.select_terms = args.select_terms or args.selection_only
    if args.epochs < 1 or args.refine_epochs < 1 or min(args.before_decay_epochs, args.refine_decay_epochs) < 0:
        parser.error("Use positive training epochs and nonnegative decay epochs")
    if args.lr_decay <= 0 or args.lr <= 0 or not 0 < args.gamma <= 1:
        parser.error("Use positive learning rate and decay interval, with gamma in (0, 1]")
    if args.keep_groups < 1 or not 1 <= args.k_num <= 49:
        parser.error("Expected keep-groups >= 1 and k-num in [1, 49]")
    if args.load_folder:
        parser.error("Use --before-checkpoint with weights, periods and masks. Bare decoder.pt lacks the masks.")
    if args.ode_model != "enso" or args.time_stamp != 120 or args.dims != 1 or args.decoder != "DGSI":
        parser.error("This trainer implements the single-variable, 120-month DGSI SST experiment")
    if args.UseEdgeAttr or args.teacher < 120 or args.agg not in ("sum", "mean"):
        parser.error("SST uses unweighted edges, sum/mean aggregation and a free rollout (teacher >= 120)")
    args.k = 0
    args.cuda = not args.no_cuda and torch.cuda.is_available()
    if args.cuda and args.GPU_to_use is not None:
        torch.cuda.set_device(args.GPU_to_use)
    args.device = torch.device("cuda" if args.cuda else "cpu")
    args.num_GPU = 1
    args.batch_size_multiGPU = args.batch_size
    args.output = args.output or Path(args.save_folder) / datetime.datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    return args


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
