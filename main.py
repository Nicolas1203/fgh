import json
import argparse
import wandb
from trainer import train


def main():
    args = setup_parser().parse_args()
    param = load_json(args.config)
    args = vars(args)  # Converting argparse Namespace to a dict.
    args.update(param)  # Add parameters from json

    if args['sweep'] and args["wandb_mode"] == "disabled":
        args["wandb_mode"] = "online"

    if args['sweep']:
        wandb.init(project=args["wandb_project"], mode=args["wandb_mode"])
        for key in wandb.config.keys():
            args[key] = wandb.config[key]
        wandb.config.update(args, allow_val_change=True)
    else:
        wandb.init(
            project=args["wandb_project"],
            config=args,
            mode=args["wandb_mode"],
        )
    
    train(args)


def load_json(setting_path):
    with open(setting_path) as data_file:
        param = json.load(data_file)
    return param


def setup_parser():
    parser = argparse.ArgumentParser(
        description="Run online continual-learning experiments with fine-grained hypergradients."
    )
    parser.add_argument('--config', type=str, default='./exps/coda_prompt_online.json',
                        help='Json file of settings.')
    parser.add_argument('--buffer2', action='store_true', default=False)
    parser.add_argument('--dist-type', default="p1")
    parser.add_argument('--sweep', action='store_true', default=False,
                        help='Enable wandb sweep.')
    parser.add_argument('--optimizer', default='adam', help='Optim to use.')
    parser.add_argument('--no_freeze', action='store_true', default=False)
    parser.add_argument(
        '--wandb-project',
        default='offline-to-online-fgh',
        help='Weights & Biases project name.'
    )
    parser.add_argument(
        '--wandb-mode',
        default='disabled',
        choices=['online', 'offline', 'disabled'],
        help='Weights & Biases mode. Disabled by default for reproducible local runs.'
    )
    return parser


if __name__ == '__main__':
    main()
