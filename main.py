"""MagnifAI: train the conditional flow-matching (CFM) model or sample from it.

Training (writes <exp>/logs/<doc>/checkpoint_<step>.pth every training.snapshot_freq iterations):
    python main.py --config magnifai.yml --data_dir /path/to/data --doc magnifai --ni
Sampling (100 samples per test image, written to <exp>/image_samples/<image_folder>/):
    python main.py --sample --config magnifai.yml --data_dir /path/to/data --doc magnifai --ni -i samples_iter40000
    python main.py --sample ... --ckpt /path/to/magnifai_cfm_ema_iter40000.pt   (released EMA weights)
    python main.py --sample ... --start 0 --end 500                             (test images 0-499 only)

Command-line structure and logging follow DDIM (github.com/ermongroup/ddim, MIT License; see THIRD_PARTY_NOTICES.md).
"""
import argparse
import copy
import logging
import os
import shutil
import sys
import traceback

import numpy as np
import torch
import torch.utils.tensorboard as tb
import yaml

from runners.si_runner import SiTRunner


def parse_args_and_config():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)

    parser.add_argument('--config', type=str, required=True, help='Config file (path, or name inside configs/)')
    parser.add_argument('--data_dir', type=str, default=None,
                        help='Folder with crop400x.npy (HC) and crop100x_128.npy (HT); overrides data.path in the config')
    parser.add_argument('--seed', type=int, default=123457, help='Random seed')
    parser.add_argument('--exp', type=str, default='exps', help='Path for saving running related data.')
    parser.add_argument('--doc', type=str, required=True, help='A string for documentation purpose. '
                                                               'Will be the name of the log folder.')
    parser.add_argument('--comment', type=str, default='', help='A string for experiment comment')
    parser.add_argument('--verbose', type=str, default='info', help='Verbose level: info | debug | warning | critical')
    parser.add_argument('--sample', action='store_true', help='Whether to produce samples from the model')
    parser.add_argument('--ckpt', type=str, default=None,
                        help='Sampling only: weights file (EMA state dict or full checkpoint) instead of '
                             '<exp>/logs/<doc>/checkpoint_<sampling.ckpt_id>.pth')
    parser.add_argument('--start', type=int, default=None,
                        help='Sampling only: first test image (0-based); overrides sampling.control_id_start')
    parser.add_argument('--end', type=int, default=None,
                        help='Sampling only: end of the test-image range (exclusive); overrides sampling.control_id_end')
    parser.add_argument('--resume_training', action='store_true', help='Whether to resume training')
    parser.add_argument('-i', '--image_folder', type=str, default='images', help="The folder/file name of samples")
    parser.add_argument('--ni', action='store_true', help="No interaction (no prompts; for batch runs)")

    args = parser.parse_args()
    args.log_path = os.path.join(args.exp, 'logs', args.doc)

    # parse config file
    config_path = args.config if os.path.exists(args.config) else os.path.join('configs', args.config)
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    new_config = dict2namespace(config)
    if args.data_dir is not None:
        new_config.data.path = args.data_dir
    if not getattr(new_config.data, 'path', None):
        parser.error('no data folder: pass --data_dir or set data.path in the config')
    if args.start is not None:
        new_config.sampling.control_id_start = args.start
    if args.end is not None:
        new_config.sampling.control_id_end = args.end

    tb_path = os.path.join(args.exp, 'tensorboard', args.doc)

    if not args.sample:
        if not args.resume_training:
            if os.path.exists(args.log_path):
                overwrite = False
                if args.ni:
                    overwrite = True
                else:
                    response = input("Folder already exists. Overwrite? (Y/N)")
                    if response.upper() == 'Y':
                        overwrite = True

                if overwrite:
                    shutil.rmtree(args.log_path)
                    if os.path.exists(tb_path):
                        shutil.rmtree(tb_path)
                    os.makedirs(args.log_path)
                else:
                    print("Folder exists. Program halted.")
                    sys.exit(0)
            else:
                os.makedirs(args.log_path)

            with open(os.path.join(args.log_path, 'config.yml'), 'w') as f:
                yaml.dump(config, f, default_flow_style=False)

        new_config.tb_logger = tb.SummaryWriter(log_dir=tb_path)
        # setup logger
        level = getattr(logging, args.verbose.upper(), None)
        if not isinstance(level, int):
            raise ValueError('level {} not supported'.format(args.verbose))

        handler1 = logging.StreamHandler()
        handler2 = logging.FileHandler(os.path.join(args.log_path, 'stdout.txt'))
        formatter = logging.Formatter('%(levelname)s - %(filename)s - %(asctime)s - %(message)s')
        handler1.setFormatter(formatter)
        handler2.setFormatter(formatter)
        logger = logging.getLogger()
        logger.addHandler(handler1)
        logger.addHandler(handler2)
        logger.setLevel(level)

    else:
        level = getattr(logging, args.verbose.upper(), None)
        if not isinstance(level, int):
            raise ValueError('level {} not supported'.format(args.verbose))

        handler1 = logging.StreamHandler()
        formatter = logging.Formatter('%(levelname)s - %(filename)s - %(asctime)s - %(message)s')
        handler1.setFormatter(formatter)
        logger = logging.getLogger()
        logger.addHandler(handler1)
        logger.setLevel(level)

        # existing files are kept, so runs over different test-image ranges (--start/--end) can share one folder;
        # the files of test images that are sampled again are replaced
        args.image_folder = os.path.join(args.exp, 'image_samples', args.image_folder)
        os.makedirs(args.image_folder, exist_ok=True)

    # add device
    device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
    logging.info("Using device: {}".format(device))
    new_config.device = device

    # set random seed
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    torch.backends.cudnn.benchmark = True

    return args, new_config


def dict2namespace(config):
    namespace = argparse.Namespace()
    for key, value in config.items():
        if isinstance(value, dict):
            new_value = dict2namespace(value)
        else:
            new_value = value
        setattr(namespace, key, new_value)
    return namespace


def main():
    args, config = parse_args_and_config()
    logging.info("Writing log file to {}".format(args.log_path))
    logging.info("Exp instance id = {}".format(os.getpid()))
    logging.info("Exp comment = {}".format(args.comment))
    logging.info("Config = {}".format(args.config))
    print(">" * 80)
    config_dict = copy.copy(vars(config))
    if not args.sample:
        del config_dict['tb_logger']
    print(yaml.dump(config_dict, default_flow_style=False))
    print("<" * 80)

    try:
        runner = SiTRunner(args, config)
        if args.sample:
            runner.sample()
        else:
            runner.train()
    except Exception:
        logging.error(traceback.format_exc())
        return 1

    return 0


if __name__ == '__main__':
    sys.exit(main())
