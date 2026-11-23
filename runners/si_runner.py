"""Training and sampling loops of the MagnifAI conditional flow-matching model.

Training: x_t = (1 - t) z + t x with z ~ N(0, I), t ~ U(0, 1); the velocity network b(x_t, t | y) is trained with
the MSE to x - z (losses/fm.py). The network input is concat(x_t, y) on channels (y = HT image). AdamW, EMA of the
weights, checkpoint every training.snapshot_freq iterations. Every 100 iterations the flow-matching loss of the EMA
model is logged on one batch of the held-out split (datasets.get_dataset; in the paper run this was the test split,
and the 40,000-iteration checkpoint was chosen with this loss, as stated in the Methods).

Sampling: for each held-out image, sampling.sample_size samples are drawn by integrating dx/dt = b(x, t | y) from
t = 0 to 1 (models.adaptive_sampler, SciPy RK45). Output per image k (1-based): samples_condition<k>_chpt<ckpt>.pth,
a float32 tensor (sample_size, 4, 128, 128), unclipped, and a PNG preview.
"""
import logging
import os
import time

import matplotlib
import numpy as np
import torch
import torch.nn.functional as F
import tqdm
from torch.utils.data import DataLoader

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

from datasets import get_dataset  # noqa: E402
from losses import get_optimizer  # noqa: E402
from losses.fm import flow_matching_loss  # noqa: E402
from misc.utils import evaluate_snapshot_sampling_error, plot_condition_target_samples, plot_log_loss  # noqa: E402
from models import adaptive_sampler  # noqa: E402
from models.ema import EMAHelper  # noqa: E402
from models.unet import UNetModel  # noqa: E402

__all__ = ['SiTRunner']


def get_model(config):
    if config.model.type != "ddpm":
        raise NotImplementedError(f"Model type {config.model.type} not implemented.")
    return UNetModel(config=config).to(config.device)


def pad_to_16(x, image_size):
    """The U-Net needs sizes divisible by 16; pad with -1 (no-op for 128 x 128 images)."""
    pad_size = (16 - image_size % 16) % 16
    if pad_size == 0:
        return x
    return F.pad(x, (pad_size // 2, pad_size - pad_size // 2, pad_size // 2, pad_size - pad_size // 2), value=-1)


def unpad_16(x, image_size):
    pad_size = (16 - image_size % 16) % 16
    if pad_size == 0:
        return x
    return x[:, :, pad_size // 2: - (pad_size - pad_size // 2), pad_size // 2: - (pad_size - pad_size // 2)]


def unwrap_state_dict(state_dict):
    """Parameter names without the "module." prefix that torch.nn.DataParallel adds (multi-GPU training)."""
    return {k.removeprefix("module."): v for k, v in state_dict.items()}


def load_velocity_weights(velocity, path, ema, ema_rate, device):
    """Weights for sampling: a full training checkpoint [model, optimizer, epoch, step, (ema)] with the EMA weights
    applied when ``ema`` is set, or a plain state dict (e.g. the released EMA weights). Checkpoints of multi-GPU
    training runs are accepted too."""
    states = torch.load(path, map_location=device, weights_only=False)
    if isinstance(states, (list, tuple)):
        velocity.load_state_dict(unwrap_state_dict(states[0]), strict=True)
        if ema:
            ema_helper = EMAHelper(mu=ema_rate)
            ema_helper.register(velocity)
            ema_helper.load_state_dict(states[-1])
            ema_helper.ema(velocity)
    else:
        velocity.load_state_dict(unwrap_state_dict(states), strict=True)
    return velocity


class SiTRunner():
    def __init__(self, args, config):
        self.args = args
        self.config = config
        self.loss_func = torch.nn.MSELoss(reduction='mean')

    def train(self):
        args, config = self.args, self.config
        args.log_sample_path = os.path.join(args.log_path, 'samples')
        os.makedirs(args.log_sample_path, exist_ok=True)

        dataset, test_dataset, val_dataset = get_dataset(args, config)
        dataloader = DataLoader(dataset, batch_size=config.training.batch_size, shuffle=True,
                                num_workers=config.data.num_workers)

        test_bs = min(config.training.batch_size, len(test_dataset))
        test_loader = DataLoader(test_dataset, batch_size=test_bs, shuffle=True,
                                 num_workers=config.data.num_workers, drop_last=True)
        test_iter = iter(test_loader)

        tb_logger = config.tb_logger

        velocity = get_model(config)
        if torch.cuda.device_count() > 1:
            print(f"Using {torch.cuda.device_count()} GPUs!")
            velocity = torch.nn.DataParallel(velocity)
        optimizer = get_optimizer(config, velocity.parameters())

        # one fixed held-out image, sampled at every snapshot to follow training
        control_X, control_Y = val_dataset.__getitem__(config.data.control_id)
        control_Y = control_Y.to(config.device)
        image_x = control_X.detach().cpu().numpy()
        for i in range(config.data.channels):
            plt.figure()
            im = plt.imshow(image_x[i, :, :], cmap='gray')
            plt.colorbar(im, fraction=0.046, pad=0.04)
            plt.axis('off')
            plt.tight_layout()
            plt.savefig(os.path.join(args.log_path, f'conditioning_image_ch{i}.png'), bbox_inches='tight',
                        pad_inches=0.1)
            plt.close()
        np.save(os.path.join(args.log_path, 'conditioning_image.npy'), control_X.detach().cpu().numpy())
        np.save(os.path.join(args.log_path, 'conditioning_label.npy'), control_Y.detach().cpu().numpy())

        start_epoch = 0
        step = 0

        if config.model.ema:
            ema_helper = EMAHelper(mu=config.model.ema_rate)
            ema_helper.register(velocity)

        if args.resume_training:
            states = torch.load(os.path.join(args.log_path, 'checkpoint.pth'), weights_only=False)
            velocity.load_state_dict(states[0])
            # Make sure we can resume with different eps
            states[1]['param_groups'][0]['eps'] = config.optim.eps
            optimizer.load_state_dict(states[1])
            start_epoch = states[2]
            step = states[3]
            if config.model.ema:
                ema_helper.load_state_dict(states[4])

        for epoch in range(start_epoch, config.training.n_epochs):
            for i, (X, y) in enumerate(dataloader):
                velocity.train()
                step += 1

                X = X.to(config.device)
                y = y.to(config.device)

                t = torch.rand(X.shape[0], device=X.device)
                x_0 = torch.randn_like(X).to(config.device)

                loss = flow_matching_loss(self.loss_func, velocity, x_0, X, y, t)
                tb_logger.add_scalar('loss', loss, global_step=step)
                logging.info("step: {}, loss: {}".format(step, loss.item()))

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

                if config.model.ema:
                    ema_helper.update(velocity)

                if step % 100 == 0:
                    test_velocity = ema_helper.ema_copy(velocity) if config.model.ema else velocity
                    test_velocity.eval()
                    try:
                        test_X, test_Y = next(test_iter)
                    except StopIteration:
                        test_iter = iter(test_loader)
                        test_X, test_Y = next(test_iter)

                    test_X = test_X.to(config.device)
                    test_Y = test_Y.to(config.device)

                    with torch.no_grad():
                        x_0_test = torch.randn_like(test_X).to(config.device)
                        t_test = torch.rand(test_X.shape[0], device=test_X.device)
                        test_fm_loss = flow_matching_loss(self.loss_func, test_velocity, x_0_test, test_X, test_Y,
                                                          t_test)
                        tb_logger.add_scalar('test_loss', test_fm_loss, global_step=step)
                        logging.info("step: {}, test_loss: {}".format(step, test_fm_loss.item()))
                    del test_velocity

                if step % config.training.snapshot_freq == 0 or step >= config.training.n_iters:
                    states = [
                        velocity.state_dict(),
                        optimizer.state_dict(),
                        epoch,
                        step,
                    ]
                    if config.model.ema:
                        states.append(ema_helper.state_dict())

                    torch.save(states, os.path.join(args.log_path, 'checkpoint_{}.pth'.format(step)))
                    torch.save(states, os.path.join(args.log_path, 'checkpoint.pth'))
                    stdout = os.path.join(args.log_path, 'stdout.txt')
                    plot_log_loss(stdout, log_scale=True, save_path=os.path.join(args.log_path, "loss_plot.png"))
                    plot_log_loss(stdout, test=True, log_scale=True,
                                  save_path=os.path.join(args.log_path, "test_loss_plot.png"))

                    if config.training.snapshot_sampling:
                        self.snapshot_sample(velocity, ema_helper if config.model.ema else None, control_Y, step,
                                             tb_logger)

                if step >= config.training.n_iters:
                    return 0

    def snapshot_sample(self, velocity, ema_helper, control_Y, step, tb_logger):
        """36 samples of the control image with the current (EMA) weights; saved as a tensor and per-channel grids."""
        args, config = self.args, self.config
        test_velocity = ema_helper.ema_copy(velocity) if ema_helper is not None else velocity
        test_velocity.eval()
        init_samples = torch.randn(36, config.data.channels, config.data.image_size, config.data.image_size,
                                   device=config.device)
        init_samples = pad_to_16(init_samples, config.data.image_size)
        all_samples = adaptive_sampler(init_samples, control_Y, test_velocity, config.sampling.n_steps,
                                       final_only=True, verbose=True)
        sample = unpad_16(all_samples[-1], config.data.image_size)
        sample = sample.view(sample.shape[0], config.data.channels, config.data.image_size, config.data.image_size)
        tb_logger.add_scalar('Sample Minimum', sample.min(), global_step=step)
        tb_logger.add_scalar('Sample Maximum', sample.max(), global_step=step)

        for channel_s in range(config.data.channels):
            ss = sample[0:36, channel_s, :, :]
            fig, axes = plt.subplots(6, 6, figsize=(12, 12))
            for idx, ax in enumerate(axes.flat):
                im = ax.imshow(ss[idx].cpu().numpy(), cmap='gray')
                plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
                ax.axis('off')
            plt.tight_layout()
            plt.savefig(os.path.join(args.log_sample_path, f'image_grid_{step}_{channel_s}.png'), bbox_inches='tight',
                        pad_inches=0.1)
            plt.close()
        torch.save(sample, os.path.join(args.log_sample_path, 'samples_{}.pth'.format(step)))
        evaluate_snapshot_sampling_error(target=os.path.join(args.log_path, 'conditioning_image.npy'),
                                         samples_dir=args.log_sample_path)
        del test_velocity
        del all_samples

    def sample(self):
        args, config = self.args, self.config
        if args.ckpt is not None:
            ckpt_path = args.ckpt
        elif config.sampling.ckpt_id is None:
            ckpt_path = os.path.join(args.log_path, 'checkpoint.pth')
        else:
            ckpt_path = os.path.join(args.log_path, f'checkpoint_{config.sampling.ckpt_id}.pth')
        logging.info("Loading weights from {}".format(ckpt_path))

        velocity = get_model(config)
        load_velocity_weights(velocity, ckpt_path, config.model.ema, config.model.ema_rate, config.device)
        velocity.eval()

        start_time = time.time()
        _, _, val_dataset = get_dataset(args, config)
        end_id = len(val_dataset) if config.sampling.control_id_end is None else config.sampling.control_id_end
        n_batches = config.sampling.sample_size // config.sampling.batch_size
        for samp in range(config.sampling.control_id_start, end_id):
            control_X, control_Y = val_dataset.__getitem__(samp)
            image_x = control_X.squeeze().detach().cpu().numpy()
            control_Y = control_Y.to(config.device)

            sample_list = []
            for j in tqdm.tqdm(range(n_batches), total=n_batches, desc="sampling posterior"):
                init_samples = torch.randn(config.sampling.batch_size, config.data.channels, image_x.shape[-2],
                                           image_x.shape[-1], device=config.device)
                init_samples = pad_to_16(init_samples, config.data.image_size)
                all_samples = adaptive_sampler(init_samples, control_Y, velocity, config.sampling.n_steps,
                                               final_only=True, verbose=True)
                sample = all_samples[-1].view(all_samples[-1].shape[0], config.data.channels, *init_samples.shape[-2:])
                sample = unpad_16(sample, config.data.image_size)
                sample_list.append(sample.cpu())

            samples_one_condition = torch.cat(sample_list, dim=0).detach()
            mean_img = torch.mean(samples_one_condition, dim=0)
            var_img = torch.var(samples_one_condition, dim=0)
            tag = config.sampling.ckpt_id  # file names as in the paper run, also when --ckpt is given
            torch.save(samples_one_condition,
                       os.path.join(args.image_folder, 'samples_condition{}_chpt{}.pth'.format(samp + 1, tag)))
            plot_condition_target_samples(control_Y.squeeze().detach(), image_x, mean_img, var_img,
                                          samples_one_condition[:4],
                                          os.path.join(args.image_folder,
                                                       'samples_condition{}_chpt{}.png'.format(samp + 1, tag)),
                                          title="random samples", cmap='gray')

        logging.info("Sampling took {:.0f} s".format(time.time() - start_time))
