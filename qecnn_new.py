import sys
import json
import random
import time
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm

import support_new as support

PROJECT_DIR = Path(__file__).resolve().parent
PARAMS_PATH = PROJECT_DIR / 'params.json'
BEST_WEIGHTS_PATH = PROJECT_DIR / 'best_model_new.pth'
BASELINE_WEIGHTS_PATH = PROJECT_DIR / 'best_model2026.pth'
RESULTS_DIR = PROJECT_DIR / 'results'

DEFAULT_PARAMS = {
    "patchsize": 44,
    "patchstep": 30,
    "f1": 128, "k1": 9,
    "f2": 64, "k2": 7,
    "f3": 64, "k3": 3,
    "f4": 32, "k4": 1,
    "out_kernel": 5,
    "multiscale_width": 64,
    "batch_size": 36,
    "seed": 123,
    "start_learning_rate": 0.0002,
    "end_learning_rate": 0.00005,
    "beta_1": 0.9,
    "beta_2": 0.999,
    "epsilon": 1e-07
}

params = DEFAULT_PARAMS.copy()
if PARAMS_PATH.is_file():
    with PARAMS_PATH.open(encoding="utf-8") as f:
        params.update(json.load(f))

patchsize     = int(params["patchsize"])
patchstep     = int(params["patchstep"])
MODEL_ALIGNMENT = 2
multiscale_width = int(params["multiscale_width"])
if multiscale_width < 1:
    raise ValueError("multiscale_width must be positive")

batch_size           = int(params["batch_size"])
start_learning_rate  = float(params["start_learning_rate"])
end_learning_rate    = float(params["end_learning_rate"])
beta_1               = float(params["beta_1"])
beta_2               = float(params["beta_2"])
epsilon              = float(params["epsilon"])

seed = int(params["seed"])
if not 0 <= seed < 2**32:
    raise ValueError('seed must be between 0 and 4294967295')

w = 480
h = 320

if torch.cuda.is_available():
    device = torch.device('cuda')
elif torch.backends.mps.is_available():
    device = torch.device('mps')
else:
    device = torch.device('cpu')

testfolderRawYuv = PROJECT_DIR / 'testrawyuv'
testfolderCompYuv = PROJECT_DIR / 'testcompyuv'
TEST_FRAME_COUNT = 100
TRAIN_RAW_YUV = PROJECT_DIR / 'trainrawyuv' / 'BSD500train.yuv'
TRAIN_COMP_YUV = PROJECT_DIR / 'traincompyuv' / 'BSD500trainc.yuv'


def same_pad(k):
    return (k - 1) // 2


class EnhancerModel(nn.Module):
    def __init__(self, in_ch, out_ch,
                 f1, k1, f2, k2, f3, k3, f4, k4, out_kernel, width):
        super().__init__()

        self.conv1   = nn.Conv2d(in_ch, f1, k1, padding=same_pad(k1))
        self.prelu1  = nn.PReLU(f1)
        self.conv11  = nn.Conv2d(in_ch, f1, k1, padding=same_pad(k1))
        self.prelu11 = nn.PReLU(f1)

        self.conv2   = nn.Conv2d(f1, f2, k2, padding=same_pad(k2))
        self.prelu2  = nn.PReLU(f2)
        self.conv22  = nn.Conv2d(2 * f1, f2, k2, padding=same_pad(k2))
        self.prelu22 = nn.PReLU(f2)

        self.conv3   = nn.Conv2d(f2, f3, k3, padding=same_pad(k3))
        self.prelu3  = nn.PReLU(f3)
        self.conv33  = nn.Conv2d(2 * f2, f3, k3, padding=same_pad(k3))
        self.prelu33 = nn.PReLU(f3)

        self.conv4   = nn.Conv2d(f3, f4, k4, padding=same_pad(k4))
        self.prelu4  = nn.PReLU(f4)
        self.conv44  = nn.Conv2d(2 * f3, f4, k4, padding=same_pad(k4))
        self.prelu44 = nn.PReLU(f4)

        self.conv_out = nn.Conv2d(2 * f4, out_ch, out_kernel,
                                  padding=same_pad(out_kernel))

        if width is None:
            self.multiscale_branch = None
            return

        self.multiscale_branch = nn.Sequential(
            nn.AvgPool2d(2, stride=2, ceil_mode=True),
            nn.Conv2d(2 * f2, width, 3, padding=1),
            nn.PReLU(width),
            nn.Conv2d(width, width, 3, padding=1),
            nn.PReLU(width),
        )
        self.multiscale_projection = nn.Conv2d(width, 2 * f4, 1)
        nn.init.zeros_(self.multiscale_projection.weight)
        nn.init.zeros_(self.multiscale_projection.bias)

    def forward(self, x):
        c1  = self.prelu1(self.conv1(x))
        c11 = self.prelu11(self.conv11(x))
        feat1 = torch.cat([c1, c11], dim=1)

        c2  = self.prelu2(self.conv2(c1))
        c22 = self.prelu22(self.conv22(feat1))
        feat2 = torch.cat([c2, c22], dim=1)

        c3  = self.prelu3(self.conv3(c2))
        c33 = self.prelu33(self.conv33(feat2))
        feat3 = torch.cat([c3, c33], dim=1)

        c4  = self.prelu4(self.conv4(c3))
        c44 = self.prelu44(self.conv44(feat3))
        feat4 = torch.cat([c4, c44], dim=1)

        if self.multiscale_branch is None:
            return x + self.conv_out(feat4)

        context = self.multiscale_projection(self.multiscale_branch(feat2))
        context = nn.functional.interpolate(context, scale_factor=2, mode='bilinear', align_corners=False)
        context = context[..., :feat4.size(-2), :feat4.size(-1)]
        return x + self.conv_out(feat4 + context)

    @torch.no_grad()
    def predict(self, x, verbose=0, batch_size=128):
        if isinstance(x, np.ndarray):
            if x.ndim == 3:
                x = x[None]
            x = np.transpose(x.astype(np.float32, copy=False), (0, 3, 1, 2))
            x = torch.from_numpy(x)
        x = x.to(device=self.conv1.weight.device, dtype=self.conv1.weight.dtype)
        self.eval()
        outs = [self(x[i:i + batch_size]).cpu()
                for i in range(0, x.size(0), batch_size)]
        out = torch.cat(outs, dim=0).numpy()
        return np.transpose(out, (0, 2, 3, 1))


def build_enhancer(model_type="new"):
    return EnhancerModel(
        3, 3, params["f1"], params["k1"], params["f2"], params["k2"],
        params["f3"], params["k3"], params["f4"], params["k4"],
        params["out_kernel"], multiscale_width if model_type == "new" else None,
    ).to(device)


def training_context_size():
    shared = same_pad(params["k1"]) + same_pad(params["k2"]) + same_pad(params["out_kernel"])
    fine = same_pad(params["k3"]) + same_pad(params["k4"])
    coarse = 2 * MODEL_ALIGNMENT + 2
    radius = shared + max(fine, coarse)
    return ((radius + MODEL_ALIGNMENT - 1) // MODEL_ALIGNMENT) * MODEL_ALIGNMENT


class RotatedPatchDataset(support.YuvPatchDataset):
    def __getitem__(self, index):
        comp, raw, top, left = super().__getitem__(index)
        turns = random.randrange(4)
        height, width = comp.shape[-2:]
        for _ in range(turns):
            top, left = width - left - self.patch_size, top
            height, width = width, height
        comp = torch.rot90(torch.from_numpy(comp), turns, (-2, -1))
        raw = torch.rot90(torch.from_numpy(raw), turns, (-2, -1))
        return comp, raw, top, left


def crop_targets(prediction, top, left, size):
    offsets = torch.arange(size, device=prediction.device)
    rows = top.to(prediction.device)[:, None] + offsets
    columns = left.to(prediction.device)[:, None] + offsets
    indices = rows[:, :, None] * prediction.size(-1) + columns[:, None, :]
    indices = indices.flatten(1).unsqueeze(1).expand(-1, prediction.size(1), -1)
    cropped = prediction.flatten(2).gather(2, indices)
    return cropped.reshape(prediction.size(0), prediction.size(1), size, size)


def TrainImageEnhancementModel(dataset, weights_path, max_epochs, model_type="new"):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    use_pinned_memory = device.type == 'cuda'
    train_loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        pin_memory=use_pinned_memory,
        generator=torch.Generator().manual_seed(seed),
    )
    model = InferenceImageEnhancementModel(weights_path, model_type)
    optimizer = optim.Adam(
        model.parameters(), lr=start_learning_rate, betas=(beta_1, beta_2), eps=epsilon
    )
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max_epochs * len(train_loader), eta_min=end_learning_rate
    )
    criterion = nn.MSELoss()
    best_val_psnr = float('-inf')
    validation_history = []
    suffix = 'only_aug' if model_type == 'original' else 'new'
    RESULTS_DIR.mkdir(exist_ok=True)
    best_path = RESULTS_DIR / f'best_model_{suffix}.pth'
    validation_path = RESULTS_DIR / f'validation_{suffix}.json'
    validation_temp_path = validation_path.with_suffix('.json.tmp')
    deadline = time.monotonic() + 3000
    for epoch in range(1, max_epochs + 1):
        model.train()
        train_loss = 0.0
        sample_count = 0
        with tqdm(train_loader, desc=f'Epoch {epoch}/{max_epochs} train', unit='batch') as progress:
            for comp, raw, top, left in progress:
                comp = comp.to(device=device, dtype=torch.float32, non_blocking=use_pinned_memory).div_(255.0)
                raw = raw.to(device=device, dtype=torch.float32, non_blocking=use_pinned_memory).div_(255.0)
                optimizer.zero_grad(set_to_none=True)
                out = model(comp)
                if dataset.context:
                    out = crop_targets(out, top, left, dataset.patch_size)
                loss = criterion(out, raw)
                loss.backward()
                optimizer.step()
                scheduler.step()
                sample_count += raw.size(0)
                train_loss += loss.item() * raw.size(0)
                progress.set_postfix(train_loss=f'{train_loss / sample_count:.6f}', refresh=False)

        model.eval()
        val_psnr = support.ShowFramePSNRPerformance(
            testfolderRawYuv, testfolderCompYuv, 0, TEST_FRAME_COUNT, w, h, model,
            trainmode=1, progress_desc=f'Epoch {epoch}/{max_epochs} val',
        )
        train_mse = train_loss / sample_count
        learning_rate = scheduler.get_last_lr()[0]
        validation_history.append({
            'epoch': epoch,
            'train_mse': train_mse,
            'val_rgb_psnr': float(val_psnr),
            'lr': learning_rate,
        })
        validation_temp_path.write_text(
            json.dumps(validation_history, indent=2, allow_nan=False) + '\n', encoding='utf-8'
        )
        validation_temp_path.replace(validation_path)
        print(f'Epoch {epoch}/{max_epochs}, train MSE: {train_mse:.6f}, '
              f'val RGB PSNR: {val_psnr:.5f} dB, LR: {learning_rate:.6g}')
        if val_psnr > best_val_psnr:
            best_val_psnr = val_psnr
            torch.save(model.state_dict(), best_path)
            print(f'Validation PSNR improved, saved {best_path}')

        if time.monotonic() >= deadline:
            print(f'Training time budget exhausted after {epoch} epochs, stopping.')
            break

    torch.save(model.state_dict(), RESULTS_DIR / f'enhancer_{suffix}.pth')
    return epoch, epoch * len(train_loader), best_path


def default_new_weights():
    trained = RESULTS_DIR / BEST_WEIGHTS_PATH.name
    return trained if trained.is_file() else BEST_WEIGHTS_PATH


def InferenceImageEnhancementModel(weights_path=None, model_type="new"):
    if weights_path is None:
        weights_path = default_new_weights()
    model = build_enhancer(model_type)
    checkpoint = torch.load(weights_path, map_location='cpu', weights_only=True)
    # Full multiscale checkpoints, including any partially missing branch, load strictly.
    initialized = model.state_dict()
    branch = {k: v for k, v in initialized.items() if k.startswith('multiscale_')}
    if checkpoint.keys() == initialized.keys() - branch.keys():
        checkpoint = {**checkpoint, **branch}
    model.load_state_dict(checkpoint)
    model.eval()
    return model


def main():
    parser = ArgumentParser(description='Multiscale QECNN restoration experiment')
    parser.add_argument('--train', action='store_true', help='Train the selected QECNN before evaluation')
    parser.add_argument('--model', choices=('new', 'original'), default='new')
    parser.add_argument('--max_epochs', type=int, help='Maximum number of full training epochs')
    parser.add_argument('--context', action='store_true', help='Use real pixels around each target patch')
    parser.add_argument('--rot90', action='store_true', help='Randomly rotate training pairs by quarter turns')
    parser.add_argument('--weights', type=Path, help='Checkpoint to load')
    args = parser.parse_args()
    if args.train and (args.max_epochs is None or args.max_epochs <= 0):
        parser.error('--train requires a positive --max_epochs value')
    if not args.train and (args.context or args.rot90 or args.max_epochs is not None):
        parser.error('--context, --rot90 and --max_epochs require --train')

    original = args.model == 'original'
    if original and (not args.train or args.weights is not None):
        parser.error('--model original requires --train and uses best_model2026.pth')
    results_path = RESULTS_DIR / ('results_only_aug.json' if original else 'results_new.json')

    sys.stdout.reconfigure(line_buffering=True)
    print(f'Using device: {device}')
    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats(device)
    start_time = time.time()
    weights_path = args.weights
    if weights_path is None:
        weights_path = BASELINE_WEIGHTS_PATH if args.train else default_new_weights()
    print(f'Loading weights from {weights_path}')

    experiment_settings = {}
    if args.train:
        context = training_context_size() if args.context and not original else 0
        rotate = args.rot90 or original
        dataset_type = RotatedPatchDataset if rotate else support.YuvPatchDataset
        dataset = dataset_type(
            TRAIN_RAW_YUV, TRAIN_COMP_YUV, w, h, patchsize, patchstep, context,
            alignment=MODEL_ALIGNMENT if context else 1,
        )
        print(f'Training on {len(dataset)} patches with {context} pixels of context')
        epochs, steps, weights_used = TrainImageEnhancementModel(
            dataset, weights_path, args.max_epochs, args.model
        )
        enhancer = InferenceImageEnhancementModel(weights_used, args.model)
        experiment_settings = {
            'context': context,
            'epochs': epochs,
            'max_epochs': args.max_epochs,
            'steps': steps,
            'rot90': rotate,
            'initial_weights': str(weights_path.resolve()),
            'patch_size': patchsize,
            'patch_step': patchstep,
            'batch_size': batch_size,
            'seed': seed,
            'start_learning_rate': start_learning_rate,
            'end_learning_rate': end_learning_rate,
        }
    else:
        weights_used = weights_path
        enhancer = InferenceImageEnhancementModel(weights_used)

    baseline = None if original else InferenceImageEnhancementModel(BASELINE_WEIGHTS_PATH, 'original')
    psnr = support.ShowFramePSNRPerformance(
        testfolderRawYuv, testfolderCompYuv, 0, TEST_FRAME_COUNT, w, h, enhancer, trainmode=int(original),
        baseline=baseline, defer_show=True,
    )
    time_spent = time.time() - start_time
    memory_stats = {'peak_gpu_memory_gb': 0.0}
    if device.type == 'cuda':
        peak_memory_gib = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
        memory_stats['peak_gpu_memory_gb'] = peak_memory_gib
        print(f'Peak CUDA tensor memory: {peak_memory_gib:.3f} GiB')
    elif device.type == 'mps':
        mps_memory_gib = torch.mps.current_allocated_memory() / (1024 ** 3)
        memory_stats['peak_gpu_memory_gb'] = None
        memory_stats['mps_allocated_memory_gb'] = mps_memory_gib
        print(f'MPS tensor memory at end: {mps_memory_gib:.3f} GiB')

    model_info = {
        'multiscale_width': None if original else multiscale_width,
        'weights': str(weights_used.resolve()),
        'device': str(device),
        'mode': 'train' if args.train else 'inference',
    }
    if 'mps_allocated_memory_gb' in memory_stats:
        model_info['mps_allocated_memory_gb'] = memory_stats['mps_allocated_memory_gb']
    if args.train:
        model_info['training'] = experiment_settings
    else:
        previous_path = results_path
        if weights_used.resolve() == BEST_WEIGHTS_PATH and not previous_path.is_file():
            previous_path = PROJECT_DIR / 'results_new.json'
        if previous_path.is_file():
            previous = json.loads(previous_path.read_text(encoding='utf-8')).get('model', {})
            if previous.get('weights') == model_info['weights'] and 'training' in previous:
                model_info['training'] = previous['training']

    results = {
        'result': {
            'success': True,
            'psnr_enh': float(psnr),
            'time_spent': time_spent,
            'peak_gpu_memory_gb': memory_stats['peak_gpu_memory_gb'],
        },
        'model': model_info,
    }
    RESULTS_DIR.mkdir(exist_ok=True)
    results_path.write_text(json.dumps(results, indent=2) + '\n', encoding='utf-8')

    print(f'Mean RGB PSNR: {psnr:.3f} dB')
    print(f'Time spent: {time_spent:.2f} s')
    print(f'Results saved to {results_path}')
    if baseline is not None:
        support.plt.show()


if __name__ == '__main__':
    main()
