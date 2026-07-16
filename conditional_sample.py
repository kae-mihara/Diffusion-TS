"""
Classifier-guided class-conditional sampling for the FoG dataset.

main.py does not wire a classifier into sampling, so this standalone script
loads a trained Diffusion-TS checkpoint + a trained noise-conditioned
Classifier checkpoint and runs classifier-guided generation, steering samples
toward a chosen class (0 = normal walking, 1 = freeze of gait).

Checkpoints live under:
    Checkpoints_fog_<seq_length>/<name>/checkpoint-<milestone>.pt        (diffusion, EMA)
    Checkpoints_fog_<seq_length>/<name>/ckpt_classfier-<milestone>.pt    (classifier)

Example (generate 256 windows of each class for LOSO fold s01):
    python conditional_sample.py --name fog_s01 --milestone 15 \
        --classifier_milestone 10 --test-subject 01 \
        --target_class 0 --num 256 --scale 5.0
    python conditional_sample.py --name fog_s01 --milestone 15 \
        --classifier_milestone 10 --test-subject 01 \
        --target_class 1 --num 256 --scale 5.0
"""

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import warnings
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F
from Data.build_dataloader import build_dataloader
from engine.solver import Trainer
from Utils.io_utils import instantiate_from_config, load_yaml_config, seed_everything


def parse_args():
    p = argparse.ArgumentParser(description='Classifier-guided conditional sampling')
    p.add_argument('--config_file', type=str, default='Config/fog.yaml')
    p.add_argument('--name', type=str, required=True,
                   help='experiment / LOSO fold name, e.g. fog_s01')
    p.add_argument('--test_subject', '--test-subject', dest='test_subject',
                   type=str, default=None,
                   help='held-out LOSO subject (01..10). If omitted, infer from --name.')
    p.add_argument('--milestone', type=int, required=True,
                   help='diffusion checkpoint milestone (checkpoint-<N>.pt)')
    p.add_argument('--classifier_milestone', type=int, required=True,
                   help='classifier checkpoint milestone (ckpt_classfier-<N>.pt)')
    p.add_argument('--target_class', type=int, required=True, choices=[0, 1],
                   help='0 = normal walking, 1 = freeze of gait')
    p.add_argument('--num', type=int, default=256, help='number of windows to generate')
    p.add_argument('--size_every', type=int, default=64, help='batch size per sampling cycle')
    p.add_argument('--scale', type=float, default=5.0, help='classifier guidance scale')
    p.add_argument('--t_max', type=int, default=None,
                   help='only apply guidance for diffusion t < t_max; the classifier is '
                        'untrained above classifier_t_max, where its gradients corrupt the '
                        'trajectory. Defaults to config solver.classifier_t_max.')
    p.add_argument('--sampling-timesteps', type=int, default=None,
                   help='override model.params.sampling_timesteps for this sampling run; '
                        'must be in [1, model.params.timesteps]')
    p.add_argument('--guidance-telemetry-output', type=str, default=None,
                   help='optional JSON path for per-step guidance call and gradient-norm telemetry')
    p.add_argument('--output', type=str, default='OUTPUT')
    p.add_argument('--gpu', type=int, default=0)
    p.add_argument('--seed', type=int, default=12345)
    p.add_argument('--overwrite', action='store_true',
                   help='replace an existing npy and metadata sidecar')
    return p.parse_args()


def _resolve_test_subject(name, explicit_subject):
    match = re.search(r'(?:^|[_-])s(\d{1,2})(?:$|[_-])', name, flags=re.IGNORECASE)
    inferred = f"{int(match.group(1)):02d}" if match else None
    explicit = f"{int(explicit_subject):02d}" if explicit_subject is not None else None
    if explicit is None and inferred is None:
        raise ValueError(
            'Cannot infer the held-out subject from --name; pass --test-subject explicitly.'
        )
    if explicit is not None and inferred is not None and explicit != inferred:
        raise ValueError(
            f"Fold mismatch: --name implies subject {inferred}, "
            f"but --test-subject is {explicit}."
        )
    return explicit or inferred


def _sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def _git_state(repo_root):
    try:
        commit = subprocess.run(
            ['git', '-C', str(repo_root), 'rev-parse', 'HEAD'],
            check=True, capture_output=True, text=True,
        ).stdout.strip()
        dirty = bool(subprocess.run(
            ['git', '-C', str(repo_root), 'status', '--porcelain'],
            check=True, capture_output=True, text=True,
        ).stdout.strip())
        return {'commit': commit, 'dirty': dirty}
    except (OSError, subprocess.CalledProcessError):
        return {'commit': None, 'dirty': None}


def _numeric_summary(values):
    values = np.asarray(values, dtype=np.float64)
    if values.size == 0:
        return {
            'count': 0,
            'min': None,
            'q25': None,
            'median': None,
            'q75': None,
            'max': None,
            'mean': None,
            'std': None,
        }
    return {
        'count': int(values.size),
        'min': float(values.min()),
        'q25': float(np.quantile(values, 0.25)),
        'median': float(np.quantile(values, 0.50)),
        'q75': float(np.quantile(values, 0.75)),
        'max': float(values.max()),
        'mean': float(values.mean()),
        'std': float(values.std()),
    }


def _build_guidance_telemetry(records, *, target_class, scale, t_max,
                              sampling_timesteps, diffusion_timesteps):
    timesteps = torch.stack([record['timestep'] for record in records]).cpu().numpy()
    guided_records = [record for record in records if record['raw_l2'] is not None]
    raw_by_step = [record['raw_l2'].cpu().numpy() for record in guided_records]
    scaled_by_step = [record['scaled_l2'].cpu().numpy() for record in guided_records]
    raw_values = np.concatenate(raw_by_step) if raw_by_step else np.array([], dtype=np.float64)
    scaled_values = (
        np.concatenate(scaled_by_step) if scaled_by_step else np.array([], dtype=np.float64)
    )
    step_rows = []
    guided_index = 0
    for call_index, (record, timestep) in enumerate(zip(records, timesteps.tolist())):
        row = {
            'call_index': call_index,
            'timestep': int(timestep),
            'guided': record['raw_l2'] is not None,
        }
        if record['raw_l2'] is not None:
            raw = raw_by_step[guided_index]
            scaled = scaled_by_step[guided_index]
            guided_index += 1
            row.update({
                'batch_size': int(raw.size),
                'raw_gradient_l2_mean': float(raw.mean()),
                'raw_gradient_l2_std': float(raw.std()),
                'scaled_gradient_l2_mean': float(scaled.mean()),
                'scaled_gradient_l2_std': float(scaled.std()),
            })
        else:
            row.update({
                'batch_size': 0,
                'raw_gradient_l2_mean': None,
                'raw_gradient_l2_std': None,
                'scaled_gradient_l2_mean': None,
                'scaled_gradient_l2_std': None,
            })
        step_rows.append(row)
    guided_calls = len(guided_records)
    return {
        'schema_version': 1,
        'target_class': int(target_class),
        'guidance_scale': float(scale),
        'guidance_t_max': int(t_max),
        'sampling_timesteps': int(sampling_timesteps),
        'diffusion_timesteps': int(diffusion_timesteps),
        'sampler_regime': (
            'fast' if sampling_timesteps < diffusion_timesteps else 'full'
        ),
        'total_cond_fn_calls': len(records),
        'guided_cond_fn_calls': guided_calls,
        'skipped_cond_fn_calls': len(records) - guided_calls,
        'guided_sample_gradient_observations': int(raw_values.size),
        'raw_gradient_l2': _numeric_summary(raw_values),
        'scaled_gradient_l2': _numeric_summary(scaled_values),
        'steps': step_rows,
    }


def main():
    args = parse_args()
    if args.num <= 0 or args.size_every <= 0:
        raise ValueError('--num and --size-every must both be positive')
    test_subject = _resolve_test_subject(args.name, args.test_subject)
    seed_everything(args.seed, cudnn_deterministic=True)
    if not torch.cuda.is_available():
        raise RuntimeError('Conditional sampling requires a CUDA device.')
    torch.cuda.set_device(args.gpu)
    device = torch.device('cuda')

    save_dir = os.path.join(args.output, args.name)
    os.makedirs(save_dir, exist_ok=True)
    # Minimal args object for Trainer / build_dataloader.
    targs = SimpleNamespace(name=args.name, save_dir=save_dir)

    config_path = Path(args.config_file).resolve()
    config = load_yaml_config(str(config_path))
    diffusion_timesteps = int(config['model']['params']['timesteps'])
    configured_sampling_timesteps = int(config['model']['params']['sampling_timesteps'])
    effective_sampling_timesteps = (
        configured_sampling_timesteps
        if args.sampling_timesteps is None
        else int(args.sampling_timesteps)
    )
    if not 1 <= effective_sampling_timesteps <= diffusion_timesteps:
        raise ValueError(
            '--sampling-timesteps must be in '
            f'[1, {diffusion_timesteps}], got {effective_sampling_timesteps}'
        )
    config['model']['params']['sampling_timesteps'] = effective_sampling_timesteps
    dataset_params = config['dataloader']['train_dataset']['params']
    dataset_params['test_subject'] = test_subject

    # Read preprocessing state before constructing the dataset. New checkpoints
    # carry the exact fitted scaler; legacy checkpoints fall back to fitting only
    # on this explicitly selected fold's training subjects.
    seq_length = int(config['model']['params']['seq_length'])
    checkpoint_dir = Path(f"{config['solver']['results_folder']}_{seq_length}") / args.name
    diffusion_path = checkpoint_dir / f'checkpoint-{args.milestone}.pt'
    classifier_path = checkpoint_dir / f'ckpt_classfier-{args.classifier_milestone}.pt'
    if not diffusion_path.is_file():
        raise FileNotFoundError(f'Diffusion checkpoint not found: {diffusion_path}')
    if not classifier_path.is_file():
        raise FileNotFoundError(f'Classifier checkpoint not found: {classifier_path}')
    diffusion_checkpoint = torch.load(str(diffusion_path), map_location='cpu')
    preprocessing_state = diffusion_checkpoint.get('preprocessing_state')
    if preprocessing_state is not None:
        dataset_params['preprocessing_state'] = preprocessing_state
        preprocessing_source = 'diffusion_checkpoint'
    else:
        preprocessing_source = 'legacy_refit_explicit_fold'
        warnings.warn(
            'Legacy diffusion checkpoint has no preprocessing_state; refitting the '
            f'scaler with subject {test_subject} held out. Regenerate the checkpoint '
            'for exact preprocessing provenance.',
            RuntimeWarning,
            stacklevel=2,
        )

    # --- diffusion model (+ EMA) ---
    model = instantiate_from_config(config['model']).to(device)
    dataloader_info = build_dataloader(config, targs)
    dataset = dataloader_info['dataset']
    trainer = Trainer(config=config, args=targs, model=model,
                      dataloader=dataloader_info, logger=None)
    trainer.load(args.milestone)          # restores EMA weights used by sample()

    # --- noise-conditioned classifier ---
    classifier = instantiate_from_config(config['classifier']).to(device)
    ckpt = torch.load(str(classifier_path), map_location=device)
    classifier_preprocessing = ckpt.get('preprocessing_state')
    if classifier_preprocessing is not None and preprocessing_state is not None:
        left = json.dumps(classifier_preprocessing, sort_keys=True, separators=(',', ':'))
        right = json.dumps(preprocessing_state, sort_keys=True, separators=(',', ':'))
        if left != right:
            raise ValueError(
                'Diffusion and classifier checkpoints were trained with different '
                'preprocessing states.'
            )
    classifier.load_state_dict(ckpt['classifier'])
    classifier.eval()

    target_class = args.target_class
    scale = args.scale
    # The classifier is trained only on noised inputs with t < classifier_t_max.
    # Applying guidance at higher t feeds it untrained inputs whose gradients are
    # garbage and, accumulated over the sampling trajectory, collapse every target
    # to one class. Gate guidance to the trained range.
    t_max = args.t_max if args.t_max is not None else config['solver'].get('classifier_t_max', 500)
    guidance_records = []

    def cond_fn(x, t, **kwargs):
        # scale * grad_x log p(y=target_class | x_t, t), zeroed where t >= t_max.
        # p_sample passes a uniform t across the batch, so when the whole batch is
        # above t_max the gradient would be gated to zero anyway -- skip the
        # classifier forward/backward entirely instead of computing then discarding it.
        if bool((t >= t_max).all()):
            if args.guidance_telemetry_output is not None:
                guidance_records.append({'timestep': t[0].detach(), 'raw_l2': None,
                                         'scaled_l2': None})
            return torch.zeros_like(x)
        gate = (t < t_max).float().view(-1, *([1] * (x.dim() - 1)))
        with torch.enable_grad():
            x_in = x.detach().requires_grad_(True)
            logits = classifier(x_in, t)
            log_p = F.log_softmax(logits, dim=-1)
            score = log_p[:, target_class].sum()
            grad = torch.autograd.grad(score, x_in)[0]
        scaled_grad = scale * gate * grad
        if args.guidance_telemetry_output is not None:
            raw_l2 = torch.linalg.vector_norm(grad.detach().flatten(start_dim=1), dim=1)
            scaled_l2 = torch.linalg.vector_norm(
                scaled_grad.detach().flatten(start_dim=1), dim=1
            )
            guidance_records.append({
                'timestep': t[0].detach(),
                'raw_l2': raw_l2,
                'scaled_l2': scaled_l2,
            })
        return scaled_grad

    samples = trainer.sample(
        num=args.num,
        size_every=args.size_every,
        shape=[dataset.window, dataset.var_num],
        model_kwargs={},          # cond paths do `**model_kwargs`; must not be None
        cond_fn=cond_fn,
    )
    samples = samples[:args.num]

    telemetry_path = None
    if args.guidance_telemetry_output is not None:
        telemetry_path = Path(args.guidance_telemetry_output).resolve()
        telemetry_path.parent.mkdir(parents=True, exist_ok=True)
        telemetry = _build_guidance_telemetry(
            guidance_records,
            target_class=target_class,
            scale=scale,
            t_max=t_max,
            sampling_timesteps=effective_sampling_timesteps,
            diffusion_timesteps=diffusion_timesteps,
        )
        telemetry_tmp = telemetry_path.with_suffix(telemetry_path.suffix + '.tmp')
        with open(telemetry_tmp, 'w', encoding='utf-8') as handle:
            json.dump(telemetry, handle, indent=2, ensure_ascii=False)
            handle.write('\n')
        os.replace(telemetry_tmp, telemetry_path)

    # Inverse-transform to original sensor scale (handles [-1,1]->[0,1] + scaler).
    samples = dataset.unnormalize(samples)

    out_path = os.path.join(
        save_dir, f'cond_class{target_class}_{args.name}_m{args.milestone}.npy')
    metadata_path = os.path.splitext(out_path)[0] + '.json'
    if not args.overwrite and (os.path.exists(out_path) or os.path.exists(metadata_path)):
        raise FileExistsError(
            f'Output already exists: {out_path}. Use a new output directory or --overwrite.'
        )
    np.save(out_path, samples)

    preprocessing_digest = hashlib.sha256(
        json.dumps(dataset.get_preprocessing_state(), sort_keys=True,
                   separators=(',', ':')).encode('utf-8')
    ).hexdigest()
    metadata = {
        'schema_version': 1,
        'created_at_utc': datetime.now(timezone.utc).isoformat(),
        'command': sys.argv,
        'name': args.name,
        'test_subject': test_subject,
        'target_class': target_class,
        'class_semantics': {'0': 'normal_walking', '1': 'freezing_of_gait'},
        'num_requested': args.num,
        'shape': list(samples.shape),
        'dtype': str(samples.dtype),
        'seed': args.seed,
        'guidance_scale': scale,
        'guidance_t_max': t_max,
        'sampling_timesteps': effective_sampling_timesteps,
        'sampling_timesteps_source': (
            'config' if args.sampling_timesteps is None else 'command_line_override'
        ),
        'diffusion_timesteps': diffusion_timesteps,
        'sampler_regime': (
            'fast' if effective_sampling_timesteps < diffusion_timesteps else 'full'
        ),
        'diffusion_milestone': args.milestone,
        'classifier_milestone': args.classifier_milestone,
        'config_path': str(config_path),
        'config_sha256': _sha256(config_path),
        'diffusion_checkpoint': str(diffusion_path.resolve()),
        'diffusion_checkpoint_sha256': _sha256(diffusion_path),
        'classifier_checkpoint': str(classifier_path.resolve()),
        'classifier_checkpoint_sha256': _sha256(classifier_path),
        'preprocessing_source': preprocessing_source,
        'preprocessing_state_sha256': preprocessing_digest,
        'output_path': str(Path(out_path).resolve()),
        'output_sha256': _sha256(out_path),
        'guidance_telemetry_path': None if telemetry_path is None else str(telemetry_path),
        'guidance_telemetry_sha256': (
            None if telemetry_path is None else _sha256(telemetry_path)
        ),
        'repository': _git_state(Path(__file__).resolve().parent),
        'torch_version': torch.__version__,
        'numpy_version': np.__version__,
        'cuda_device': torch.cuda.get_device_name(args.gpu),
    }
    metadata_tmp = metadata_path + '.tmp'
    with open(metadata_tmp, 'w', encoding='utf-8') as handle:
        json.dump(metadata, handle, indent=2, ensure_ascii=False)
        handle.write('\n')
    os.replace(metadata_tmp, metadata_path)
    print(f'Saved {samples.shape} -> {out_path}')
    print(f'Saved provenance -> {metadata_path}')


if __name__ == '__main__':
    main()
