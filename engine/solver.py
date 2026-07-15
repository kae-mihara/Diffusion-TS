import os
import sys
import time
import torch
import numpy as np
import torch.nn.functional as F

from pathlib import Path
from tqdm.auto import tqdm
from ema_pytorch import EMA
from torch.optim import Adam
from torch.nn.utils import clip_grad_norm_
from Utils.io_utils import instantiate_from_config, get_model_parameters_info


sys.path.append(os.path.join(os.path.dirname(__file__), '../'))

def cycle(dl):
    while True:
        for data in dl:
            yield data


class Trainer(object):
    def __init__(self, config, args, model, dataloader, logger=None):
        super().__init__()
        self.model = model
        self.device = self.model.betas.device
        self.train_num_steps = config['solver']['max_epochs']
        self.gradient_accumulate_every = config['solver']['gradient_accumulate_every']
        self.save_cycle = config['solver']['save_cycle']
        self.dl = cycle(dataloader['dataloader'])
        self.dataloader = dataloader['dataloader']
        self.step = 0
        self.milestone = 0
        self.args, self.config = args, config
        self.logger = logger

        # Per-experiment checkpoint dir: <results_folder>_<seq_length>/<name>.
        # Folding the experiment name into the path keeps diffusion checkpoints
        # from different runs on the same dataset (e.g. different LOSO folds)
        # from overwriting each other. Within one name, diffusion and classifier
        # checkpoints stay separate via distinct filename prefixes
        # ('checkpoint-*' vs 'ckpt_classfier-*').
        exp_name = getattr(args, 'name', None) or 'default'
        self.results_folder = Path(config['solver']['results_folder'] + f'_{model.seq_length}') / exp_name
        os.makedirs(self.results_folder, exist_ok=True)

        start_lr = config['solver'].get('base_lr', 1.0e-4)
        ema_decay = config['solver']['ema']['decay']
        ema_update_every = config['solver']['ema']['update_interval']

        self.opt = Adam(filter(lambda p: p.requires_grad, self.model.parameters()), lr=start_lr, betas=[0.9, 0.96])
        self.ema = EMA(self.model, beta=ema_decay, update_every=ema_update_every).to(self.device)

        sc_cfg = config['solver']['scheduler']
        sc_cfg['params']['optimizer'] = self.opt
        self.sch = instantiate_from_config(sc_cfg)

        if self.logger is not None:
            self.logger.log_info(str(get_model_parameters_info(self.model)))
        self.log_frequency = 100

    def save(self, milestone, verbose=False):
        if self.logger is not None and verbose:
            self.logger.log_info('Save current model to {}'.format(str(self.results_folder / f'checkpoint-{milestone}.pt')))
        data = {
            'step': self.step,
            'model': self.model.state_dict(),
            'ema': self.ema.state_dict(),
            'opt': self.opt.state_dict(),
        }
        dataset = getattr(self.dataloader, 'dataset', None)
        if hasattr(dataset, 'get_preprocessing_state'):
            data['preprocessing_state'] = dataset.get_preprocessing_state()
        torch.save(data, str(self.results_folder / f'checkpoint-{milestone}.pt'))
    
    def save_classifier(self, milestone, verbose=False):
        if self.logger is not None and verbose:
            self.logger.log_info('Save current classifer to {}'.format(str(self.results_folder / f'ckpt_classfier-{milestone}.pt')))
        data = {
            'step': self.step_classifier,
            'classifier': self.classifier.state_dict()
        }
        dataset = getattr(self.dataloader, 'dataset', None)
        if hasattr(dataset, 'get_preprocessing_state'):
            data['preprocessing_state'] = dataset.get_preprocessing_state()
        torch.save(data, str(self.results_folder / f'ckpt_classfier-{milestone}.pt'))

    def load(self, milestone, verbose=False):
        if self.logger is not None and verbose:
            self.logger.log_info('Resume from {}'.format(str(self.results_folder / f'checkpoint-{milestone}.pt')))
        device = self.device
        data = torch.load(str(self.results_folder / f'checkpoint-{milestone}.pt'), map_location=device)
        dataset = getattr(self.dataloader, 'dataset', None)
        saved_preprocessing = data.get('preprocessing_state')
        if saved_preprocessing is not None and hasattr(dataset, 'get_preprocessing_state'):
            if dataset.get_preprocessing_state() != saved_preprocessing:
                raise ValueError(
                    'Current dataset preprocessing does not match the diffusion checkpoint.'
                )
        self.model.load_state_dict(data['model'])
        self.step = data['step']
        self.opt.load_state_dict(data['opt'])
        self.ema.load_state_dict(data['ema'])
        self.milestone = milestone

    def load_classifier(self, milestone, verbose=False):
        if self.logger is not None and verbose:
            self.logger.log_info('Resume from {}'.format(str(self.results_folder / f'ckpt_classfier-{milestone}.pt')))
        device = self.device
        data = torch.load(str(self.results_folder / f'ckpt_classfier-{milestone}.pt'), map_location=device)
        dataset = getattr(self.dataloader, 'dataset', None)
        saved_preprocessing = data.get('preprocessing_state')
        if saved_preprocessing is not None and hasattr(dataset, 'get_preprocessing_state'):
            if dataset.get_preprocessing_state() != saved_preprocessing:
                raise ValueError(
                    'Current dataset preprocessing does not match the classifier checkpoint.'
                )
        self.classifier.load_state_dict(data['classifier'])
        self.step_classifier = data['step']
        self.milestone_classifier = milestone

    def train(self):
        device = self.device
        step = 0
        if self.logger is not None:
            tic = time.time()
            self.logger.log_info('{}: start training...'.format(self.args.name), check_primary=False)

        with tqdm(initial=step, total=self.train_num_steps) as pbar:
            while step < self.train_num_steps:
                total_loss = 0.
                for _ in range(self.gradient_accumulate_every):
                    data = next(self.dl).to(device)
                    loss = self.model(data, target=data)
                    loss = loss / self.gradient_accumulate_every
                    loss.backward()
                    total_loss += loss.item()

                pbar.set_description(f'loss: {total_loss:.6f}')

                clip_grad_norm_(self.model.parameters(), 1.0)
                self.opt.step()
                self.sch.step(total_loss)
                self.opt.zero_grad()
                self.step += 1
                step += 1
                self.ema.update()

                with torch.no_grad():
                    if self.step != 0 and self.step % self.save_cycle == 0:
                        self.milestone += 1
                        self.save(self.milestone)
                        # self.logger.log_info('saved in {}'.format(str(self.results_folder / f'checkpoint-{self.milestone}.pt')))
                    
                    if self.logger is not None and self.step % self.log_frequency == 0:
                        # info = '{}: train'.format(self.args.name)
                        # info = info + ': Epoch {}/{}'.format(self.step, self.train_num_steps)
                        # info += ' ||'
                        # info += '' if loss_f == 'none' else ' Fourier Loss: {:.4f}'.format(loss_f.item())
                        # info += '' if loss_r == 'none' else ' Reglarization: {:.4f}'.format(loss_r.item())
                        # info += ' | Total Loss: {:.6f}'.format(total_loss)
                        # self.logger.log_info(info)
                        self.logger.add_scalar(tag='train/loss', scalar_value=total_loss, global_step=self.step)

                pbar.update(1)

        print('training complete')
        if self.logger is not None:
            self.logger.log_info('Training done, time: {:.2f}'.format(time.time() - tic))

    def sample(self, num, size_every, shape=None, model_kwargs=None, cond_fn=None):
        if self.logger is not None:
            tic = time.time()
            self.logger.log_info('Begin to sample...')
        samples = np.empty([0, shape[0], shape[1]])
        num_cycle = -(-num // size_every)  # ceil(num / size_every): avoid over-generating a full batch

        # One unified progress bar across all cycles instead of one per batch.
        model = self.ema.ema_model
        steps_per_cycle = model.sampling_timesteps if model.fast_sampling else model.num_timesteps
        with tqdm(total=num_cycle * steps_per_cycle, desc='sampling') as pbar:
            for _ in range(num_cycle):
                sample = model.generate_mts(batch_size=size_every, model_kwargs=model_kwargs,
                                            cond_fn=cond_fn, pbar=pbar)
                samples = np.row_stack([samples, sample.detach().cpu().numpy()])
                torch.cuda.empty_cache()

        if self.logger is not None:
            self.logger.log_info('Sampling done, time: {:.2f}'.format(time.time() - tic))
        return samples

    def restore(self, raw_dataloader, shape=None, coef=1e-1, stepsize=1e-1, sampling_steps=50):
        if self.logger is not None:
            tic = time.time()
            self.logger.log_info('Begin to restore...')
        model_kwargs = {}
        model_kwargs['coef'] = coef
        model_kwargs['learning_rate'] = stepsize
        samples = np.empty([0, shape[0], shape[1]])
        reals = np.empty([0, shape[0], shape[1]])
        masks = np.empty([0, shape[0], shape[1]])

        for idx, (x, t_m) in enumerate(raw_dataloader):
            x, t_m = x.to(self.device), t_m.to(self.device)
            if sampling_steps == self.model.num_timesteps:
                sample = self.ema.ema_model.sample_infill(shape=x.shape, target=x*t_m, partial_mask=t_m,
                                                          model_kwargs=model_kwargs)
            else:
                sample = self.ema.ema_model.fast_sample_infill(shape=x.shape, target=x*t_m, partial_mask=t_m, model_kwargs=model_kwargs,
                                                               sampling_timesteps=sampling_steps)

            samples = np.row_stack([samples, sample.detach().cpu().numpy()])
            reals = np.row_stack([reals, x.detach().cpu().numpy()])
            masks = np.row_stack([masks, t_m.detach().cpu().numpy()])
        
        if self.logger is not None:
            self.logger.log_info('Imputation done, time: {:.2f}'.format(time.time() - tic))
        return samples, reals, masks
        # return samples

    def forward_sample(self, x_start, t_max=None):
       b, c, h = x_start.shape
       noise = torch.randn_like(x_start, device=self.device)
       high = self.model.num_timesteps if t_max is None else min(int(t_max), self.model.num_timesteps)
       t = torch.randint(0, high, (b,), device=self.device).long()
       x_t = self.model.q_sample(x_start=x_start, t=t, noise=noise).detach()
       return x_t, t

    @torch.no_grad()
    def eval_classifier(self, t_max=None, batch_size=256):
        """Evaluate the classifier on the held-out subject.

        Reports FoG recall, specificity and balanced accuracy rather than plain
        accuracy, because the data is imbalanced and plain accuracy is dominated
        by the majority ('normal') class. Inputs are noised exactly as in
        training (random t in [0, t_max)) so the metric reflects the
        noise-conditioned classifier the guidance actually uses.
        """
        ds = self.dataloader.dataset
        if not hasattr(ds, 'test_samples') or not hasattr(ds, 'test_labels'):
            return None
        device = self.device
        high = self.model.num_timesteps if t_max is None else min(int(t_max), self.model.num_timesteps)
        X = torch.from_numpy(ds.test_samples)
        Y = torch.from_numpy(ds.test_labels)

        was_training = self.classifier.training
        self.classifier.eval()
        tp = fn = tn = fp = 0
        for i in range(0, len(X), batch_size):
            x = X[i:i + batch_size].to(device)
            y = Y[i:i + batch_size].to(device)
            t = torch.randint(0, high, (x.shape[0],), device=device).long()
            x_t = self.model.q_sample(x_start=x, t=t, noise=torch.randn_like(x))
            pred = self.classifier(x_t, t).argmax(dim=1)
            tp += int(((pred == 1) & (y == 1)).sum())
            fn += int(((pred == 0) & (y == 1)).sum())
            tn += int(((pred == 0) & (y == 0)).sum())
            fp += int(((pred == 1) & (y == 0)).sum())
        if was_training:
            self.classifier.train()

        recall = tp / (tp + fn) if (tp + fn) > 0 else float('nan')
        spec = tn / (tn + fp) if (tn + fp) > 0 else float('nan')
        bal_acc = float(np.nanmean([recall, spec]))
        return {'fog_recall': recall, 'specificity': spec, 'bal_acc': bal_acc,
                'pos': tp + fn, 'neg': tn + fp}

    def train_classfier(self, classifier):
        device = self.device
        step = 0
        self.milestone_classifier = 0
        self.step_classifier = 0
        dataloader = self.dataloader
        dataloader.dataset.shift_period('test')
        dataloader = cycle(dataloader)

        self.classifier = classifier

        # Classifier training knobs (all optional, with safe defaults).
        sv = self.config['solver']
        #   classifier_t_max:     cap the diffusion timestep sampled for the
        #     classifier. The label is unrecoverable from near-pure-noise (high
        #     t) inputs, so training uniformly over [0, num_timesteps) floods the
        #     objective with contradictory gradients and stalls convergence.
        #     Restricting to lower t (e.g. 500) trains faster; set to None/the
        #     full range only if guidance is applied at high t too.
        #   classifier_lr:        5e-4 is too high for this noisy, class-weighted
        #     objective and makes the classifier collapse to the majority class.
        #   classifier_eval_cycle: how often to evaluate held-out FoG recall.
        #   classifier_max_epochs: classifier step budget; falls back to the
        #     diffusion budget (max_epochs) when unset.
        t_max      = sv.get('classifier_t_max', None)
        lr         = sv.get('classifier_lr', 1.0e-4)
        eval_cycle = sv.get('classifier_eval_cycle', self.save_cycle)
        num_steps  = sv.get('classifier_max_epochs', None) or self.train_num_steps
        self.opt_classifier = Adam(filter(lambda p: p.requires_grad, self.classifier.parameters()), lr=lr)

        # Class-balanced cross-entropy: the FoG training pool is heavily skewed
        # toward the 'normal' class (~6:1), which otherwise collapses the
        # classifier to always predicting the majority class. Weight each class
        # by inverse frequency so the rare freeze class contributes equally.
        class_weight = None
        labels = getattr(self.dataloader.dataset, 'labels', None)
        if labels is not None:
            labels = np.asarray(labels)
            num_classes = int(labels.max()) + 1
            counts = np.bincount(labels, minlength=num_classes).astype(np.float64)
            weights = counts.sum() / (num_classes * np.clip(counts, 1.0, None))
            class_weight = torch.tensor(weights, dtype=torch.float32, device=device)
            if self.logger is not None:
                self.logger.log_info(
                    'Classifier class counts {} -> weights {}'.format(
                        counts.astype(int).tolist(),
                        [round(float(w), 3) for w in weights],
                    ),
                    check_primary=False,
                )

        if self.logger is not None:
            tic = time.time()
            self.logger.log_info('{}: start training classifier...'.format(self.args.name), check_primary=False)

        with tqdm(initial=step, total=num_steps) as pbar:
            while step < num_steps:
                total_loss = 0.
                for _ in range(self.gradient_accumulate_every):
                    x, y = next(dataloader)
                    x, y = x.to(device), y.to(device)
                    x_t, t = self.forward_sample(x, t_max=t_max)
                    logits = classifier(x_t, t)
                    loss = F.cross_entropy(logits, y, weight=class_weight)
                    loss = loss / self.gradient_accumulate_every
                    loss.backward()
                    total_loss += loss.item()

                pbar.set_description(f'loss: {total_loss:.6f}')

                clip_grad_norm_(self.classifier.parameters(), 1.0)
                self.opt_classifier.step()
                self.opt_classifier.zero_grad()
                self.step_classifier += 1
                step += 1

                with torch.no_grad():
                    if self.step_classifier != 0 and self.step_classifier % self.save_cycle == 0:
                        self.milestone_classifier += 1
                        self.save_classifier(self.milestone_classifier)

                    if self.logger is not None and self.step_classifier % self.log_frequency == 0:
                        self.logger.add_scalar(tag='train/loss', scalar_value=total_loss, global_step=self.step_classifier)

                    if self.step_classifier % eval_cycle == 0:
                        metrics = self.eval_classifier(t_max=t_max)
                        if metrics is not None:
                            msg = ('classifier eval @ step {}: fog_recall {:.3f} '
                                   'specificity {:.3f} bal_acc {:.3f} (pos {}, neg {})').format(
                                       self.step_classifier, metrics['fog_recall'],
                                       metrics['specificity'], metrics['bal_acc'],
                                       metrics['pos'], metrics['neg'])
                            if self.logger is not None:
                                self.logger.log_info(msg, check_primary=False)
                                self.logger.add_scalar(tag='val/fog_recall',
                                                       scalar_value=metrics['fog_recall'],
                                                       global_step=self.step_classifier)
                                self.logger.add_scalar(tag='val/bal_acc',
                                                       scalar_value=metrics['bal_acc'],
                                                       global_step=self.step_classifier)
                            else:
                                print(msg)

                pbar.update(1)

        print('training complete')
        if self.logger is not None:
            self.logger.log_info('Training done, time: {:.2f}'.format(time.time() - tic))

        # return classifier

