"""One LR policy for codec warmup, cosine decay and validation-plateau scaling."""
from math import cos, isfinite, pi


LR_DEFAULTS = dict(lr_schedule='cosine', warmup_steps=1000, min_lr=2e-5,
    lr_plateau=False, lr_plateau_patience=10, lr_plateau_factor=.5, lr_plateau_threshold=1e-4)
LEGACY_LR_DEFAULTS = LR_DEFAULTS | dict(lr_schedule='constant', warmup_steps=0, min_lr=0.)


def validate_lr_settings(data):
    if (data['lr_schedule'] not in ('constant', 'cosine') or data['warmup_steps'] < 0
            or data['lr_plateau_patience'] < 1 or not isfinite(data['min_lr']) or data['min_lr'] < 0
            or not 0 < data['lr_plateau_factor'] < 1
            or not 0 <= data['lr_plateau_threshold'] < 1
            or ((data['lr_schedule'] == 'cosine' or data['lr_plateau']) and data['min_lr'] > data['lr'])):
        raise ValueError('invalid learning-rate schedule, warmup, floor or plateau settings')


class CodecLRScheduler:
    """Schedule indexed by completed optimizer updates, never by empty batches.

    Plateau observes finite validation reconstruction losses after warmup. A
    relative improvement resets patience; otherwise N bad validations multiply
    the post-warmup curve by a factor, with a common absolute lower bound.
    """
    def __init__(self, data, total_steps):
        validate_lr_settings(data)
        if total_steps < 1 or (data['lr_schedule'] == 'cosine' and data['warmup_steps'] >= total_steps):
            raise ValueError('cosine duration must exceed warmup-steps')
        self.data = {k: data[k] for k in LR_DEFAULTS} | {'lr': data['lr']}
        self.total_steps = total_steps
        self.scale = 1.
        self.best = None
        self.bad_validations = 0
        self.reductions = 0

    def rate(self, completed_updates):
        d = self.data
        if completed_updates < d['warmup_steps']:
            return d['lr'] * (completed_updates + 1) / d['warmup_steps']
        base = d['lr']
        if d['lr_schedule'] == 'cosine':
            progress = min(1., max(0., (completed_updates - d['warmup_steps']) /
                                      max(1, self.total_steps - d['warmup_steps'] - 1)))
            base = d['min_lr'] + (base - d['min_lr']) * .5 * (1 + cos(pi * progress))
        floor = d['min_lr'] if d['lr_schedule'] == 'cosine' or d['lr_plateau'] else 0.
        return max(floor, base * self.scale)

    def apply(self, optimizer, completed_updates):
        rate = self.rate(completed_updates)
        for group in optimizer.param_groups:
            group['lr'] = rate
        return rate

    def observe(self, reconstruction, completed_updates):
        d = self.data
        if (not d['lr_plateau'] or completed_updates < d['warmup_steps']
                or reconstruction is None or not isfinite(reconstruction)):
            return False
        if self.best is None or reconstruction < self.best * (1 - d['lr_plateau_threshold']):
            self.best = float(reconstruction)
            self.bad_validations = 0
            return False
        self.bad_validations += 1
        if self.bad_validations < d['lr_plateau_patience']:
            return False
        self.bad_validations = 0
        old_scale, old_rate = self.scale, self.rate(completed_updates)
        self.scale *= d['lr_plateau_factor']
        if self.rate(completed_updates) >= old_rate:
            self.scale = old_scale
            return False
        self.reductions += 1
        return True

    def state_dict(self):
        return dict(version=1, data=dict(self.data), total_steps=self.total_steps,
                    scale=self.scale, best=self.best, bad_validations=self.bad_validations, reductions=self.reductions)

    def load_state_dict(self, state):
        if state is None:
            if self.data['lr_schedule'] != 'constant' or self.data['warmup_steps'] or self.data['lr_plateau']:
                raise ValueError('scheduled resume requires saved LR scheduler state')
            return
        if state['version'] != 1 or state['data'] != self.data:
            raise ValueError('LR scheduler settings differ from checkpoint')
        if self.data['lr_schedule'] == 'cosine' and state['total_steps'] != self.total_steps:
            raise ValueError('cosine resume requires the original total training duration')
        self.scale, self.best = state['scale'], state['best']
        self.bad_validations, self.reductions = state['bad_validations'], state['reductions']
