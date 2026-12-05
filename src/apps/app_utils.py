import numpy as np

import torch
import torch.nn as nn


def update_lr(current_round: int, total_rounds, start_lr: float, end_lr: float):
    gamma = np.power(end_lr / start_lr, 1.0 / total_rounds)
    current_lr = start_lr * np.power(gamma, current_round)
    return current_lr, gamma

def cosine_decay_with_warmup(global_step,
                             learning_rate_base,
                             total_steps,
                             minimum_learning_rate,
                             warmup_learning_rate=0.0,
                             warmup_steps=0,
                             hold_base_rate_steps=0,):
    if total_steps <= warmup_steps + hold_base_rate_steps:
        import logging as _lg
        _lg.getLogger(__name__).warning(
            f'cosine_decay: warmup_steps={warmup_steps} + hold={hold_base_rate_steps} '
            f'>= total_steps={total_steps}; disabling warmup for this run.'
        )
        warmup_steps = 0
        warmup_learning_rate = 0.0
        hold_base_rate_steps = 0
    learning_rate = 0.5 * learning_rate_base * (1 + np.cos(
        np.pi *
        (global_step - warmup_steps - hold_base_rate_steps
         ) / float(total_steps - warmup_steps - hold_base_rate_steps)))
    if hold_base_rate_steps > 0:
        learning_rate = np.where(global_step > warmup_steps + hold_base_rate_steps,
                                 learning_rate, learning_rate_base)
    if warmup_steps > 0:
        if learning_rate_base < warmup_learning_rate:
            raise ValueError('learning_rate_base must be larger or equal to '
                             'warmup_learning_rate.')
        slope = (learning_rate_base - warmup_learning_rate) / warmup_steps
        warmup_rate = slope * global_step + warmup_learning_rate
        learning_rate = np.where(global_step < warmup_steps, warmup_rate,
                                 learning_rate)
    learning_rate = float(np.where(global_step > total_steps, 0.0, learning_rate))
    return max(minimum_learning_rate, learning_rate)

if __name__=='__main__':
    for ROUND in range(0,1000):
        print(ROUND, cosine_decay_with_warmup(ROUND,
            learning_rate_base=0.05,
            total_steps=1000,
            minimum_learning_rate=1e-3,
            warmup_learning_rate=0,
            warmup_steps=0,
            hold_base_rate_steps=0.))
