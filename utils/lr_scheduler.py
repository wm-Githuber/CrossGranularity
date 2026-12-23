from __future__ import annotations

from torch.optim.lr_scheduler import CosineAnnealingLR


def get_scheduler(optimizer, n_iter_per_epoch, args):
    if "cosine" in args.lr_scheduler:
        scheduler = CosineAnnealingLR(
            optimizer=optimizer,
            eta_min=args.min_lr,
            T_max=max(1, args.epochs * n_iter_per_epoch),
        )
    else:
        raise NotImplementedError(f"scheduler {args.lr_scheduler} not supported")
    return scheduler
