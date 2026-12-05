import logging

import torch

from ..utils import normalize_sparse_pattern

logger = logging.getLogger(__name__)


def _to_int_timestep(timestep):
    if timestep is None:
        return None
    if torch.is_tensor(timestep):
        if timestep.numel() == 0:
            return None
        return int(
            timestep.item() if timestep.numel() == 1 else timestep.reshape(-1)[0].item()
        )
    return int(timestep)


def _normalize_attention_mode(sparsity_type):
    normalized = normalize_sparse_pattern(sparsity_type)
    if normalized not in {"dense", "tra"}:
        raise ValueError(f"Unsupported sparsity_type: {sparsity_type}")
    return normalized


def should_compute_entropy_on_final_dense_step(numeral_timestep, dense_timestep):
    timestep_value = _to_int_timestep(numeral_timestep)
    if timestep_value is None or dense_timestep is None or dense_timestep <= 0:
        return False
    return timestep_value == int(dense_timestep) - 1


NUMERAL_TIMESTEP_STATE = {
    "value": 0,
}


def set_current_numeral_timestep(step):
    NUMERAL_TIMESTEP_STATE["value"] = int(step)


def get_current_numeral_timestep(default=0):
    value = NUMERAL_TIMESTEP_STATE.get("value", default)
    try:
        return int(value)
    except Exception:
        return int(default)


def resolve_numeral_timestep(numeral_timestep=None):
    if numeral_timestep is None:
        return get_current_numeral_timestep()
    if torch.is_tensor(numeral_timestep):
        if numeral_timestep.numel() == 0:
            return get_current_numeral_timestep()
        return int(
            numeral_timestep.item()
            if numeral_timestep.numel() == 1
            else numeral_timestep.reshape(-1)[0].item()
        )
    return int(numeral_timestep)


def configure_numeral_timestep_tracking(pipe, initial_step=0):
    set_current_numeral_timestep(initial_step)
    scheduler = getattr(pipe, "scheduler", None)
    if scheduler is None:
        return
    if getattr(scheduler, "_tra_timestep_wrapped", False):
        return

    original_step = scheduler.step

    def tracked_step(*args, **kwargs):
        result = original_step(*args, **kwargs)
        set_current_numeral_timestep(get_current_numeral_timestep() + 1)
        return result

    scheduler.step = tracked_step
    scheduler._tra_timestep_wrapped = True
