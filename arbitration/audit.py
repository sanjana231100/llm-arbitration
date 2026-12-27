import random
from threading import Lock

from .config import get_settings

ESCALATION_ALWAYS = "always"
ESCALATION_DISAGREEMENT = "disagreement"
ESCALATION_UNANIMOUS_AUDIT = "unanimous_audit"

_lock = Lock()
_rng: random.Random | None = None
_rng_injected = False
_active_seed: int | None | object = object()


def resolve_unanimous_audit_rate(rate: float | None = None) -> float:
    resolved = get_settings().unanimous_audit_rate if rate is None else rate
    try:
        value = float(resolved)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"unanimous_audit_rate must be a float in [0.0, 1.0], got {resolved!r}"
        ) from exc
    if value != value or value < 0.0 or value > 1.0:
        raise ValueError(
            f"unanimous_audit_rate must be in [0.0, 1.0], got {resolved!r}"
        )
    return value


def set_audit_rng(rng: random.Random | None) -> None:
    """Inject an RNG for tests. Pass None to use the configured seed again."""
    global _rng, _rng_injected, _active_seed
    with _lock:
        _rng = rng
        _rng_injected = rng is not None
        if rng is None:
            _active_seed = object()


def reset_audit_rng() -> None:
    set_audit_rng(None)


def get_audit_rng() -> random.Random:
    global _rng, _active_seed
    with _lock:
        if _rng_injected and _rng is not None:
            return _rng
        seed = get_settings().audit_seed
        if _rng is None or _active_seed != seed:
            _rng = random.Random(seed) if seed is not None else random.Random()
            _active_seed = seed
        return _rng


def should_audit_unanimous(rate: float, rng: random.Random | None = None) -> bool:
    """Return True when a unanimous critic verdict should still go to the adjudicator."""
    resolved = resolve_unanimous_audit_rate(rate)
    if resolved <= 0.0:
        return False
    if resolved >= 1.0:
        return True
    draw = (rng if rng is not None else get_audit_rng()).random()
    return draw < resolved
