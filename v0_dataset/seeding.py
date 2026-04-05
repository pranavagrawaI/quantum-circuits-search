from __future__ import annotations

import hashlib
import json
from typing import Any

import numpy as np


def _normalize_token(token: Any) -> Any:
    if isinstance(token, (str, int, float, bool)) or token is None:
        return token
    if isinstance(token, (list, tuple)):
        return [_normalize_token(item) for item in token]
    if isinstance(token, dict):
        return {
            str(key): _normalize_token(value)
            for key, value in sorted(token.items(), key=lambda item: str(item[0]))
        }
    return str(token)


def derive_seed(global_seed: int, *tokens: Any) -> int:
    payload = json.dumps(
        {
            "global_seed": int(global_seed),
            "tokens": [_normalize_token(token) for token in tokens],
        },
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    digest = hashlib.sha256(payload).digest()
    return int.from_bytes(digest[:8], "big") & ((1 << 63) - 1)


def derive_rng(global_seed: int, *tokens: Any) -> np.random.Generator:
    return np.random.default_rng(derive_seed(global_seed, *tokens))


def seed_derivation_recipe() -> dict[str, Any]:
    return {
        "algorithm": "sha256(global_seed,tokens)->uint63",
        "token_normalization": "json-stable",
    }
