import random
import string
from functools import lru_cache


@lru_cache(maxsize=64)
def _random_strings(n: int, seed: int, prefix: str, min_len: int, max_len: int) -> tuple[str, ...]:
    rng = random.Random(seed)
    alphabet = string.ascii_lowercase + string.digits + "./-_"
    out: set[str] = set()
    while len(out) < n:
        out.add(prefix + "".join(rng.choices(alphabet, k=rng.randint(min_len, max_len))))
    return tuple(sorted(out))


def random_strings(n: int, seed: int, prefix: str = "", min_len: int = 5, max_len: int = 20) -> list[str]:
    """n distinct random strings; different prefixes keep pools disjoint."""
    return list(_random_strings(n, seed, prefix, min_len, max_len))
