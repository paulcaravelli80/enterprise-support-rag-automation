from __future__ import annotations

import math
import re
import zlib
from typing import Callable

Vector = list[float]
Embedder = Callable[[str], Vector]

_STOPWORDS = frozenset(
    "a an and are after as at be by do for from how i if in is it my of on or the then to what "
    "with within you your that this was not can".split()
)
