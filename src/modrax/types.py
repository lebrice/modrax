from collections.abc import Sequence
from dataclasses import dataclass

type Shape = Sequence[int]


@dataclass(frozen=True)
class Config:
    pass
