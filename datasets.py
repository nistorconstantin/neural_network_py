from collections.abc import Callable
from dataclasses import dataclass

Dataset = list[tuple[list[float], list[float]]]
TargetFn = Callable[[list[float]], float]

ALL_4_INPUTS: list[list[float]] = [
    [float((i >> 3) & 1), float((i >> 2) & 1), float((i >> 1) & 1), float(i & 1)]
    for i in range(16)
]


@dataclass(frozen=True)
class BooleanFunctionSpec:
    name: str
    target_fn: TargetFn

    def build_dataset(self, inputs: list[list[float]] = ALL_4_INPUTS) -> Dataset:
        return [(x, [self.target_fn(x)]) for x in inputs]


class FunctionRegistry:
    def __init__(self, specs: list[BooleanFunctionSpec]) -> None:
        if not specs:
            raise ValueError("At least one boolean function spec is required.")
        self._specs: dict[str, BooleanFunctionSpec] = {spec.name: spec for spec in specs}
        self._order: list[str] = [spec.name for spec in specs]

    @property
    def names(self) -> list[str]:
        return list(self._order)

    def get_dataset(self, name: str) -> Dataset:
        spec = self._specs.get(name) or self._specs[self._order[0]]
        return spec.build_dataset()


def default_function_registry() -> FunctionRegistry:
    return FunctionRegistry(
        [
            BooleanFunctionSpec("XOR (Odd Parity)", lambda x: float(int(sum(x)) % 2)),
            BooleanFunctionSpec("XNOR (Even Parity)", lambda x: 1.0 if int(sum(x)) % 2 == 0 else 0.0),
            BooleanFunctionSpec("Majority (>=3 ones)", lambda x: 1.0 if sum(x) >= 3.0 else 0.0),
            BooleanFunctionSpec("Exact Two-Hot (==2 ones)", lambda x: 1.0 if int(sum(x)) == 2 else 0.0),
        ]
    )