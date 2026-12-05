from collections.abc import Callable
from typing import Protocol

from datasets import Dataset, FunctionRegistry
from neural_network import (
    Activation,
    BinaryCrossEntropyLoss,
    LeakyReLUActivation,
    LossFunction,
    MeanSquaredErrorLoss,
    NeuralNetwork,
    SigmoidActivation,
    TanhActivation,
)


def create_default_activations() -> dict[str, Callable[[], Activation]]:
    return {
        "Sigmoid": SigmoidActivation,
        "Tanh": TanhActivation,
        "LeakyReLU": lambda: LeakyReLUActivation(alpha=0.01),
    }


def create_default_losses() -> dict[str, Callable[[], LossFunction]]:
    return {
        "MSE": MeanSquaredErrorLoss,
        "BCE": BinaryCrossEntropyLoss,
    }


class TrainerController(Protocol):
    @property
    def total_epochs(self) -> int: ...
    def train_current(self) -> list[float]: ...
    def train_chunk(self, chunk_size: int = 250) -> list[float]: ...
    def reset_current(self) -> tuple[NeuralNetwork, list[float]]: ...
    def select_function(self, func_name: str) -> tuple[NeuralNetwork, list[float], Dataset]: ...
    def select_activation(self, activation_name: str) -> tuple[NeuralNetwork, list[float]]: ...
    def select_loss(self, loss_name: str) -> tuple[NeuralNetwork, list[float]]: ...
    def set_learning_rate(self, learning_rate: float) -> tuple[NeuralNetwork, list[float]]: ...


class TrainingSession:
    def __init__(
        self,
        registry: FunctionRegistry,
        layer_sizes: list[int],
        epochs: int = 30000,
        learning_rate: float = 0.5,
        seed: int = 42,
        activation_factories: dict[str, Callable[[], Activation]] | None = None,
        loss_factories: dict[str, Callable[[], LossFunction]] | None = None,
    ) -> None:
        if learning_rate <= 0.0:
            raise ValueError("learning_rate must be greater than 0.")
        if epochs <= 0:
            raise ValueError("epochs must be greater than 0.")

        self._registry = registry
        self._layer_sizes = list(layer_sizes)
        self._epochs = int(epochs)
        self._learning_rate = float(learning_rate)
        self._seed = seed

        self._activation_factories = activation_factories or create_default_activations()
        self._loss_factories = loss_factories or create_default_losses()

        self._current_function = registry.names[0]
        self._current_activation = next(iter(self._activation_factories.keys()))
        self._current_loss = next(iter(self._loss_factories.keys()))
        self._dataset: Dataset = registry.get_dataset(self._current_function)
        self.nn: NeuralNetwork = self._build_network()

    @property
    def total_epochs(self) -> int:
        return self._epochs

    @property
    def current_function(self) -> str:
        return self._current_function

    @property
    def current_activation(self) -> str:
        return self._current_activation

    @property
    def current_loss(self) -> str:
        return self._current_loss

    @property
    def learning_rate(self) -> float:
        return self._learning_rate

    @property
    def activation_names(self) -> list[str]:
        return list(self._activation_factories.keys())

    @property
    def loss_names(self) -> list[str]:
        return list(self._loss_factories.keys())

    @property
    def dataset(self) -> Dataset:
        return self._dataset

    def _build_network(self) -> NeuralNetwork:
        act_factory = self._activation_factories.get(
            self._current_activation,
            next(iter(self._activation_factories.values())),
        )
        loss_factory = self._loss_factories.get(
            self._current_loss,
            next(iter(self._loss_factories.values())),
        )
        return NeuralNetwork(
            self._layer_sizes,
            seed=self._seed,
            activation=act_factory(),
            loss_fn=loss_factory(),
        )

    def train_current(self) -> list[float]:
        return self.nn.train(
            self._dataset,
            epochs=self._epochs,
            learning_rate=self._learning_rate,
        )

    def train_chunk(self, chunk_size: int = 250) -> list[float]:
        return self.nn.train_steps(
            self._dataset,
            steps=chunk_size,
            learning_rate=self._learning_rate,
        )

    def reset_current(self) -> tuple[NeuralNetwork, list[float]]:
        self.nn = self._build_network()
        return self.nn, []

    def select_function(self, func_name: str) -> tuple[NeuralNetwork, list[float], Dataset]:
        self._current_function = func_name
        self._dataset = self._registry.get_dataset(func_name)
        self.nn = self._build_network()
        return self.nn, [], self._dataset

    def select_activation(self, activation_name: str) -> tuple[NeuralNetwork, list[float]]:
        if activation_name in self._activation_factories:
            self._current_activation = activation_name
        self.nn = self._build_network()
        return self.nn, []

    def select_loss(self, loss_name: str) -> tuple[NeuralNetwork, list[float]]:
        if loss_name in self._loss_factories:
            self._current_loss = loss_name
        self.nn = self._build_network()
        return self.nn, []

    def set_learning_rate(self, learning_rate: float) -> tuple[NeuralNetwork, list[float]]:
        if learning_rate <= 0.0:
            raise ValueError("learning_rate must be greater than 0.")
        self._learning_rate = float(learning_rate)
        self.nn = self._build_network()
        return self.nn, []