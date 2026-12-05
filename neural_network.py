from collections.abc import Sequence
from dataclasses import dataclass
import math
import random
from typing import Protocol

Dataset = Sequence[tuple[Sequence[float], Sequence[float]]]


class Activation(Protocol):
    def forward(self, z: float) -> float: ...
    def derivative_from_output(self, output: float) -> float: ...


class LossFunction(Protocol):
    def compute(self, predicted: Sequence[float], target: Sequence[float]) -> float: ...
    def output_gradient(self, predicted_val: float, target_val: float) -> float: ...


class TrainingLoop(Protocol):
    def run(
        self,
        network: "NeuralNetwork",
        dataset: Dataset,
        epochs: int,
        learning_rate: float,
    ) -> list[float]: ...

    def step(
        self,
        network: "NeuralNetwork",
        dataset: Dataset,
        steps: int,
        learning_rate: float,
    ) -> list[float]: ...


class SigmoidActivation:
    def forward(self, z: float) -> float:
        if z >= 0.0:
            return 1.0 / (1.0 + math.exp(-z))
        exp_z = math.exp(z)
        return exp_z / (1.0 + exp_z)

    def derivative_from_output(self, output: float) -> float:
        return output * (1.0 - output)


class TanhActivation:
    def forward(self, z: float) -> float:
        return math.tanh(z)

    def derivative_from_output(self, output: float) -> float:
        return 1.0 - output * output


@dataclass(frozen=True)
class LeakyReLUActivation:
    alpha: float = 0.01

    def forward(self, z: float) -> float:
        return z if z > 0.0 else self.alpha * z

    def derivative_from_output(self, output: float) -> float:
        return 1.0 if output > 0.0 else self.alpha


class MeanSquaredErrorLoss:
    def compute(self, predicted: Sequence[float], target: Sequence[float]) -> float:
        if not predicted:
            return 0.0
        total = sum((p - t) ** 2 for p, t in zip(predicted, target))
        return total / len(predicted)

    def output_gradient(self, predicted_val: float, target_val: float) -> float:
        return 2.0 * (predicted_val - target_val)


class BinaryCrossEntropyLoss:
    def __init__(self, eps: float = 1e-12) -> None:
        self._eps = eps

    def compute(self, predicted: Sequence[float], target: Sequence[float]) -> float:
        if not predicted:
            return 0.0
        total = 0.0
        for p, t in zip(predicted, target):
            clamped = max(self._eps, min(1.0 - self._eps, p))
            total += -(t * math.log(clamped) + (1.0 - t) * math.log(1.0 - clamped))
        return total / len(predicted)

    def output_gradient(self, predicted_val: float, target_val: float) -> float:
        clamped = max(self._eps, min(1.0 - self._eps, predicted_val))
        return (clamped - target_val) / (clamped * (1.0 - clamped))


class Neuron:
    def __init__(
        self,
        num_inputs: int,
        activation: Activation,
        rng: random.Random,
    ) -> None:
        self.activation = activation
        self.weights: list[float] = [rng.uniform(-1.0, 1.0) for _ in range(num_inputs)]
        self.bias: float = rng.uniform(-1.0, 1.0)
        self.last_output: float = 0.0
        self.last_inputs: list[float] = []
        self.delta: float = 0.0

    def forward(self, inputs: Sequence[float]) -> float:
        input_list = list(inputs)
        self.last_inputs = input_list
        z = self.bias + sum(w * x for w, x in zip(self.weights, input_list))
        self.last_output = self.activation.forward(z)
        return self.last_output

    def apply_gradient(self, learning_rate: float) -> None:
        for idx in range(len(self.weights)):
            self.weights[idx] -= learning_rate * self.delta * self.last_inputs[idx]
        self.bias -= learning_rate * self.delta


class Layer:
    def __init__(
        self,
        num_inputs: int,
        num_neurons: int,
        activation: Activation,
        rng: random.Random,
    ) -> None:
        self.neurons: list[Neuron] = [
            Neuron(num_inputs=num_inputs, activation=activation, rng=rng)
            for _ in range(num_neurons)
        ]

    def forward(self, inputs: Sequence[float]) -> list[float]:
        return [neuron.forward(inputs) for neuron in self.neurons]


class BatchGradientDescentLoop:
    def __init__(self, loss_fn: LossFunction) -> None:
        self._loss_fn = loss_fn

    def run(
        self,
        network: "NeuralNetwork",
        dataset: Dataset,
        epochs: int,
        learning_rate: float,
    ) -> list[float]:
        return self.step(
            network=network,
            dataset=dataset,
            steps=epochs,
            learning_rate=learning_rate,
        )

    def step(
        self,
        network: "NeuralNetwork",
        dataset: Dataset,
        steps: int,
        learning_rate: float,
    ) -> list[float]:
        losses: list[float] = []
        sample_count = max(1, len(dataset))
        for _ in range(max(0, steps)):
            epoch_loss = 0.0
            for inputs, targets in dataset:
                outputs = network.predict(inputs)
                epoch_loss += self._loss_fn.compute(outputs, targets)
                network.backward_and_step(
                    targets=targets,
                    loss_fn=self._loss_fn,
                    learning_rate=learning_rate,
                )
            losses.append(epoch_loss / sample_count)
        return losses


class NeuralNetwork:
    def __init__(
        self,
        layer_sizes: Sequence[int],
        seed: int | None = None,
        activation: Activation | None = None,
        loss_fn: LossFunction | None = None,
        training_loop: TrainingLoop | None = None,
    ) -> None:
        if len(layer_sizes) < 2:
            raise ValueError("layer_sizes must contain at least input and output layer sizes.")

        self._rng = random.Random(seed)
        self.activation: Activation = activation if activation is not None else SigmoidActivation()
        self.loss_fn: LossFunction = loss_fn if loss_fn is not None else MeanSquaredErrorLoss()
        self.training_loop: TrainingLoop = (
            training_loop
            if training_loop is not None
            else BatchGradientDescentLoop(self.loss_fn)
        )

        self.layers: list[Layer] = []
        for idx in range(1, len(layer_sizes)):
            self.layers.append(
                Layer(
                    num_inputs=layer_sizes[idx - 1],
                    num_neurons=layer_sizes[idx],
                    activation=self.activation,
                    rng=self._rng,
                )
            )

    def predict(self, inputs: Sequence[float]) -> list[float]:
        activations = list(inputs)
        for layer in self.layers:
            activations = layer.forward(activations)
        return activations

    def backward_and_step(
        self,
        targets: Sequence[float],
        loss_fn: LossFunction,
        learning_rate: float,
    ) -> None:
        num_layers = len(self.layers)
        if num_layers == 0:
            return

        output_layer = self.layers[-1]
        for neuron_idx, neuron in enumerate(output_layer.neurons):
            grad_loss = loss_fn.output_gradient(neuron.last_output, targets[neuron_idx])
            grad_act = neuron.activation.derivative_from_output(neuron.last_output)
            neuron.delta = grad_loss * grad_act

        for layer_idx in range(num_layers - 2, -1, -1):
            current_layer = self.layers[layer_idx]
            next_layer = self.layers[layer_idx + 1]

            for src_idx, neuron in enumerate(current_layer.neurons):
                downstream_error = sum(
                    next_neuron.delta * next_neuron.weights[src_idx]
                    for next_neuron in next_layer.neurons
                )
                grad_act = neuron.activation.derivative_from_output(neuron.last_output)
                neuron.delta = downstream_error * grad_act

        for layer in self.layers:
            for neuron in layer.neurons:
                neuron.apply_gradient(learning_rate)

    def train(
        self,
        dataset: Dataset,
        epochs: int = 30000,
        learning_rate: float = 0.5,
    ) -> list[float]:
        return self.training_loop.run(
            network=self,
            dataset=dataset,
            epochs=epochs,
            learning_rate=learning_rate,
        )

    def train_steps(
        self,
        dataset: Dataset,
        steps: int = 250,
        learning_rate: float = 0.5,
    ) -> list[float]:
        return self.training_loop.step(
            network=self,
            dataset=dataset,
            steps=steps,
            learning_rate=learning_rate,
        )