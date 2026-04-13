from dataclasses import dataclass, field


@dataclass(frozen=True)
class TaskSpec:
    name: str
    dataset: str
    model_name: str
    quantization: str
    input_size: int
    num_classes: int
    batch_size: int
    epochs: int
    model_kwargs: dict = field(default_factory=dict)

    @property
    def run_slug(self) -> str:
        return f"{self.dataset}_{self.model_name}"


TASKS = {
    "mnist_mlp_binary": TaskSpec(
        name="mnist_mlp_binary",
        dataset="mnist",
        model_name="mnist_mlp_binary",
        quantization="binary",
        input_size=28,
        num_classes=10,
        batch_size=64,
        epochs=50,
    ),
    "mnist_lenet5_binary": TaskSpec(
        name="mnist_lenet5_binary",
        dataset="mnist",
        model_name="lenet5_binary",
        quantization="binary",
        input_size=32,
        num_classes=10,
        batch_size=64,
        epochs=50,
    ),
    "mnist_mlp_ternary": TaskSpec(
        name="mnist_mlp_ternary",
        dataset="mnist",
        model_name="mnist_mlp_ternary",
        quantization="ternary",
        input_size=28,
        num_classes=10,
        batch_size=64,
        epochs=50,
    ),
    "mnist_lenet5_ternary": TaskSpec(
        name="mnist_lenet5_ternary",
        dataset="mnist",
        model_name="lenet5_ternary",
        quantization="ternary",
        input_size=32,
        num_classes=10,
        batch_size=64,
        epochs=50,
    ),
    "cifar10_resnet_binary": TaskSpec(
        name="cifar10_resnet_binary",
        dataset="cifar10",
        model_name="resnet_binary",
        quantization="binary",
        input_size=32,
        num_classes=10,
        batch_size=32,
        epochs=30,
        model_kwargs={"depth": 18},
    ),
    "cifar10_resnet_ternary": TaskSpec(
        name="cifar10_resnet_ternary",
        dataset="cifar10",
        model_name="resnet_ternary",
        quantization="ternary",
        input_size=32,
        num_classes=10,
        batch_size=32,
        epochs=30,
        model_kwargs={"depth": 18},
    ),
}
