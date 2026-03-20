import argparse
from dataclasses import dataclass
from typing import List, Tuple

@dataclass
class ModelConfig:
    """
    Class to hold model and training hyperparameters for Google Colab
    """

    # Basic Framework
    mode: str = "both"
    dataset: str = "mnist"
    model: str = "mlp"
    device: str = "cpu"  # Can pass "gpu" or "cuda"

    # MLP Architecture params
    # Use field(default_factory=...) for mutable defaults like lists
    hidden_sizes: List[int] = field(default_factory=lambda: [512, 256, 128])
    activation: str = "relu"
    use_batch_norm: bool = False
    dropout_ratio: float = 0.3

    # Training params
    epochs: int = 10
    batch_size: int = 64
    lr: float = 1e-3
    lr_scheduler: str = "none"
    weight_decay: float = 1e-4
    l1_coeff: float = 0.0
    label_smoothing: float = 0.0

    # Homework specific
    homework_number: int = 1
    homework_sec_num: int = 1
    homework2_p1_option: int = 1

    # System / Dataloader
    num_workers: int = 2
    num_classes: int = 10
    seed: int = 42
    data_dir: str = "./data"
    save_path: str = "best_model.pth"
    log_interval: int = 100

    # Dataset params (Computed automatically, so we set init=False to exclude them from the constructor)
    input_size: int = field(init=False)
    mean: Tuple[float, ...] = field(init=False)
    std: Tuple[float, ...] = field(init=False)

    def __post_init__(self):
        """
        This runs automatically immediately after __init__.
        We use it to set up dataset-specific parameters.
        """
        # Check and configure dataset variables
        if self.dataset == "mnist":
            self.input_size = 784          # 1 × 28 × 28
            self.mean = (0.1307,)
            self.std  = (0.3081,)
        elif self.dataset == "cifar10":
            self.input_size = 3072         # 3 × 32 × 32
            self.mean = (0.4914, 0.4822, 0.4465)
            self.std  = (0.2023, 0.1994, 0.2010)
        else:
            raise ValueError(f"Unsupported dataset: {self.dataset}. Choose 'mnist' or 'cifar10'.")

        # Automatically handle device naming formatting
        if self.device == "gpu":
            self.device = "cuda"
    


def get_params() -> ModelConfig:
    """
    Parses arguments and returns a ModelConfig object.
    """
    parser = argparse.ArgumentParser(description="CS515 HW1a: MNIST MLP")

    # Basic Framework
    parser.add_argument("--mode", choices=["train", "test", "both"], default="both")
    parser.add_argument("--dataset",   choices=["mnist", "cifar10"],      default="mnist")
    parser.add_argument("--model",     choices=["mlp", "cnn", "vgg", "resnet"], default="mlp")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--device",    type=str,   default="cpu")
    parser.add_argument("--homework2_p1_option", type=int, default=1, help="Choose 1 for Resize & Freeze, or 2 for Modify & Fine-tune.")
    
    parser.add_argument("--homework_number", type=int, default=1, help="The homework number")
    parser.add_argument("--homework_sec_num", type=int, default=1)
    parser.add_argument(
        "--hidden_sizes", 
        type=int, 
        nargs="+", 
        default=[512, 256, 128],
        help="List of hidden layer widths"
    )

    parser.add_argument("--label_smoothing", type=float, default=0.0, 
                        help="Label smoothing factor (e.g., 0.1). 0.0 means no smoothing.")
    
    parser.add_argument("--activation", choices=["relu", "gelu"], default="relu", 
                        help="Activation function")
    parser.add_argument("--dropout", type=float, default=0.3, 
                        help="Dropout ratio for regularization")
    parser.add_argument("--use_bn", action="store_true", 
                        help="Whether to use Batch Normalization") 
    parser.add_argument("--l1_coeff", type=float, default=0.0, 
                        help="Coefficient for L1 regularization ")
    parser.add_argument("--scheduler", choices=["step", "cosine", "none"], default="none",
                        help="LR scheduler method")

    args = parser.parse_args()

    # check the dataset
    if args.dataset == "mnist":
        input_size = 784          # 1 × 28 × 28
        mean, std  = (0.1307,), (0.3081,)
    else:                         # cifar10
        input_size = 3072         # 3 × 32 × 32
        mean       = (0.4914, 0.4822, 0.4465)
        std        = (0.2023, 0.1994, 0.2010)


    # Return the Dataclass 
    return ModelConfig(
        dataset=args.dataset,
        mean=mean,
        std=std,
        model=args.model,
        input_size=input_size,
        hidden_sizes=args.hidden_sizes, 
        activation=args.activation,
        use_batch_norm=args.use_bn,
        dropout_ratio=args.dropout,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        weight_decay=1e-4,
        lr_scheduler=args.scheduler,
        l1_coeff=args.l1_coeff,
        device="cuda" if args.device == "gpu" else "cpu",
        mode=args.mode,
        homework2_p1_option = args.homework2_p1_option,
        label_smoothing=args.label_smoothing,
        homework_sec_num = args.homework_sec_num,
        homework_number= args.homework_number
    )