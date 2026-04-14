import argparse
from dataclasses import dataclass, field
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

    # Homework2 specific
    homework_number: int = 1
    homework_sec_num: int = 1
    homework2_p1_option: int = 1

    # System / Dataloader
    num_workers: int = 2
    num_classes: int = 10
    seed: int = 42
    data_dir: str = "./data"
    cifar_c_dir: str = "./data/CIFAR-10-C" 
    save_path: str = ""
    log_interval: int = 100

    pretrained: bool = True
    # Corruption types for Robustness Benchmarking
    corruptions: List[str] = field(default_factory=lambda: [
        'gaussian_noise', 'shot_noise', 'impulse_noise', 'defocus_blur',
        'glass_blur', 'motion_blur', 'zoom_blur', 'snow', 'frost', 'fog',
        'brightness', 'contrast', 'elastic_transform', 'pixelate', 'jpeg_compression'
    ])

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
            self.input_size = 784        
            self.mean = (0.1307,)
            self.std  = (0.3081,)
        elif self.dataset == "cifar10":
            self.input_size = 3072        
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
    parser = argparse.ArgumentParser(description="CS515 HW2: CIFAR-10 Robustness")

    parser.add_argument("--model", choices=["mlp", "cnn", "vgg", "resnet", "mobilenet"], default="cnn")
    parser.add_argument("--save_path", type=str, default="best_model.pth", help="Path to the saved .pth model weights")
    
    # Basic Framework - UPDATED to include train_augmix and test_clean
    parser.add_argument("--mode", choices=["train", "test", "both", "test_corrupted", "train_augmix", "test_clean", "test_adv"], default="both")
    parser.add_argument("--dataset",   choices=["mnist", "cifar10"],      default="mnist")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--device",    type=str,   default="cpu")
    
    # Paths
    parser.add_argument("--data_dir", type=str, default="./data", help="Path to standard datasets")
    parser.add_argument("--cifar_c_dir", type=str, default="./data/CIFAR-10-C", help="Path to CIFAR-10-C dataset")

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

    parser.add_argument('--pretrained', action='store_true', help='Load default ImageNet weights for the model skeleton')
    parser.add_argument("--label_smoothing", type=float, default=0.0, 
                        help="Label smoothing factor (e.g., 0.1). 0.0 means no smoothing.")
    
    parser.add_argument("--activation", choices=["relu", "gelu"], default="relu", 
                        help="Activation function")
    parser.add_argument("--dropout", type=float, default=0.3, 
                        help="Dropout ratio for regularization")
    parser.add_argument("--use_bn", action="store_true", 
                        help="Whether to use Batch Normalization") 
    parser.add_argument("--l1_coeff", type=float, default=0.0, 
                        help="Coefficient for L1 regularization")
    parser.add_argument("--scheduler", choices=["step", "cosine", "none"], default="none",
                        help="LR scheduler method")

    args = parser.parse_args()

    
    # Return the Dataclass 
    return ModelConfig(
        dataset=args.dataset,
        model=args.model,
        save_path=args.save_path,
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
        device=args.device, # Let main.py and post_init handle specific device logic
        mode=args.mode,
        data_dir=args.data_dir,
        cifar_c_dir=args.cifar_c_dir,
        homework2_p1_option=args.homework2_p1_option,
        label_smoothing=args.label_smoothing,
        homework_sec_num=args.homework_sec_num,
        homework_number=args.homework_number,
        pretrained=args.pretrained # <-- ADDED THIS!
    )