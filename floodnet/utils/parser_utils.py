import argparse


def get_parser():
    """Argument parser for training and inference configuration."""

    parser = argparse.ArgumentParser(description="Floodnet segmentation job arguments")

    parser.add_argument(
        "--total_epochs", default=15, type=int, help="Number of training epochs"
    )

    parser.add_argument(
        "--batch_size", default=8, type=int, help="Batch size for training"
    )

    parser.add_argument("--lr", default=1e-4, type=float, help="Learning rate")

    parser.add_argument(
        "--dl_workers",
        default=16,
        type=int,
        help="Number of data loading worker processes",
    )

    parser.add_argument("--save_model", default=0, type=int, help="Save Model")
    parser.add_argument("--visualise", default=0, type=int, help="Visualise")
    return parser
