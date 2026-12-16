import os
import time

import torch
from torch.utils.data import Dataset, DataLoader
from torch.utils.data.distributed import DistributedSampler

import albumentations as A
from albumentations.pytorch import ToTensorV2
import segmentation_models_pytorch as smp

from utils.parser_utils import get_parser
from utils.ddp_utils import setup, cleanup, log_ddp_environment
from utils.data_utils import FloodnetSegmentationDataset
from utils.train_infer_utils import Trainer


def get_transforms(image_size=(256, 256), mean=None, std=None):
    """Creates basic image transforms for resizing and normalisation."""

    mean = mean or [0.485, 0.456, 0.406]
    std = std or [0.229, 0.224, 0.225]
    image_height, image_width = image_size

    return A.Compose(
        [
            A.Resize(image_height, image_width),
            A.Normalize(mean=mean, std=std),
            ToTensorV2(transpose_mask=True),
        ]
    )


def load_dataset(root_dir: str, transforms):
    """Loads FloodNet datasets with transformations applied."""

    train_ds = FloodnetSegmentationDataset(os.path.join(root_dir, "train"), transforms)
    val_ds = FloodnetSegmentationDataset(os.path.join(root_dir, "val"), transforms)
    test_ds = FloodnetSegmentationDataset(os.path.join(root_dir, "test"), transforms)
    return train_ds, val_ds, test_ds


def prepare_dataloader(dataset: Dataset, batch_size: int, num_workers: int):
    """Wraps dataset in DataLoader with DistributedSampler."""

    sampler = DistributedSampler(dataset)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=True,
        shuffle=False,
        sampler=sampler,
    )
    return loader, sampler


def run(
    total_epochs: int,
    batch_size: int,
    lr: float,
    dl_workers: int,
    save_model: int,
    visualise: int,
):
    """Main function to coordinate distributed training: setup, training, inference and cleanup."""

    setup()
    log_ddp_environment()

    # Load dataset and prepare dataloader
    transformations = get_transforms()
    train_ds, val_ds, test_ds = load_dataset(
        "/project/home/pxxxxxx/FloodNet-Supervised_v1.0", transformations
    )
    tr_dl, train_sampler = prepare_dataloader(
        dataset=train_ds, batch_size=batch_size, num_workers=dl_workers
    )
    val_dl, val_sampler = prepare_dataloader(
        dataset=val_ds, batch_size=batch_size, num_workers=dl_workers
    )
    test_dl = DataLoader(test_ds, batch_size=batch_size, num_workers=dl_workers)

    # Define the model architecture, loss function and optimiser for training.
    model_arch = smp.Unet
    loss_fn = torch.nn.CrossEntropyLoss()
    optimizer_class = torch.optim.AdamW

    # Initialise the Trainer class
    trainer = Trainer(
        model_arch=model_arch,
        loss_fn=loss_fn,
        optimizer_class=optimizer_class,
        batch_size=batch_size,
        lr=lr,
        n_cls=train_ds.n_cls,
        tr_dl=tr_dl,
        val_dl=val_dl,
        train_sampler=train_sampler,
        val_sampler=val_sampler,
        save_model=save_model,
        visualise=visualise,
    )

    train_time = time.time()
    # Train the model
    trainer.train_valid(total_epochs)
    print("Total Train time = ", (time.time() - train_time) / 60, " minutes")

    if trainer.global_rank == 0:
        model_path = os.path.join("saved_models", "best_model.pt")
        if os.path.exists(model_path):
            trainer.model.module.load_state_dict(
                torch.load(model_path, map_location="cuda:" + str(trainer.local_rank))
            )

            infer_time = time.time()
            # Run inference
            images, gts, preds = trainer.inference(test_dl)
            print(
                "Total Inference time = ", (time.time() - infer_time) / 60, " minutes"
            )
        else:
            print(f"Best model not found at {model_path}. Skipping inference.")

    cleanup()


if __name__ == "__main__":
    parser = get_parser()
    args = parser.parse_args()

    run(
        total_epochs=args.total_epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        dl_workers=args.dl_workers,
        save_model=args.save_model,
        visualise=args.visualise,
    )
