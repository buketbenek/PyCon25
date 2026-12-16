import cv2
from glob import glob
from torch.utils.data import Dataset


class FloodnetSegmentationDataset(Dataset):
    """Custom Dataset for loading FloodNet image-mask pairs
    with transformations for semantic segmentation.
    """

    def __init__(self, rootdir, transformations=None):
        self.im_paths = sorted(
            glob(f"{rootdir}/images/*.jpg")
        )  # Load and sort all image file paths
        self.gt_paths = sorted(
            glob(f"{rootdir}/masks/*.png")
        )  # Load and sort all corresponding mask file paths
        self.transformations = transformations  # Store the transformation pipeline
        self.n_cls = 10  # Set the number of classes

        assert len(self.im_paths) == len(
            self.gt_paths
        )  # Ensure each image has a corresponding mask

    def __len__(self):
        return len(self.im_paths)

    def __getitem__(self, idx):
        im, gt = self.get_im_gt(self.im_paths[idx], self.gt_paths[idx])

        if self.transformations:
            im, gt = self.apply_transformations(im, gt)

        return im, gt

    def get_im_gt(self, im_path, gt_path):
        """Loads and returns the image and corresponding ground truth mask
        as RGB arrays.
        """
        return self.read_im(im_path), self.read_im(gt_path)

    def read_im(self, path):
        """Convert an image from BGR to RGB."""
        return cv2.cvtColor(cv2.imread(path, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)

    def apply_transformations(self, im, gt):
        """Applies transformations to the input image and mask
        and returns them as tensors.
        """
        transformed = self.transformations(image=im, mask=gt)
        return transformed["image"], transformed["mask"]
