# Floodnet Semantic Segmentation

This example illustrates semantic segmantation on the [the Floodnet dataset](https://github.com/BinaLab/FloodNet-Supervised_v1.0). The FloodNet dataset is a collection of high-resolution aerial images for post-flood scene understanding captured by quadcopters after Hurricane Harvey in Texas. 
It was specifically designed for post-flood scene understanding and flood management. 

It contains 2343 high-resolution images and their segmentation masks. It is divided into training (~60%), validation (~20%), and test (~20%) sets.
There are 10 classes: Background, Flooded building, Non-flooded building, Flooded road, Nonflooded road, Water, Tree, Vehicle, Pool, Grass.

The full data can be downloaded here:
https://drive.google.com/drive/folders/1leN9eWVQcvWDVYwNb2GCo5ML_wBEycWD.


# Simple Workflow

## Prepare Data

The dataset is loaded with a transformation pipeline: normalisation and resizing transforms.
Update the dataset path in the **Line 73** to point to the dataset location. It is available under the current project directory.

## Choose Model

The default model architecture is `Unet` from `Segmentation Models PyTorch (SMP)`
, but this can easily be extended or replaced in `run.py`. For example, to use `DeepLabv3Plus`, change:

```sh
model_arch = smp.DeepLabV3Plus
```
If you're using `DeepLabv3Plus`, you also need to update the model instantiation in `train_infer_utils` to include the encoder configuration:

```sh
self.model = model_arch(
    encoder_name='resnet50',
    encoder_weights='imagenet',
    in_channels=3,
    classes=n_cls
).to(self.local_rank)
```
This ensures the model is initialized with a proper encoder and number of output classes.

All models are initialized with classes=10 for FloodNet.

## Train and Validate Model

The model is trained and validated over multiple epochs using a distributed training setup. For each epoch, the training and validation pipelines compute loss and evaluate segmentation quality using key metrics such as Pixel Accuracy (PA) and mean Intersection over Union (mIoU). These metrics are essential to evaluate how well your model is performing across different flood-related classes.

The metrics are logged and averaged across batches and GPUs to provide a consistent view of performance. After each validation phase, the code checks for improvements in validation loss using an early stopping mechanism, which halts training if the model doesn't improve over 3 epochs. This helps prevent overfitting and saves computation. The best-performing model (based on validation loss) is optionally saved for later inference.

## Run Inference and Visualisation

If the model converged and improved during training, the best checkpoint is saved and inference is performed using this model. If training did not converge based on early stopping criteria, no model is saved and inference is skipped. Inference metrics printed are Pixel Accuracy (PA) and Mean Intersection over Union (mIoU). These metrics are averaged over all test batches, providing a summary of the model’s generalisation performance on unseen data.

Optionally, predictions from the test set will be saved as a grid of images. This will show:

* The original RGB input
* Ground Truth mask
* Predicted segmentation mask

# Running the example

We suggest you to run the example on Meluxina. The dataset is available in `/project/home/pxxxxxx` folder. 
To create a new Python virtual environment with the `requirements.txt` in this folder:


```sh
salloc -A pxxxxxx -t 01:00:00 -p gpu --qos default -N 1 srun --mpi=none --pty bash -l
module load env/release/latest Python/3.13.1-GCCcore-14.2.0 CUDA/12.8.0
python -m venv .flvenv
source .flvenv/bin/activate
pip install -r requirements.txt
```

# Profile with NVIDIA Nsight Systems:

Run `run.py` using `torchrun` interactively for a few epochs to observe training and metrics. Since the model is relatively large and training is time-consuming, we recommend running it with 4 GPUs. Profile the training process for 2 epochs using NVIDIA Nsight Systems:

```sh
salloc -A pxxxxxx -t 01:00:00 -p gpu --qos default -N 1 srun --mpi=none --pty bash -l
module load env/release/latest Python/3.13.1-GCCcore-14.2.0 CUDA/12.8.0
source .venv/bin/activate
nsys profile -t cuda  -o ./profiler_output --stats=true --force-overwrite=true  torchrun --nproc_per_node=4 --nnodes=1 run.py --total_epochs 2
```

This command will print a summary of profiling statistics directly such as CUDA kernel execution times, memory transfers and other GPU activity metrics in the terminal once execution complete. It will also generate and save a profiling report as `profiler_output.sqlite` and a summary stats file `profiler_output.nsys-rep`. You can view the detailed timeline and performance analysis using NVIDIA Nsight Systems GUI by opening the `.nsys-rep` file. You can download the Nsight Systems GUI from the [NVIDIA Developer website](https://developer.nvidia.com/nsight-systems) for Windows, Linux or macOS and install it on your local machine to view the report.

# Train and Inference:

To run inference and save visualised predictions after training, use the following command:

```sh
salloc -A pxxxxxx -t 01:00:00 -p gpu --qos default -N 1 srun --mpi=none --pty bash -l
module load env/release/latest Python/3.13.1-GCCcore-14.2.0 CUDA/12.8.0
source .venv/bin/activate
torchrun --nproc_per_node=4 --nnodes=1 run.py --batch_size 16 --lr 0.02 --dl_workers 8  --save_model 1 --visualise 1
```

This will train the model, save the best checkpoint and generate a prediction visualisation saved as `predictions.png` in the same folder.


Alternatively, you can also submit [floodnet_multiGPU.sh](floodnet_multiGPU.sh).

Experiment with different batch sizes (`--batch_size`), learning rate (`--lr`) and number of data loader workers (`--dl_workers`).

**Note:** If you want to to test running locally on your laptop, download and extract the FloodNet dataset (`FloodNet-Supervised_v1.0`).  Then, update the path in **Line 73** in `run.py`.

**Note:** Reference IPython notebooks can be accessed from [https://github.com/sahilkhose/FloodNet](https://github.com/sahilkhose/FloodNet).

