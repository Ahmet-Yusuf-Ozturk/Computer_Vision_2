# Vision Transformers and automatic image labeling

I worked on two ways to learn from images in my second DSAI 544 assignment at Boğaziçi University. I built a Vision Transformer for CIFAR-10 and used text prompts to create training labels for raccoon detection and segmentation.

**[Open the notebook](DSAI544_Assignment_2.ipynb)** · [Original package versions](requirements.txt)

## Image classification

The first exercise splits each image into patches with a convolution, applies multi-head self-attention and combines the patch representations for classification. Look for `ConvPatchEmbedding`, `MultiHeadSelfAttention` and `VisionTransformer` to follow the implementation.

## From a text prompt to a detector

1. Grounding DINO proposes boxes for the prompt `raccoons`. Segment Anything generates masks from those boxes.
2. The notebook exports the labels and includes a widget for inspecting individual images and annotations.
3. The detection and segmentation runs use YOLOv8s and YOLO11n-seg respectively. Both use 416-pixel inputs and a maximum of 50 epochs.

The labels come from another model. Inspect missed objects and mask quality before interpreting the validation metrics.

## Running the original experiments

The notebook contains saved outputs and local paths from the original run. Use a CUDA environment for the training cells. The [requirements file](requirements.txt) records the original environment, including two OpenCV distributions. Choose the one appropriate for your environment.

- **Classification** · Torchvision downloads CIFAR-10 into `./data`. Run the first exercise independently of the raccoon data.
- **Labeling** · Supply your own JPEG images. Set `images_path` and `labels_path` to local directories. Skip ZIP extraction if the images are already unpacked.
- **Training and review** · Update `base_dir`, `data_yaml_path` and the example image and plot paths. Check the generated YAML against your actual split directories before training.

I later used a different labeling model for [EuroLeague player and ball detection](https://github.com/Ahmet-Yusuf-Ozturk/euroleague-player-detection-and-tracking). That project includes the SAM 3 prompts, a Slurm job and conversion to YOLO labels.
