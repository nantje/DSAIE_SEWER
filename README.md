# DSAIE_SEWER

## Setup for new team members
```
git clone <https://github.com/nantje/DSAIE_SEWER.git> && cd DSAIE_SEWER
pip install -r requirements.txt
````

###  get the data (NOT in git):

1. download Data-Ofwat_full.zip and UK_data.zip from the shared OneDrive

2. unzip both into ./data/   →   unzip ~/Downloads/Data-Ofwat_full.zip -d data/

3. the two csv's should also be copied in data/ (or copy them there too)
```
python -c "from src.load_data import UKDataset, OfwatDataset; print(len(UKDataset()), len(OfwatDataset()))"
```
-> should print 908 and 27257

### in a notebook, first cell:

``` 
import sys; from pathlib import Pathepo-url
REPO = Path.cwd()
if not (REPO / 'src').exists(): REPO = REPO.parent
sys.path.insert(0, str(REPO))
from src.load_data import UKDataset, OfwatDataset
```

## Zero-Shot Baseline from Sewer-ML
The model tested is the TResNet-M, developed in the study [Sewer-ML: A Multi-Label Sewer Defect Classification Dataset and Benchmark](https://vap.aau.dk/sewer-ml/). 


All the relevant function used can be found in the folder [ZeroShotUK](./ZeroShotUK). The functions were downloaded directly from the repository of the paper Sewer-ML, which can be found at this link: <https://bitbucket.org/aauvap/sewer-ml/src/master/>. 

### Inspect and load the weights

Since the page of the pretrained models from the original repository seems disconnected, the weights can be downloaded at this link: <https://surfdrive.surf.nl/s/qLTX2dKr8FEgtDo>. The file needs to be downloaded and insert in the data folder locally on the device, since it is too big to be uploaded inside the GitHub repository. 

To run a Zero-Shot run on the UK dataset, first the pre-trained weights need to be extracted from the file. This can be done using the [InspectWeights](./InspectWeights.py) function like: 


```python
from inspect_weights import load_checkpoint

ckpt_file = "data/tresnet_m-e2e-version_1.pth"

# Option 1: Load state_dict and hyper-parameters (e.g., num_classes=17)
state_dict, hparams = load_checkpoint(ckpt_file, device="cpu")
print("Hyper-parameters:", hparams)
print("Head weight shape:", state_dict["head.fc.weight"].shape)

# Option 2: Load directly into an instantiated model
# load_checkpoint(ckpt_file, model=my_tresnet_model, device="cpu")
````

### Prepare the dataset

To run a first Zero-Shot pass, preprocessing the data is necessary. The `MultiLabelDatasetInference` dataset class expects a CSV containing a `Filename` column with relative image paths. Helper functions for sampling, checking files, and inspecting images are available in [`data_prep.py`](./data_prep.py).

An example of how to use them is shown below:


```python
from data_prep import check_files, load_metadata, sample_paths, show_image

# Load metadata, sample relative paths, and check availability on disk
df_meta = load_metadata("path/to/metadata.csv")
df_sampled = sample_paths(df_meta, n=55, seed=42)
existing_files = check_files(df_sampled, data_root="path/to/images_root")

# Inspect dimensions, mode, and plot the first available image
if existing_files:
    width, height, mode = show_image(existing_files[0], show=True)
    print(f"Size: {width}x{height} | Mode: {mode}")
````

To save the sampeled relative path use `save_paths` from [`data_prep.py`](./data_prep.py)

```
from pathlib import Path
from data_prep import check_files, load_metadata, sample_paths, save_paths

df_meta = load_metadata("path/to/metadata.csv")
df_sampled = sample_paths(df_meta, n=55, seed=42)
check_files(df_sampled, data_root="path/to/images_dir")

save_paths(df_sampled, Path("path/to/annotations_dir") / "SewerML_Test.csv")
```


### TResNet-M and InPlace-ABN

TResNet-M, like the other TResNet variants, replaces the usual "BatchNorm + activation"
pair with In-Place Activated Batch Normalization (InPlace-ABN). This single layer does
both operations (Leaky ReLU or identity in this code) and overwrites its input instead
of storing extra intermediate tensors, which saves GPU memory during training and
allows larger batches. It is still required for inference and fine-tuning, because the
pre-trained weights were trained with these layers. To run the model, first install
PyTorch, then run `pip install inplace-abn`. The package is compiled during
installation, so you need a C++ compiler and, for GPU use, a CUDA toolkit compatible
with your PyTorch build (Linux recommended). `inplace-abn` is not listed in
`pl_environment.yml`, so it must be installed separately. The model code must be in a
`multilabel_models/` folder, as `ml_models.py` imports it from there.

For a simple use run this cell in a notebook and restart the kernell before running the model. 

```
%pip install inplace-abn pandas
```

### Run Zero-Shot Inference (UK Data)

To run a zero-shot inference pass on the UK dataset using a pretrained checkpoint (such as tresnet_m-e2e-version_1.pth), execute inference.py from the [ZeroShotUK](./ZeroShotUK) folder pointing to your annotations (SewerML_Test.csv), images folder, and checkpoint:

```
cd path/to/Sewer_ML

python inference.py \
  --ann_root "path/to/annotations_dir" \
  --data_root "path/to/images_dir" \
  --model_path "path/to/tresnet_m-e2e-version_1.pth" \
  --best_weights \
  --results_output "path/to/results_uk" \
  --split Test \
  --batch_size 8 \
  --workers 0
````
