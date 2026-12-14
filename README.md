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



