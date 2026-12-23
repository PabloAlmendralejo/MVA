# Few-shot classification of radio signals

MVA, Deep Learning and Signal, final project. Common part.

| file | content |
|---|---|
| `01_common_part.ipynb` | data analysis, normalisation, metrics, evaluation protocol |
| `fewshot_common.py` | data loading, normalisation, metrics and protocol, to import in both parts |
| `fewshot_encoder.py` | provisional encoder (the TP3 network without its last layer) |
| `models/` | weights of the provisional encoder |

**Data (not in the repository).** Create a folder `data/` and put in it `train.hdf5`, `validation.hdf5` and
`test.hdf5` from TP3, and `endroll.hdf5` and `test_fewshot.hdf5` from the few-shot project.

Install with `pip install -r requirements.txt`, then run the notebook from this folder.
