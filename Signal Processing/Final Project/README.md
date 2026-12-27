# Few-shot classification of radio signals

The goal is to recognise new classes of radio signals (6 to 11) from only a few labelled examples of each one. A neural network, called the encoder, is trained on classes 0 to 5 and turns each signal into a vector of numbers. The new classes are then recognised by comparing these vectors.

| file | content |
|---|---|
| `01_common_part.ipynb` | data analysis, metrics, normalisation, evaluation protocol |
| `02_classification_new_classes.ipynb` | classification of the new classes, and what improves it |
| `fewshot_common.py` | data loading, normalisation, metrics and protocol, used in both notebooks |
| `encoders.py` | all the encoders, and the functions to load and use them |
| `train_encoder.py` | training of all the encoders |
| `denoiser.py` | small network that removes part of the noise of a signal |
| `train_denoiser.py` | training of that network |
| `models/` | weights (the learned numbers) of the trained networks |
| `requirements.txt` | Python packages needed |

**Data (not in the repository).** Create a folder `data/` and put in it `train.hdf5`, `validation.hdf5` and
`test.hdf5` from TP3, and `endroll.hdf5` and `test_fewshot.hdf5` from the few-shot project.

Install with `pip install -r requirements.txt`, then run the notebooks from this folder. The weights are included, so there is no need to train anything.

To train an encoder again, run for example `python train_encoder.py filters16 0`, where 0 is the seed (the number that fixes the random numbers used). The new weights are saved in `models/` with a name that starts with `new_`, so the current weights are not replaced. Run `python train_encoder.py` alone to see the names of all the encoders.
