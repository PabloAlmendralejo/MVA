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

Files in `models/`. A number after `seed` tells apart the trainings of the same network, which only differ in the random numbers used.

| file | network |
|---|---|
| `encoder_unit_power.pt` | basic encoder, the network of TP3, trained with signals scaled to power 1 |
| `encoder_raw.pt` | the same network, trained with the signals as they are in the files |
| `tp3_CNNBNDilated_aug_state.pt` | the same network, with the weights handed in for TP3 |
| `filters16_seed0.pt`, `filters16_seed1.pt`, `filters16_seed2.pt` | encoder with 16 learned filters, the one used in notebook 02 |
| `filters8_seed0.pt`, `filters8_seed1.pt`, `filters8_seed2.pt` | encoder with 8 learned filters |
| `denoiser.pt` | network of `denoiser.py` |

**Data (not in the repository).** Create a folder `data/` and put in it `train.hdf5`, `validation.hdf5` and
`test.hdf5` from TP3, and `endroll.hdf5` and `test_fewshot.hdf5` from the few-shot project.

Install with `pip install -r requirements.txt`, then run the notebooks from this folder. The weights are included, so there is no need to train anything.

To train an encoder again, run for example `python train_encoder.py filters16 0`, where 0 is the seed. The new weights are saved in `models/` with a name that starts with `new_`, so the files above are not replaced. Run `python train_encoder.py` alone to see the names of all the encoders.
