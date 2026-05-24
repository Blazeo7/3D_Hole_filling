# Hole filling in 3D models

## Installation

python3.11 -m venv env11
source env11/bin/activate
pip install -r requirements.txt

## Run

Each of the scripts has a dedicated configuration file in the `config` folder.

Run from `src` folder.

```bash
cd src
```

To run the model mutilation script, execute:

```bash
python test_case_generator.py
```

To generate the training dataset, run:

```bash
python prepare_training_dataset.py
```

To repair the model, execute:

```bash
python repair.py
```
