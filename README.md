# SINSC

Reference implementation of the SINSC temporal higher-order link prediction
model.

## Code layout

- `Code/model.py`: structural inductive SCN encoder and boundary-filling decoder.
- `Code/data.py`: temporal data loading and incidence/candidate construction.
- `Code/train.py`: training and evaluation entry point.
- `Code/baseline.py`, `Code/low_order.py`, `Code/utils.py`: low-order residual
  base and shared utilities.
- `Data/`: bundled temporal simplicial-complex datasets.

## Setup

Python 3.10 or newer is recommended.

```powershell
python -m venv .venv
.\\.venv\\Scripts\\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Train and evaluate

Run the default five-seed experiment:

```powershell
python Code\\train.py
```

Restrict the run to one dataset and prediction order:

```powershell
python Code\\train.py --datasets bills-house --orders 2
```

Useful options include `--seeds`, `--epochs`, `--max-candidates`,
`--output-dir`, `--device`, and `--enc-order`.
Run `python Code\\train.py --help` for the complete list.

Results are written to `Results/` by default. Prediction order 1, 2, and 3
means edge, triangle, and tetrahedron closure, respectively.

## Data

The included event files use the ScHoLP-style `nverts.txt`, `times.txt`, and
`simplices.txt` format. See `Data/README.md` for source and attribution notes.

## Citation

Please cite the source higher-order homophily paper and the original dataset
publications when using this package.
