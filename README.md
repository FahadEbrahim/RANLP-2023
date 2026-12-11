# Source Code Plagiarism Detection with Pre-Trained Model Embeddings and Automated Machine Learning

Fahad Ebrahim and Mike Joy, RANLP 2023. [Paper](https://aclanthology.org/2023.ranlp-1.34/)

## Setup

Use Python 3.12 and install the embedding and classifier dependencies in a virtual environment.

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
```

Extract the two FIRE 2014 SOCO archives into `dataset/local/` or use `--raw PATH` to point to an existing copy. [Dataset layout and snapshot differences](dataset/README.md)

## Quick run

Encode the Java training corpus and scenario C2 using the notebook's three model families. The fixed classifier gives a short local reconstruction. Its decision cutoff comes from out-of-fold training predictions.

```sh
python run.py embed --language java --scenario C2 --out work/java-c2.npz
python run.py classify --language java --cache work/java-c2.npz --out results/java-c2
```

Omit `--scenario` to encode all five scenarios, or use `--language c --scenario C1` for C/C++. Add `--offline` when all three model checkpoints are cached. `run.py score --help` shows how to score saved prediction CSVs or XML against qrels.

## AutoML

Run Auto-sklearn on Linux x86-64 with Python 3.7.17, SWIG and a C/C++ compiler. Use the separate historical setup below and reuse the embedding files generated in the Python 3.12 environment. The recovered C/C++ notebook sweeps nine cutoffs. Repeat `--threshold` to select a sweep. The original fitted classifier and original Java cutoff are unavailable.

<details>
<summary>Install the historical Auto-sklearn environment</summary>

```sh
python3.7 -m venv .venv-automl
. .venv-automl/bin/activate
python -m pip install pip==24.0 wheel==0.42.0 setuptools==57.4.0 Cython==0.29.32
python -m pip install --no-build-isolation -r /dev/stdin <<'EOF'
auto-sklearn==0.14.7
ConfigSpace==0.4.21
scikit-learn==0.24.2
numpy==1.21.6
scipy==1.7.3
pandas==1.3.5
joblib==1.1.0
dask==2022.2.0
distributed==2022.2.0
smac==1.2
pynisher==0.6.4
liac-arff==2.5.0
pyrfr==0.8.3
PyYAML==6.0
cloudpickle==2.1.0
fsspec==2022.7.1
locket==1.0.0
partd==1.2.0
distro==1.7.0
emcee==3.1.2
threadpoolctl==3.1.0
toolz==0.12.0
sortedcontainers==2.4.0
click==7.1.2
msgpack==1.0.4
jinja2==2.11.3
MarkupSafe==2.0.1
psutil==5.4.8
tornado==5.1.1
tblib==1.7.0
zict==2.2.0
pytz==2022.1
python-dateutil==2.8.2
six==1.15.0
heapdict==1.0.1
packaging==21.3
pyparsing==3.0.9
typing-extensions==4.1.1
Cython==0.29.32
setuptools==57.4.0
EOF
```

</details>

```sh
python run.py classify --language c --cache work/c-c1.npz \
  --backend autosklearn --seconds 1800 --strict --threshold 0.61 --out results/c-automl
```

## JPlag baseline

Run the reconstruction using Java 21 and the official JPlag 6.2.0 JAR. The runner applies the paper's cutoff of strictly above 0.95 to average similarity and exports a top-20-per-scenario diagnostic. [Pinned release](https://github.com/jplag/JPlag/releases/tag/v6.2.0)

```sh
python -m tools.run_jplag --jar /path/to/jplag.jar --language java --scenario C2 --out results/jplag-c2
python -m tools.run_jplag --jar /path/to/jplag.jar --language c --scenario C1 --out results/jplag-c1
```

Pass `--test-full PATH` to score the later TEST_FULL snapshot. Omit `--scenario` for a full-language run, which scores millions of pairs. [Input snapshots](dataset/README.md)
