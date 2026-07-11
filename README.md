# Master Thesis – Generative AI techniques for accelerating the design process

## Pre-setup

### Download files 

Download checkpoints *.dict from [GearFormer repo](https://github.com/GearFormer/GearFormer/tree/main/gearformer_model/checkpoints) and place them in `./output/trainings_data/checkpoints`

Download `test_data.csv`, `train_data.csv` and `val_data.csv` from [GearFormer repo](https://github.com/GearFormer/GearFormer/tree/main/dataset) and place them in `./output/trainings_data/gearformer_data`

### Environment Variables

Create a `.env` in the project root (required for all setups):

```env
MISTRAL_API_KEY=<your key>
USERNAME=<webserver username>
PASSWORD=<webserver password>
```

---

## Setup

### Option A — Docker (recommended)

```bash
cd docker
```

Copy your MATLAB license file from `~/.matlab` into the mounted directory. The mount path can be adjusted in the `docker-compose.yml` files. ([How to find your license file](https://nl.mathworks.com/matlabcentral/answers/102845-where-can-i-find-your-license-file-and-file-installation-key))

> **Note:** Set the MAC address (host ID) in the Docker Compose file to the one used for your license.

**CPU:**
```bash
docker compose -f docker-compose.CPU.yml up -d
```

**GPU:**
```bash
docker compose -f docker-compose.GPU.yml up -d
```

The container starts with the webserver on port `8087` and has all dependencies pre-installed.

### Option B — Local / HPC (no Docker)

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e .
```

On KU Leuven HPC, load the Python module first:
```bash
module load Python/3.12.3-GCCcore-13.3.0
```

---

## Train the Models

```bash
python setup_models.py
```

To re-run only specific parts after a failure:

```bash
python setup_models.py \
  --setup_prep_data esimft original_req new_req pref_data \
  --setup_train original_req new_req dpo ppo
```

| Flag                | Options                                          |
|---------------------|--------------------------------------------------|
| `--setup_prep_data` | `esimft`, `original_req`, `new_req`, `pref_data` |
| `--setup_train`     | `original_req`, `new_req`, `dpo`, `ppo`          |

---

## Run the pipeline

The pipeline has 4 stages run in order, each depending on the previous stage's output.

### CLI

Run all stages:
```bash
python pipeline.py
```

Run a single stage:
```bash
python phase1.py
python phase3.py
python phase4.py
python phase5.py
```

Run the MATLAB simulation (between stages 4 and 5):
```bash
matlab -r "addpath('matlab_simulator');addpath('output');addpath('utils');driveline_sim;exit;"
```

Run the test of the pipelin:
```bash
python pipeline.py --run_test
```

To run a stage X individually:

```bash
python phaseX.py
# or with the test suite:
python phaseX.py --run_test
```

### Webserver

The webserver is started automatically in Docker. For a local setup:

```bash
python webserver/server.py
```

Then open `http://localhost:8087` in your browser.

### Stages

| Stage | Name           | Output                                      |
|-------|----------------|---------------------------------------------|
| 1     | Problem        | `requirements.json`                         |
| 3     | Implementation | `geartrains.pkl`, `req_inputs.pkl`          |
| 4     | Evaluation     | `simulation_results.json`                   |
| 5     | Communication  | `output.html`, `pareto-front_scenario_.png` |

- **Stage 1 – Problem:** Extracts input requirements using an LLM.
- **Stage 3 – Implementation:** Generates geartrains from the requirements.
- **Stage 4 – Evaluation:** Evaluates the generated geartrains and computes a Pareto front.
- **Stage 5 – Communication:** Produces an HTML report with the Pareto front, design descriptions, and an LLM-generated summary.

---

## Acknowledgements

- **[eSimFT](https://github.com/GearFormer/e-SimFT)** — the `esimft_src` code is based on this work, with slight modifications.
- **[GearFormer](https://github.com/GearFormer/GearFormer)** — the GearFormer model implementation is derived from this repository.
- **[Structured](https://github.com/tomaselmgren/Structured-Functional-Representation-of-Design#structured-functional-representation-of-design)** — used in the stage 1 of the pipeline.
