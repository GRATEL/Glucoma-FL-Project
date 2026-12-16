# Glaucoma Detection with Federated Learning

This project trains a model to spot glaucoma in eye photos (retinal fundus images). The photos are spread across three pretend hospitals, and the photos never leave the hospital they belong to.

Each hospital trains the model on its own photos and sends back only what the model learned. A central server combines those updates into one shared model. This is called **federated learning**.

I wanted to answer two questions:

1. Does the model do worse when the hospitals have very different patients (one sees mostly healthy eyes, another mostly glaucoma), compared with putting all the photos in one place?
2. How much privacy protection (differential privacy) can I add before the model gets noticeably worse?

> This is a student research project. It is not a medical tool and must not be used to diagnose anyone.

---

## What's in here

| Folder or file | What it is |
|---|---|
| `src/` | Scripts that prepare the data and train the normal (non-federated) model |
| `quickstart-pytorch/` | The federated learning app (built with Flower) |
| `quickstart-pytorch/pyproject.toml` | Settings for the federated runs (rounds, learning rate, privacy, etc.) |
| `run_all_10rounds.ps1` | Runs all the main experiments in one go |
| `run_dp.ps1`, `run_dp_seeds.ps1` | Run the privacy experiments |
| `dashboard_server.py` | The backend for the hospital dashboard. It reads the results and photo counts. |
| `hospital-dashboard/` | The hospital dashboard website (React) |
| `results/` | One CSV file per experiment, with the scores for every round |
| `reports/` | Progress reports |

---

## Before you start

You need:

- **Windows** with PowerShell (the run scripts are `.ps1` files)
- **Python 3.10 or newer**
- About **2 GB** of free space for the datasets

The images are **not** in this repo. Download them yourself:

- **REFUGE**: from the Kaggle mirror at [kaggle.com/datasets/arnavjain1/glaucoma-datasets](https://www.kaggle.com/datasets/arnavjain1/glaucoma-datasets)
- **RIM-ONE DL**: use the "partitioned by hospital" version

Put them here:

```text
data/raw/REFUGE/            (with train, val and test folders inside)
data/raw/RIM-ONE_DL/partitioned_by_hospital/
```

---

## How to use it

### 1. Set up Python

Open PowerShell in the project folder and run:

```powershell
python -m venv .venv-fl
.\.venv-fl\Scripts\Activate.ps1
pip install -e quickstart-pytorch
pip install matplotlib
```

### 2. Point the project at your folder

Open `quickstart-pytorch/pyproject.toml` and find this line:

```toml
project-root = "C:/Users/folaj/OneDrive/Desktop/research fed/Glaucoma_FL_Project"
```

Change it to the folder where **you** saved the project. Use forward slashes `/`.

The `.ps1` scripts also start with a `Set-Location` line that has my folder in it. Change those too.

### 3. Split the photos between the three hospitals

Run these one after the other:

```powershell
python src/make_refuge_split.py
python src/make_hospital_split.py
python src/make_balanced_split.py
```

This creates the files in `data/processed/` that tell each hospital which photos are theirs.

**The uneven split** (the main experiment):

| Hospital | Photos | Mostly... |
|---|---|---|
| A | 400 | healthy eyes (about 8% glaucoma) |
| B | 120 | a mix |
| C | 120 | glaucoma (about 60%) |

**The balanced split** uses the same 640 photos, shared out evenly. It's there to compare against.

### 4. Run one federated training

```powershell
flwr run quickstart-pytorch --stream --federation-config="num-supernodes=3" --run-config="seed=1 num-server-rounds=10"
```

When it finishes, the scores are saved in `results/fl_fedavg_seed1.csv`.

You can change the run by adding settings inside `--run-config`:

| Setting | What it does | Example |
|---|---|---|
| `num-server-rounds` | How many rounds of training | `num-server-rounds=10` |
| `seed` | Changes the random start, so you can repeat a run | `seed=2` |
| `balanced` | Use the even split instead of the uneven one | `balanced=true` |
| `proximal-mu` | Switch from FedAvg to FedProx | `proximal-mu=0.1` |
| `dp-clip` | Turns on privacy: the biggest update a hospital is allowed to send | `dp-clip=1.0` |
| `dp-noise` | How much random noise to add to each update (more = more private, less accurate) | `dp-noise=0.01` |

For example, a private run with a small amount of noise:

```powershell
flwr run quickstart-pytorch --stream --federation-config="num-supernodes=3" --run-config="seed=1 num-server-rounds=10 dp-clip=1.0 dp-noise=0.01"
```

### 5. Train the normal model to compare against

This puts all the photos in one place and trains on them directly:

```powershell
python src/train_centralized.py --epochs 10 --seed 1
```

### 6. Or run everything at once

```powershell
.\run_all_10rounds.ps1     # FedAvg, FedProx and the normal model, 3 seeds each
.\run_dp.ps1               # privacy runs with different noise levels
.\run_dp_seeds.ps1         # repeats the privacy runs with seeds 2 and 3
```

These take a long time (hours). Leave your computer on.

### 7. Watch training on the hospital dashboard

The project has a hospital dashboard where each hospital signs in and sees its own page:

- how many training photos it has
- how many are glaucoma and how many are normal (with a coloured bar)
- where its photos came from (REFUGE or RIM-ONE)
- the latest training run, round by round, with a progress bar
- a reminder that the photos never leave the hospital

The dashboard has two parts:

| Part | Where it is | What it does |
|---|---|---|
| Backend | `dashboard_server.py` (in this project) | Reads the photo counts and the results files |
| Website | `hospital-dashboard/` (in this project) | The pages you see and sign in to |

You need **Node.js 18 or newer** for the website.

**Step A: start the backend.** In PowerShell, in this project folder:

```powershell
python dashboard_server.py
```

Leave this window open. It runs at `http://localhost:8000`.

**Step B: start the website.** Open a second PowerShell window in this project folder and run:

```powershell
cd hospital-dashboard
npm install
npm run dev
```

You only need `npm install` the first time.

**Step C: open it.** Go to the address it prints, usually **http://localhost:5173**, and sign in. The password for every account is `demo`.

| Username | Hospital |
|---|---|
| `hospital-a` | Hospital A |
| `hospital-b` | Hospital B |
| `hospital-c` | Hospital C |

**Step D: start training** in a third window, the normal way (steps 4 to 6). The dashboard checks for new results every 5 seconds and shows each round as it finishes.

The dashboard only **watches** training. It can't start or stop it.

---

## Reading the results

Each CSV in `results/` has one row per round. The file name tells you what the run was:

```text
fl_fedavg_dp_c1.0_z0.01_seed2.csv
   │       │   │     │      └─ seed 2
   │       │   │     └─ noise 0.01
   │       │   └─ clip 1.0
   │       └─ privacy was on
   └─ FedAvg
```

Files starting with `centralized_` are the normal model, which is used for comparison.

Each row has 4 scores. The model is tested on two separate test sets, REFUGE and RIM-ONE:

| Column | What it means |
|---|---|
| `refuge_auc`, `rimone_auc` | How well the model tells glaucoma from healthy eyes overall. 1.0 is perfect, 0.5 is guessing. |
| `refuge_se90`, `rimone_se90` | How many glaucoma cases it catches while still getting at least 90% of healthy eyes right. Higher is better. |

---

## How it works

```text
             Server
      (combines the updates)
         /      |      \
        /       |       \
  Hospital A  Hospital B  Hospital C
  own photos  own photos  own photos
```

1. The server sends the model to each hospital.
2. Each hospital trains it on its own photos.
3. Each hospital sends back only the changes to the model, never the photos.
4. With privacy on, each hospital caps the size of its update and adds random noise before sending it.
5. The server averages the updates into a better model.
6. This repeats for 10 rounds.

The model is ResNet-18, already trained on everyday photos (ImageNet) and then fine-tuned to tell healthy eyes from glaucoma.

---

## Built with

Python, PyTorch, Flower, pandas and scikit-learn. The dashboard uses React and Vite.

## License

MIT. See `LICENSE`.
