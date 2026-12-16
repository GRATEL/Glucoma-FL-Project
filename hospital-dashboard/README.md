# Hospital FL Dashboard

Dashboard for the three-hospital glaucoma federated learning project. It shows each hospital's real image counts and the live progress of the latest Flower training run, through a small read-only backend (`dashboard_server.py` in `Glaucoma_FL_Project`).

## Run it

Needs Node.js 18 or newer and Python 3.

1. Start the read-only backend (it reads your results files; it never starts training):

```
cd ..        # the Glaucoma_FL_Project folder, one level up
python dashboard_server.py
```

2. In a second terminal, start the dashboard:

```
npm install
npm run dev
```

Open the address it prints (usually http://localhost:5173). Demo accounts: `hospital-a`, `hospital-b`, `hospital-c`, password `demo`.

3. Start training from the terminal as usual (for example `.\run_dp.ps1`). The dashboard shows the latest run and updates every 5 seconds.

## Folder structure

```
hospital-dashboard/
  index.html              page shell
  package.json            dependencies and scripts
  vite.config.js          build settings
  src/
    main.jsx              entry point, loads styles
    App.jsx               switches between Login and Dashboard
    components/
      Login.jsx           sign-in screen
      Dashboard.jsx       one hospital's page
      Tile.jsx            a single summary number
      ClassSplit.jsx      normal vs glaucoma bar
      TrainingPanel.jsx   run name, progress, round table
    data/
      hospitals.js        hospital names and demo password
    api/
      trainingApi.js      the ONE file that talks to the backend
    styles/
      tokens.css          colors and fonts (light and dark)
      app.css             layout and component styles
```

## How it connects to training (30 Nov 2026)

- `src/api/trainingApi.js` asks the backend for hospital counts (`/api/hospitals`) and the latest run (`/api/status`).
- `vite.config.js` forwards `/api` to the backend on port 8000.
- Image counts come from `hospital_split.csv`. Scores are the shared (global) model's AUC on the REFUGE and RIM-ONE test sets after each round, read from the newest `results/fl_*.csv`.
- Still a demo: the login (`Login.jsx`, password `demo`).
