import { useEffect, useState } from "react";
import { HOSPITALS } from "../data/hospitals.js";
import { fetchHospitals, watchTraining } from "../api/trainingApi.js";
import Tile from "./Tile.jsx";
import ClassSplit from "./ClassSplit.jsx";
import TrainingPanel from "./TrainingPanel.jsx";

const BACKEND_HELP =
  "Cannot reach the dashboard backend. In the Glaucoma_FL_Project folder, run: python dashboard_server.py";

export default function Dashboard({ hospitalKey, onLogout }) {
  const hosp = HOSPITALS[hospitalKey];
  const [counts, setCounts] = useState(null);
  const [run, setRun] = useState(null);
  const [error, setError] = useState("");

  // Load this hospital's image counts, then check the latest training run every 5 seconds.
  useEffect(() => {
    fetchHospitals()
      .then((all) => setCounts(all[hospitalKey]))
      .catch(() => setError(BACKEND_HELP));
    const stop = watchTraining(
      (data) => { setRun(data); setError(""); },
      () => setError(BACKEND_HELP),
    );
    return stop;
  }, [hospitalKey]);

  const rounds = run?.rounds ?? [];
  const last = rounds.length ? rounds[rounds.length - 1] : null;
  const status = run?.running ? "running" : run?.done ? "done" : rounds.length ? "stopped" : "waiting";
  const glaucomaPct = counts ? Math.round((counts.glaucoma / counts.total) * 100) : null;

  return (
    <div className="wrap">
      {error && <div className="banner" role="alert">{error}</div>}

      <div className="top">
        <div>
          <div className="eyebrow">Signed in as {hospitalKey}</div>
          <h1>{hosp.name}</h1>
        </div>
        <button onClick={onLogout}>Sign out</button>
      </div>

      <div className="tiles">
        <Tile label="Training images" value={counts ? counts.total : "—"} />
        <Tile
          label="Glaucoma"
          value={counts ? counts.glaucoma : "—"}
          sub={counts ? `${glaucomaPct}% of this hospital` : ""}
        />
        <Tile
          label="Global model AUC (REFUGE)"
          value={last ? last.refuge_auc.toFixed(3) : "—"}
          sub={last ? `RIM-ONE ${last.rimone_auc.toFixed(3)} · after round ${last.round}` : "No rounds yet"}
        />
        <Tile
          label="Training round"
          value={`${rounds.length} / ${run?.totalRounds ?? "—"}`}
          sub={{ running: "In progress", done: "Finished", stopped: "Stopped", waiting: "Not started" }[status]}
        />
      </div>

      {counts && <ClassSplit total={counts.total} glaucoma={counts.glaucoma} sources={counts.sources} />}
      <TrainingPanel
        status={status}
        rounds={rounds}
        totalRounds={run?.totalRounds ?? 0}
        description={run?.description}
        minutesSinceUpdate={run?.minutesSinceUpdate}
      />

      <div className="privacy">
        Raw images stay inside this hospital. Only the model's updated weights are shared with the server, so this page shows counts and the shared model's scores and never displays images.
      </div>
    </div>
  );
}
