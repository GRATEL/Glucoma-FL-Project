const PILLS = {
  running: <span className="pill run">Running</span>,
  done: <span className="pill done">Finished</span>,
  stopped: <span className="pill">Stopped</span>,
  waiting: <span className="pill">Waiting</span>,
};

export default function TrainingPanel({ status, rounds, totalRounds, description, minutesSinceUpdate }) {
  return (
    <div className="card training">
      <div className="row">
        <h2>Training</h2>
        {PILLS[status]}
      </div>

      <div className="muted small">
        {description ? `Latest run: ${description}` : "No training run found yet."}
        {status === "stopped" && minutesSinceUpdate != null &&
          ` · no update for ${Math.round(minutesSinceUpdate)} min`}
      </div>

      <div className="progress" role="progressbar" aria-valuemin={0} aria-valuemax={totalRounds} aria-valuenow={rounds.length}>
        <div style={{ width: `${totalRounds ? (rounds.length / totalRounds) * 100 : 0}%` }} />
      </div>

      <div className="muted small">
        Training is started from the terminal (for example run_dp.ps1). This page updates every 5 seconds.
      </div>

      {rounds.length > 0 && (
        <div className="table-wrap">
          <table>
            <thead>
              <tr><th>Round</th><th>REFUGE AUC</th><th>RIM-ONE AUC</th></tr>
            </thead>
            <tbody>
              {rounds.map((r) => (
                <tr key={r.round}>
                  <td>{r.round}</td>
                  <td>{r.refuge_auc.toFixed(3)}</td>
                  <td>{r.rimone_auc.toFixed(3)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </div>
  );
}
