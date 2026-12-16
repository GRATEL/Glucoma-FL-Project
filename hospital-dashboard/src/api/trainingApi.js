// Talks to the read-only backend (dashboard_server.py in the Glaucoma_FL_Project folder).
// The backend never starts training: training is started from the terminal,
// and the backend reads the results file Flower writes after each round.

// Image counts per hospital, read from hospital_split.csv.
export async function fetchHospitals() {
  const res = await fetch("/api/hospitals");
  if (!res.ok) throw new Error(`Backend answered ${res.status}`);
  return res.json();
}

// Checks the latest training run every few seconds.
//   onUpdate(status)  gets { description, rounds, totalRounds, running, done, minutesSinceUpdate }
//   onError(error)    is called when the backend cannot be reached
// Returns a function that stops checking.
export function watchTraining(onUpdate, onError, everyMs = 5000) {
  let stopped = false;
  async function check() {
    try {
      const res = await fetch("/api/status");
      if (!res.ok) throw new Error(`Backend answered ${res.status}`);
      const data = await res.json();
      if (!stopped) onUpdate(data);
    } catch (err) {
      if (!stopped) onError(err);
    }
  }
  check();
  const timer = setInterval(check, everyMs);
  return () => {
    stopped = true;
    clearInterval(timer);
  };
}
