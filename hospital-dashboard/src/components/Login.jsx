import { useState } from "react";
import { HOSPITALS, DEMO_PASSWORD } from "../data/hospitals.js";

export default function Login({ onLogin }) {
  const [user, setUser] = useState("hospital-a");
  const [pass, setPass] = useState(DEMO_PASSWORD);
  const [error, setError] = useState("");

  function submit(e) {
    e.preventDefault();
    if (HOSPITALS[user] && pass === DEMO_PASSWORD) onLogin(user);
    else setError("Username or password not recognised. Use one of the demo accounts below.");
  }

  return (
    <div className="login">
      <div>
        <div className="eyebrow">Federated glaucoma detection</div>
        <h1>Hospital sign in</h1>
      </div>
      <div className="card">
        <form onSubmit={submit}>
          <label htmlFor="user">
            Username
            <input id="user" value={user} onChange={(e) => setUser(e.target.value)} autoComplete="off" />
          </label>
          <label htmlFor="pass">
            Password
            <input id="pass" type="password" value={pass} onChange={(e) => setPass(e.target.value)} />
          </label>
          {error && <div className="err" role="alert">{error}</div>}
          <button className="primary" type="submit">Sign in</button>
        </form>
      </div>
      <div className="muted small">Demo accounts (password: {DEMO_PASSWORD})</div>
      <div className="chips">
        {Object.keys(HOSPITALS).map((k) => (
          <button key={k} type="button" onClick={() => { setUser(k); setPass(DEMO_PASSWORD); setError(""); }}>
            {k}
          </button>
        ))}
      </div>
    </div>
  );
}
