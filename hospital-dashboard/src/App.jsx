import { useState } from "react";
import Login from "./components/Login.jsx";
import Dashboard from "./components/Dashboard.jsx";

export default function App() {
  const [hospitalKey, setHospitalKey] = useState(null);

  if (!hospitalKey) return <Login onLogin={setHospitalKey} />;
  return <Dashboard hospitalKey={hospitalKey} onLogout={() => setHospitalKey(null)} />;
}
