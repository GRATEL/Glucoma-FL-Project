export default function ClassSplit({ total, glaucoma, sources }) {
  const normal = total - glaucoma;
  const pct = (n) => Math.round((n / total) * 100);

  return (
    <div className="card">
      <h2>Normal vs glaucoma</h2>
      <div className="bar" role="img" aria-label={`${normal} normal, ${glaucoma} glaucoma`}>
        <div style={{ width: `${pct(normal)}%`, background: "var(--normal)" }} />
        <div style={{ width: `${pct(glaucoma)}%`, background: "var(--glaucoma)" }} />
      </div>
      <div className="legend">
        <span><i className="dot" style={{ background: "var(--normal)" }} />Normal {normal} ({pct(normal)}%)</span>
        <span><i className="dot" style={{ background: "var(--glaucoma)" }} />Glaucoma {glaucoma} ({pct(glaucoma)}%)</span>
      </div>
      <div className="muted small sources">
        Image sources: {sources.map(([name, n]) => `${name} ${n}`).join(", ")}
      </div>
    </div>
  );
}
