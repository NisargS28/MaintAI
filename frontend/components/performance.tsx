"use client";

import { useQuery } from "@tanstack/react-query";
import { CartesianGrid, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { type Performance as Report, percent, request } from "./api";

export function Performance() {
  const query = useQuery({ queryKey: ["performance"], queryFn: () => request<Report>("/models/performance") });
  if (query.isPending) return <p className="panel empty-line" role="status">Loading the evaluation report…</p>;
  if (query.isError) return <p className="panel error" role="alert">{query.error.message}</p>;

  const { manifest, evaluation, comparison } = query.data;
  const { test } = evaluation;
  const { metrics, curves } = test;
  const points = curves.precision_recall.recall.map((recall, i) => ({ recall, precision: curves.precision_recall.precision[i] })).reverse();
  const matrix = metrics.confusion_matrix;

  return <div className="performance-stack">
    <section className="panel model-overview">
      <div><h2>Active model</h2><p className="mono">{manifest.variant} · {manifest.model_version}</p></div>
      <dl><div><dt>Test observations</dt><dd>{test.rows.toLocaleString()}</dd></div><div><dt>Published failures</dt><dd>{test.failures}</dd></div>
        <div><dt>Classification threshold</dt><dd>{percent(manifest.classification_threshold)}</dd></div></dl>
    </section>
    <div className="metric-grid">{[
      ["Average precision", metrics.average_precision.toFixed(3)], ["F2 score", metrics.f2.toFixed(3)],
      ["Precision", percent(metrics.precision)], ["Recall", percent(metrics.recall)],
    ].map(([label, value]) => <section className="panel metric" key={label}><h2>{label}</h2><strong>{value}</strong></section>)}</div>
    <div className="chart-grid">
      <section className="panel chart"><h2>Test precision–recall</h2><p>Precision across recall levels on the held-out test partition.</p>
        <ResponsiveContainer width="100%" height={270}><LineChart data={points} margin={{ top: 12, left: -14, right: 26, bottom: 22 }}>
          <CartesianGrid stroke="var(--border)" strokeDasharray="4 4" /><XAxis dataKey="recall" type="number" domain={[0, 1]} tickFormatter={percent} label={{ value: "Recall", position: "insideBottom", offset: -8 }} />
          <YAxis type="number" domain={[0, 1]} tickFormatter={percent} /><Tooltip contentStyle={{ background: "var(--surface)", borderColor: "var(--border)" }} formatter={(value) => percent(Number(value))} labelFormatter={(value) => `Recall ${percent(Number(value))}`} />
          <Line type="linear" dataKey="precision" name="Precision" stroke="var(--accent)" strokeWidth={2.5} dot={false} isAnimationActive={false} />
        </LineChart></ResponsiveContainer>
      </section>
      <section className="panel chart"><h2>Inspection burden</h2><p>At the frozen threshold, per 100 test observations.</p>
        <dl className="burden"><div><dt>Missed failures</dt><dd>{metrics.missed_failures_per_100.toFixed(2)}</dd></div>
          <div><dt>Flagged inspections</dt><dd>{metrics.flagged_inspections_per_100.toFixed(2)}</dd></div>
          <div><dt>Unnecessary inspections</dt><dd>{metrics.unnecessary_inspections_per_100.toFixed(2)}</dd></div></dl>
        <p className="empty-line">{matrix.tp} detected failures · {matrix.fn} missed · {matrix.fp} false alarms</p>
      </section>
    </div>
    <section className="panel comparison"><h2>Training fold comparison</h2><p>Mean average precision and F2 at each model’s default decision rule.</p>
      <div className="table-scroll"><table><thead><tr><th scope="col">Variant</th><th scope="col">Average precision</th><th scope="col">F2</th></tr></thead><tbody>
        {comparison.training_cv.map((row) => <tr key={row.variant}><td className="mono">{row.variant}</td><td>{row.cv_average_precision.toFixed(3)}</td><td>{row.cv_f2.toFixed(3)}</td></tr>)}
      </tbody></table></div>
    </section>
  </div>;
}
