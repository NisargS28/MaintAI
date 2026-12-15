"use client";

import { useQuery } from "@tanstack/react-query";
import { ClipboardList } from "lucide-react";
import { useState } from "react";
import { type Machine, type Prediction, type Risk, percent, request } from "./api";
import { Result } from "./prediction";

const PAGE_SIZE = 10;

export function History({ machines }: { machines: Machine[] }) {
  const [machine, setMachine] = useState("");
  const [risk, setRisk] = useState<Risk | "">("");
  const [page, setPage] = useState(0);
  const [selected, setSelected] = useState<Prediction>();
  const query = useQuery({
    queryKey: ["history", machine, risk, page],
    queryFn: () => {
      const params = new URLSearchParams({ limit: String(PAGE_SIZE), offset: String(page * PAGE_SIZE) });
      if (machine) params.set("machine_id", machine);
      if (risk) params.set("risk_level", risk);
      return request<{ items: Prediction[]; total: number }>(`/predictions?${params}`);
    },
  });
  const total = query.data?.total ?? 0;

  return <div className={selected ? "prediction-grid" : undefined}>
    <section className="panel history-panel">
      <div className="panel-heading"><div className="panel-icon"><ClipboardList size={20} /></div><div>
        <h2>Saved predictions</h2><p>Review past observations and reopen their explanations.</p></div></div>
      <div className="filters">
        <label>Machine<select value={machine} onChange={(event) => { setMachine(event.target.value); setPage(0); }}>
          <option value="">All machines</option>{machines.map((item) => <option key={item.id} value={item.id}>{item.name}</option>)}
        </select></label>
        <label>Risk<select value={risk} onChange={(event) => { setRisk(event.target.value as Risk | ""); setPage(0); }}>
          <option value="">All risk levels</option>
          {["low", "moderate", "high", "critical"].map((level) => <option key={level} value={level}>{level}</option>)}
        </select></label>
      </div>
      {query.isPending && <p role="status">Loading saved predictions…</p>}
      {query.isError && <p className="error" role="alert">{query.error.message}</p>}
      {query.isSuccess && total === 0 && <p className="empty-line">No predictions match the current filters.</p>}
      {query.data && total > 0 && <><div className="table-scroll"><table><thead><tr>
        <th scope="col">Machine</th><th scope="col">Probability</th><th scope="col">Risk</th><th scope="col">Recorded</th>
      </tr></thead><tbody>{query.data.items.map((item) => <tr key={item.id}>
        <td><button className="table-link" type="button" onClick={() => setSelected(item)}>{machines.find((entry) => entry.id === item.machine_id)?.machine_code ?? `Machine ${item.machine_id}`}</button></td>
        <td>{percent(item.probability)}</td><td><span className={`risk ${item.risk_level}`}>{item.risk_level}</span></td>
        <td>{new Date(item.created_at).toLocaleString()}</td>
      </tr>)}</tbody></table></div>
        <div className="pagination"><span>{total} predictions</span><button className="button outline" disabled={page === 0} onClick={() => setPage(page - 1)}>Previous</button>
          <button className="button outline" disabled={(page + 1) * PAGE_SIZE >= total} onClick={() => setPage(page + 1)}>Next</button></div>
      </>}
    </section>
    {selected && <div><button className="button text close-detail" onClick={() => setSelected(undefined)}>Close prediction</button><Result key={selected.id} prediction={selected} /></div>}
  </div>;
}
