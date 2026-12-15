"use client";

import { QueryClient, QueryClientProvider, useQuery } from "@tanstack/react-query";
import { Activity, ChartNoAxesCombined, ChevronRight, ClipboardList, Factory, Gauge, Moon, Sun } from "lucide-react";
import { useState } from "react";
import { type Machine, request } from "./api";
import { History } from "./history";
import { Performance } from "./performance";
import { PredictionForm } from "./prediction";

const views = [
  { key: "predict", label: "New prediction", icon: Gauge, description: "Estimate failure risk from an operating observation." },
  { key: "history", label: "Prediction history", icon: ClipboardList, description: "Find predictions recorded in this workspace." },
  { key: "performance", label: "Model performance", icon: ChartNoAxesCombined, description: "Review the trained model’s held-out evaluation." },
] as const;

export function Workspace() {
  const [client] = useState(() => new QueryClient({ defaultOptions: { queries: { retry: false, staleTime: 15_000 } } }));
  return <QueryClientProvider client={client}><Dashboard /></QueryClientProvider>;
}

function Dashboard() {
  const [view, setView] = useState<(typeof views)[number]["key"]>("predict");
  const [dark, setDark] = useState(false);
  const current = views.find((item) => item.key === view)!;
  const machines = useQuery({ queryKey: ["machines"], queryFn: () => request<Machine[]>("/machines") });
  const status = useQuery({ queryKey: ["ready"], queryFn: () => request<{ status: string; model_version: string }>("/ready"), refetchInterval: 30_000 });

  return <div className="workspace" data-theme={dark ? "dark" : "light"}>
    <a href="#main" className="skip-link">Skip to content</a>
    <aside className="sidebar">
      <div className="brand"><span><Activity size={24} /></span><strong>MaintAI</strong></div>
      <div className="rail-divider" />
      <nav aria-label="Workspace">
        {views.map(({ key, label, icon: Icon }) => <button key={key} aria-current={key === view ? "page" : undefined}
          onClick={() => setView(key)}><Icon size={19} /><span>{label}</span></button>)}
      </nav>
      <div className="rail-footer"><Factory size={17} /><span>Local demo</span></div>
    </aside>
    <div className="main-shell">
      <header className="topbar"><div className="crumb"><span>Workspace</span><ChevronRight size={14} /><strong>{current.label}</strong></div>
        <div className="top-tools"><span className="service"><i className={status.isSuccess ? "online" : undefined} />{status.isPending ? "Connecting" : status.isSuccess ? "Model ready" : "API unavailable"}</span>
          <button className="icon-button" aria-label={dark ? "Use light theme" : "Use dark theme"} onClick={() => setDark(!dark)}>{dark ? <Sun size={18} /> : <Moon size={18} />}</button></div>
      </header>
      <main id="main" className="content">
        <div className="page-heading"><h1>{current.label}</h1><p>{current.description}</p></div>
        {view !== "performance" && machines.isError && <p className="error" role="alert">{machines.error.message} <button className="table-link" onClick={() => machines.refetch()}>Retry</button></p>}
        {view === "predict" && (machines.isPending ? <p className="panel empty-line" role="status">Loading machines…</p> : <PredictionForm machines={machines.data ?? []} />)}
        {view === "history" && <History machines={machines.data ?? []} />}
        {view === "performance" && <Performance />}
        <footer className="page-footer">AI4I synthetic benchmark · Maintenance decision support demo</footer>
      </main>
    </div>
  </div>;
}
