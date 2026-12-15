"use client";

import { zodResolver } from "@hookform/resolvers/zod";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { Activity, ArrowRight, CircleAlert, Gauge, WandSparkles } from "lucide-react";
import { useState } from "react";
import { useForm } from "react-hook-form";
import { z } from "zod";
import { type Explanation, type Machine, type Prediction, type Readings, percent, request } from "./api";

const schema = z.object({
  machine_id: z.number({ error: "Choose a machine." }).int().positive("Choose a machine."),
  product_type: z.enum(["L", "M", "H"]),
  air_temperature_k: z.number({ error: "Enter a temperature." }).positive("Use a value above zero."),
  process_temperature_k: z.number({ error: "Enter a temperature." }).positive("Use a value above zero."),
  rotational_speed_rpm: z.number({ error: "Enter the speed." }).positive("Use a value above zero."),
  torque_nm: z.number({ error: "Enter the torque." }).nonnegative("Use zero or a positive number."),
  tool_wear_min: z.number({ error: "Enter the tool wear." }).nonnegative("Use zero or a positive number."),
});

const fields = [
  ["air_temperature_k", "Air temperature", "K"],
  ["process_temperature_k", "Process temperature", "K"],
  ["rotational_speed_rpm", "Rotational speed", "rpm"],
  ["torque_nm", "Torque", "Nm"],
  ["tool_wear_min", "Tool wear", "min"],
] as const;

const sample = {
  product_type: "L", air_temperature_k: 301, process_temperature_k: 309,
  rotational_speed_rpm: 1320, torque_nm: 56, tool_wear_min: 179,
} as const;

export function PredictionForm({ machines }: { machines: Machine[] }) {
  const client = useQueryClient();
  const { register, handleSubmit, reset, getValues, formState: { errors } } = useForm<Readings>({
    resolver: zodResolver(schema), defaultValues: { product_type: "L" },
  });
  const create = useMutation({
    mutationFn: (payload: Readings) => request<Prediction>("/predictions", {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(payload),
    }),
    onSuccess: () => client.invalidateQueries({ queryKey: ["history"] }),
  });

  return <div className="prediction-grid">
    <section className="panel sensor-panel" aria-labelledby="sensor-title">
      <div className="panel-heading"><div className="panel-icon"><Gauge size={20} /></div><div>
        <h2 id="sensor-title">Sensor readings</h2><p>Enter a single operating observation.</p>
      </div></div>
      <form noValidate onSubmit={handleSubmit((values) => create.mutate(values))}>
        <div className="form-grid">
          <label htmlFor="machine_id">Machine<select id="machine_id" defaultValue="" aria-invalid={!!errors.machine_id}
            {...register("machine_id", { setValueAs: Number })}>
            <option value="" disabled>Select a machine</option>
            {machines.map((machine) => <option key={machine.id} value={machine.id}>{machine.name}</option>)}
          </select>{errors.machine_id && <span className="field-error">{errors.machine_id.message}</span>}</label>
          <label htmlFor="product_type">Product type<select id="product_type" {...register("product_type")}>
            <option value="L">L</option><option value="M">M</option><option value="H">H</option>
          </select></label>
          {fields.map(([name, label, unit]) => <label key={name} htmlFor={name}>{label}
            <span className="input-unit"><input id={name} type="number" step="any" aria-invalid={!!errors[name]}
              {...register(name, { valueAsNumber: true })} /><span aria-hidden="true">{unit}</span></span>
            <span className="sr-only">{unit}</span>
            {errors[name] && <span className="field-error">{errors[name]?.message}</span>}
          </label>)}
        </div>
        {create.isError && <p className="error" role="alert">{create.error.message}</p>}
        <div className="form-actions">
          <button className="button outline" type="button" onClick={() => reset({
            ...sample, machine_id: getValues("machine_id") || machines[0]?.id,
          })}><WandSparkles size={16} /> Use sample</button>
          <button className="button text" type="button" onClick={() => {
            reset({ product_type: "L" }); create.reset();
          }}>Reset</button>
          <button className="button primary run" type="submit" disabled={create.isPending || !machines.length}>
            {create.isPending ? "Running…" : "Run prediction"}<ArrowRight size={17} />
          </button>
        </div>
      </form>
    </section>
    {create.data ? <Result key={create.data.id} prediction={create.data} /> : <section className="panel empty-result">
      <div className="empty-image"><Activity size={39} strokeWidth={1.35} /></div>
      <h2>Prediction result</h2><p>Submit sensor readings to see the model’s estimated failure probability and its explanation.</p>
    </section>}
  </div>;
}

export function Result({ prediction }: { prediction: Prediction }) {
  const [showExplanation, setShowExplanation] = useState(false);
  const explanation = useQuery({
    queryKey: ["explanation", prediction.id], enabled: showExplanation,
    queryFn: () => request<Explanation>(`/predictions/${prediction.id}/explanation`),
  });
  const largest = Math.max(0.01, ...(explanation.data?.contributions.map((entry) => Math.abs(entry.probability_change)) ?? []));

  return <section className="panel result" aria-label="Prediction result">
    <div className="result-heading"><h2>Prediction result</h2><span className={`risk ${prediction.risk_level}`}>{prediction.risk_level} risk</span></div>
    <div className="probability">{percent(prediction.probability)}</div>
    <p>Estimated failure probability</p>
    <div className="probability-track"><span style={{ width: percent(prediction.probability) }} /></div>
    <dl className="result-details"><div><dt>Model class</dt><dd>{prediction.predicted_class ? "Failure indicated" : "No failure indicated"}</dd></div>
      <div><dt>Model version</dt><dd className="mono">{prediction.model_version}</dd></div></dl>
    {prediction.warnings.map((warning) => <p className="warning" key={warning}><CircleAlert size={16} />{warning}</p>)}
    <button className="button outline" type="button" aria-expanded={showExplanation} onClick={() => setShowExplanation(!showExplanation)}>
      {showExplanation ? "Hide SHAP explanation" : "Show SHAP explanation"}
    </button>
    {showExplanation && <div className="explanation" aria-label="SHAP explanation">
      {explanation.isPending && <p role="status">Calculating contributions…</p>}
      {explanation.isError && <p className="error" role="alert">{explanation.error.message}</p>}
      {explanation.data && <><p>Starting probability {percent(explanation.data.baseline_probability)}. Signed contributions are in percentage points.</p>
        {[...explanation.data.contributions].sort((a, b) => Math.abs(b.probability_change) - Math.abs(a.probability_change)).map((entry) =>
          <div className="contribution" key={entry.input}><div><span>{entry.input}</span><strong>{(entry.probability_change * 100).toFixed(1)} pp</strong></div>
            <span className={entry.probability_change >= 0 ? "increase" : "decrease"} style={{ width: percent(Math.abs(entry.probability_change) / largest) }} />
          </div>)}
      </>}
    </div>}
  </section>;
}
