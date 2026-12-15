export type Risk = "low" | "moderate" | "high" | "critical";

export type Machine = { id: number; machine_code: string; name: string; category: string };

export type Readings = {
  machine_id: number;
  product_type: "L" | "M" | "H";
  air_temperature_k: number;
  process_temperature_k: number;
  rotational_speed_rpm: number;
  torque_nm: number;
  tool_wear_min: number;
};

export type Prediction = Readings & {
  id: number;
  model_version: string;
  probability: number;
  predicted_class: 0 | 1;
  risk_level: Risk;
  warnings: string[];
  created_at: string;
};

export type Explanation = {
  baseline_probability: number;
  failure_probability: number;
  contributions: { input: string; probability_change: number }[];
};

export type Performance = {
  manifest: { model_version: string; classification_threshold: number; variant: string };
  evaluation: {
    test: {
      rows: number;
      failures: number;
      metrics: {
        average_precision: number;
        f2: number;
        precision: number;
        recall: number;
        missed_failures_per_100: number;
        flagged_inspections_per_100: number;
        unnecessary_inspections_per_100: number;
        confusion_matrix: { tn: number; fp: number; fn: number; tp: number };
      };
      curves: {
        roc: { false_positive_rate: number[]; true_positive_rate: number[] };
        precision_recall: { recall: number[]; precision: number[] };
      };
    };
  };
  comparison: { training_cv: { variant: string; cv_average_precision: number; cv_f2: number }[] };
};

export async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let response: Response;
  try {
    response = await fetch(`/api/v1${path}`, { cache: "no-store", ...init });
  } catch {
    throw new Error("The local prediction API could not be reached.");
  }
  if (!response.ok) {
    const body = await response.json().catch(() => null);
    throw new Error(typeof body?.detail === "string" ? body.detail : `API request failed (${response.status}).`);
  }
  return response.json();
}

export const percent = (value: number) => new Intl.NumberFormat("en", {
  style: "percent", maximumFractionDigits: 1,
}).format(value);
