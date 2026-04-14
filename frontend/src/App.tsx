import { useMemo, useState } from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Legend,
  Line,
  LineChart,
  Pie,
  PieChart,
  PolarAngleAxis,
  PolarGrid,
  PolarRadiusAxis,
  Radar,
  RadarChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { api, PatientInput } from "./api";

type PredictionResponse = {
  success: boolean;
  prediction: {
    risk: { occurrence: number; probability: number; risk_band: string };
    severity: { if_migraine: number; expected: number };
    explanation: {
      risk: { top_positive: ExplanationItem[]; top_negative: ExplanationItem[] };
      severity: { top_positive: ExplanationItem[]; top_negative: ExplanationItem[] };
    };
    model: { classification: string; regression: string; trained_at: string };
  };
};

type ExplanationItem = {
  feature: string;
  value: number;
  baseline: number;
  impact: number;
  direction: string;
};

const defaults: PatientInput = {
  age: 35,
  gender: 1,
  sleep_hours: 7,
  sleep_quality: 6,
  stress_level: 7,
  hydration: 5,
  exercise: 3,
  screen_time: 8,
  caffeine_intake: 3,
  alcohol_intake: 1,
  weather_changes: 1,
  menstrual_cycle: 0,
  dehydration: 0,
  bright_light: 1,
  loud_noises: 0,
  strong_smells: 1,
  missed_meals: 0,
  specific_foods: 0,
  physical_activity: 0,
  neck_pain: 1,
  weather_pressure: 1013,
  humidity: 60,
  temperature_change: 2,
};

type FieldConfig = {
  label: string;
  min: number;
  max: number;
  step: number;
  hint?: string;
  section: "Demographics" | "Lifestyle" | "Triggers" | "Symptoms" | "Environment";
  binary?: boolean;
};

const fieldConfig: Record<keyof PatientInput, FieldConfig> = {
  age: { label: "Age", min: 10, max: 90, step: 1, section: "Demographics" },
  gender: { label: "Gender (0 = Female, 1 = Male)", min: 0, max: 1, step: 1, section: "Demographics", binary: true },
  sleep_hours: { label: "Sleep Hours", min: 0, max: 14, step: 0.5, section: "Lifestyle" },
  sleep_quality: { label: "Sleep Quality", min: 0, max: 10, step: 1, section: "Lifestyle" },
  stress_level: { label: "Stress Level", min: 0, max: 10, step: 1, section: "Lifestyle" },
  hydration: { label: "Hydration", min: 0, max: 10, step: 1, section: "Lifestyle" },
  exercise: { label: "Exercise Frequency", min: 0, max: 10, step: 1, section: "Lifestyle" },
  screen_time: { label: "Screen Time (hours)", min: 0, max: 18, step: 0.5, section: "Lifestyle" },
  caffeine_intake: { label: "Caffeine Intake", min: 0, max: 10, step: 1, section: "Lifestyle" },
  alcohol_intake: { label: "Alcohol Intake", min: 0, max: 10, step: 1, section: "Lifestyle" },
  weather_changes: { label: "Weather Changes", min: 0, max: 1, step: 1, section: "Triggers", binary: true },
  menstrual_cycle: { label: "Menstrual Cycle", min: 0, max: 1, step: 1, section: "Triggers", binary: true },
  dehydration: { label: "Dehydration", min: 0, max: 1, step: 1, section: "Triggers", binary: true },
  bright_light: { label: "Bright Light Trigger", min: 0, max: 1, step: 1, section: "Triggers", binary: true },
  loud_noises: { label: "Loud Noise Trigger", min: 0, max: 1, step: 1, section: "Triggers", binary: true },
  strong_smells: { label: "Strong Smells Trigger", min: 0, max: 1, step: 1, section: "Triggers", binary: true },
  missed_meals: { label: "Missed Meals", min: 0, max: 1, step: 1, section: "Triggers", binary: true },
  specific_foods: { label: "Specific Food Trigger", min: 0, max: 1, step: 1, section: "Triggers", binary: true },
  physical_activity: { label: "Physical Activity Trigger", min: 0, max: 1, step: 1, section: "Triggers", binary: true },
  neck_pain: { label: "Neck Pain", min: 0, max: 1, step: 1, section: "Symptoms", binary: true },
  weather_pressure: { label: "Weather Pressure (hPa)", min: 940, max: 1060, step: 1, section: "Environment" },
  humidity: { label: "Humidity (%)", min: 0, max: 100, step: 1, section: "Environment" },
  temperature_change: { label: "Temperature Change (°C)", min: -15, max: 15, step: 0.5, section: "Environment" },
};

const sectionOrder: FieldConfig["section"][] = ["Demographics", "Lifestyle", "Triggers", "Symptoms", "Environment"];

const triggerKeys: (keyof PatientInput)[] = [
  "weather_changes",
  "menstrual_cycle",
  "dehydration",
  "bright_light",
  "loud_noises",
  "strong_smells",
  "missed_meals",
  "specific_foods",
  "physical_activity",
  "neck_pain",
];

const lifestyleTargets = {
  sleep_hours: 8,
  sleep_quality: 8,
  stress_level: 3,
  hydration: 8,
  exercise: 6,
  screen_time: 4,
};

const formatFeatureName = (feature: string) =>
  feature
    .replaceAll("_", " ")
    .replace(/\b\w/g, (c) => c.toUpperCase());

export default function App() {
  const [form, setForm] = useState<PatientInput>(defaults);
  const [result, setResult] = useState<PredictionResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  const impactsRisk = useMemo(() => {
    const top = result?.prediction.explanation.risk.top_positive ?? [];
    const bottom = result?.prediction.explanation.risk.top_negative ?? [];
    return [...top, ...bottom]
      .map((x) => ({
        feature: x.feature,
        impact: Number(x.impact.toFixed(4)),
      }))
      .sort((a, b) => Math.abs(b.impact) - Math.abs(a.impact));
  }, [result]);

  const impactsSeverity = useMemo(() => {
    const top = result?.prediction.explanation.severity.top_positive ?? [];
    const bottom = result?.prediction.explanation.severity.top_negative ?? [];
    return [...top, ...bottom]
      .map((x) => ({
        feature: x.feature,
        impact: Number(x.impact.toFixed(4)),
      }))
      .sort((a, b) => Math.abs(b.impact) - Math.abs(a.impact));
  }, [result]);

  const groupedFields = useMemo(() => {
    const grouped = sectionOrder.map((section) => ({
      section,
      fields: (Object.keys(form) as (keyof PatientInput)[]).filter(
        (key) => fieldConfig[key].section === section
      ),
    }));
    return grouped;
  }, [form]);

  const setValue = (key: keyof PatientInput, value: number) => {
    setForm((p) => ({ ...p, [key]: value }));
  };

  const submit = async () => {
    setLoading(true);
    setError("");
    try {
      const { data } = await api.post<PredictionResponse>("/predict", form);
      setResult(data);
    } catch (e: any) {
      setError(e?.response?.data?.detail || "Prediction failed");
    } finally {
      setLoading(false);
    }
  };

  const risk = result?.prediction.risk;
  const severity = result?.prediction.severity;
  const riskPercent = ((risk?.probability || 0) * 100).toFixed(1);
  const activeTriggers = triggerKeys.filter((key) => Number(form[key]) > 0).length;

  const triggerData = [
    { name: "Active", value: activeTriggers },
    { name: "Inactive", value: triggerKeys.length - activeTriggers },
  ];

  const lifestyleData = [
    { metric: "Sleep Hours", value: form.sleep_hours, target: lifestyleTargets.sleep_hours },
    { metric: "Sleep Quality", value: form.sleep_quality, target: lifestyleTargets.sleep_quality },
    { metric: "Stress", value: form.stress_level, target: lifestyleTargets.stress_level },
    { metric: "Hydration", value: form.hydration, target: lifestyleTargets.hydration },
    { metric: "Exercise", value: form.exercise, target: lifestyleTargets.exercise },
    { metric: "Screen", value: form.screen_time, target: lifestyleTargets.screen_time },
  ];

  const radarData = [
    { metric: "Risk", value: Number((((risk?.probability ?? 0) * 10).toFixed(2))), fullMark: 10 },
    { metric: "Expected", value: severity?.expected ?? 0, fullMark: 10 },
    { metric: "If Migraine", value: severity?.if_migraine ?? 0, fullMark: 10 },
    { metric: "Stress", value: form.stress_level, fullMark: 10 },
    { metric: "Sleep", value: form.sleep_quality, fullMark: 10 },
  ];

  const resetDefaults = () => {
    setForm(defaults);
    setError("");
  };

  return (
    <div className="appShell">
      <header className="hero card">
        <div className="heroGlow" />
        <div>
          <p className="eyebrow">Clinical AI Suite</p>
          <h1>Migraine Risk & Severity Prediction</h1>
          <p className="subtitle">Professional decision support with explainable model insights for proactive care planning.</p>
        </div>
        <div className="heroMeta">
          <div className="metaItem">
            <span>API</span>
            <strong>Connected</strong>
          </div>
          <div className="metaItem">
            <span>Models</span>
            <strong>Ensemble</strong>
          </div>
          <div className="metaItem">
            <span>Triggers</span>
            <strong>{activeTriggers}/{triggerKeys.length}</strong>
          </div>
        </div>
      </header>

      <main className="dashboard">
        <section className="card formCard">
          <div className="cardHeader">
            <h2>Patient Inputs</h2>
            <p>Complete the profile to generate a calibrated prediction.</p>
          </div>
          <div className="sections">
            {groupedFields.map(({ section, fields }) => (
              <div key={section} className="formSection">
                <h3>{section}</h3>
                <div className="inputs">
                  {fields.map((key) => {
                    const cfg = fieldConfig[key];
                    const value = form[key];
                    return (
                      <label key={key} className="inputRow">
                        <span>{cfg.label}</span>
                        <input
                          type="number"
                          min={cfg.min}
                          max={cfg.max}
                          step={cfg.step}
                          value={value}
                          onChange={(e) => setValue(key, Number(e.target.value))}
                        />
                        <small>
                          Range: {cfg.min} - {cfg.max}{cfg.binary ? " (binary)" : ""}
                        </small>
                      </label>
                    );
                  })}
                </div>
              </div>
            ))}
          </div>
          <div className="actions">
            <button className="secondary" onClick={resetDefaults} disabled={loading}>
              Reset
            </button>
            <button className="primary" onClick={submit} disabled={loading}>
              {loading ? "Predicting..." : "Run Prediction"}
            </button>
          </div>
          {error && <p className="error">{error}</p>}
        </section>

        <section className="card resultCard">
          <div className="cardHeader">
            <h2>Clinical Summary</h2>
            <p>Concise outcomes with confidence and model traceability.</p>
          </div>
          {!result && <p className="emptyState">Run a prediction to unlock advanced analytics and model diagnostics.</p>}
          {result && (
            <div className="result">
              <div className="gaugeWrap">
                <div className="gauge" style={{ background: `conic-gradient(#2563eb ${riskPercent}%, #e2e8f0 0)` }}>
                  <div className="gaugeInner">
                    <span>{riskPercent}%</span>
                    <small>Risk</small>
                  </div>
                </div>
                <div>
                  <div className="badge">Risk Band: {risk?.risk_band.toUpperCase()}</div>
                  <p>Occurrence: <strong>{risk?.occurrence ? "Likely" : "Unlikely"}</strong></p>
                </div>
              </div>

              <div className="metricGrid">
                <article className="metric">
                  <span>Severity if Migraine</span>
                  <strong>{severity?.if_migraine.toFixed(2)}/10</strong>
                </article>
                <article className="metric">
                  <span>Expected Severity</span>
                  <strong>{severity?.expected.toFixed(2)}/10</strong>
                </article>
              </div>

              <div className="quickPills">
                <span className="pill">Probability: {riskPercent}%</span>
                <span className="pill">Band: {risk?.risk_band.toUpperCase()}</span>
                <span className="pill">Outcome: {risk?.occurrence ? "Likely" : "Unlikely"}</span>
              </div>

              <div className="modelMeta">
                <p><strong>Risk Model:</strong> {result.prediction.model.classification}</p>
                <p><strong>Severity Model:</strong> {result.prediction.model.regression}</p>
                <p><strong>Trained At:</strong> {result.prediction.model.trained_at}</p>
              </div>
            </div>
          )}

          <div className="sparkCard">
            <h3>Lifestyle Balance vs Targets</h3>
            <div className="miniChart">
              <ResponsiveContainer>
                <LineChart data={lifestyleData}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#dbe5ff" />
                  <XAxis dataKey="metric" />
                  <YAxis domain={[0, 10]} />
                  <Tooltip />
                  <Legend />
                  <Line type="monotone" dataKey="value" stroke="#2563eb" strokeWidth={2.5} />
                  <Line type="monotone" dataKey="target" stroke="#6366f1" strokeDasharray="5 5" />
                </LineChart>
              </ResponsiveContainer>
            </div>
          </div>
        </section>

        <section className="card full vizBoard">
          <div className="cardHeader">
            <h2>Insight Visualizations</h2>
            <p>Expanded views for explainability, trigger composition, and patient profile dynamics.</p>
          </div>
          <div className="vizGrid">
            <article className="vizCard">
              <h3>Trigger Composition</h3>
              <div className="chartWrap compact">
                <ResponsiveContainer>
                  <PieChart>
                    <Pie data={triggerData} dataKey="value" nameKey="name" innerRadius={55} outerRadius={85} paddingAngle={3}>
                      <Cell fill="#2563eb" />
                      <Cell fill="#dbe6ff" />
                    </Pie>
                    <Tooltip />
                    <Legend />
                  </PieChart>
                </ResponsiveContainer>
              </div>
            </article>

            <article className="vizCard">
              <h3>Clinical Radar</h3>
              <div className="chartWrap compact">
                <ResponsiveContainer>
                  <RadarChart data={radarData}>
                    <PolarGrid stroke="#dbe5ff" />
                    <PolarAngleAxis dataKey="metric" />
                    <PolarRadiusAxis angle={30} domain={[0, 10]} />
                    <Radar name="Profile" dataKey="value" stroke="#4f46e5" fill="#6366f1" fillOpacity={0.35} />
                    <Tooltip />
                  </RadarChart>
                </ResponsiveContainer>
              </div>
            </article>

            <article className="vizCard wide">
              <h3>Risk Driver Impact</h3>
              {impactsRisk.length === 0 ? (
                <p className="emptyState">Run a prediction to view risk explainability.</p>
              ) : (
                <div className="chartWrap">
                  <ResponsiveContainer>
                    <BarChart data={impactsRisk.slice(0, 12)} layout="vertical" margin={{ left: 16, right: 16 }}>
                      <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                      <XAxis type="number" />
                      <YAxis
                        type="category"
                        width={150}
                        dataKey="feature"
                        tickFormatter={(value) => formatFeatureName(value)}
                      />
                      <Tooltip labelFormatter={(value) => formatFeatureName(String(value))} />
                      <Bar dataKey="impact" radius={[0, 6, 6, 0]}>
                        {impactsRisk.slice(0, 12).map((item) => (
                          <Cell key={item.feature} fill={item.impact >= 0 ? "#2563eb" : "#dc2626"} />
                        ))}
                      </Bar>
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              )}
            </article>

            <article className="vizCard wide">
              <h3>Severity Driver Impact</h3>
              {impactsSeverity.length === 0 ? (
                <p className="emptyState">Run a prediction to view severity explainability.</p>
              ) : (
                <div className="chartWrap">
                  <ResponsiveContainer>
                    <BarChart data={impactsSeverity.slice(0, 12)} layout="vertical" margin={{ left: 16, right: 16 }}>
                      <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                      <XAxis type="number" />
                      <YAxis
                        type="category"
                        width={150}
                        dataKey="feature"
                        tickFormatter={(value) => formatFeatureName(value)}
                      />
                      <Tooltip labelFormatter={(value) => formatFeatureName(String(value))} />
                      <Bar dataKey="impact" radius={[0, 6, 6, 0]}>
                        {impactsSeverity.slice(0, 12).map((item) => (
                          <Cell key={item.feature} fill={item.impact >= 0 ? "#7c3aed" : "#ea580c"} />
                        ))}
                      </Bar>
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              )}
            </article>
          </div>
        </section>
      </main>
    </div>
  );
}
