import { useState, useEffect, useCallback } from "react";
import {
  BarChart, Bar, XAxis, YAxis, CartesianGrid, Tooltip, Legend, ResponsiveContainer,
  ScatterChart, Scatter, RadarChart, Radar, PolarGrid, PolarAngleAxis, PolarRadiusAxis,
  LineChart, Line, PieChart, Pie, Cell, AreaChart, Area
} from "recharts";

const API = "http://localhost:8000/api";

const COLORS = {
  live: "#1D9E75", die: "#D85A30", male: "#378ADD", female: "#D4537E",
  patient: "#533AB7", nonPatient: "#639922", accent: "#1D9E75",
  grid: "#e5e7eb", muted: "#6b7280"
};

const CARD_COLORS = ["#E1F5EE","#FAECE7","#E6F1FB","#FAEEDA","#FBEAF0","#EAF3DE"];
const CARD_TEXT = ["#0F6E56","#993C1D","#185FA5","#854F0B","#993556","#3B6D11"];

function StatCard({ label, value, sub, colorIdx = 0 }) {
  return (
    <div style={{
      background: CARD_COLORS[colorIdx % CARD_COLORS.length],
      borderRadius: 14, padding: "18px 22px", minWidth: 0,
    }}>
      <p style={{ margin: 0, fontSize: 12, fontWeight: 500, color: CARD_TEXT[colorIdx], textTransform: "uppercase", letterSpacing: "0.06em" }}>{label}</p>
      <p style={{ margin: "6px 0 2px", fontSize: 28, fontWeight: 700, color: CARD_TEXT[colorIdx] }}>{value}</p>
      {sub && <p style={{ margin: 0, fontSize: 12, color: CARD_TEXT[colorIdx], opacity: 0.8 }}>{sub}</p>}
    </div>
  );
}

function SectionHeader({ title, subtitle }) {
  return (
    <div style={{ marginBottom: 20 }}>
      <h2 style={{ margin: 0, fontSize: 20, fontWeight: 700, color: "#111827" }}>{title}</h2>
      {subtitle && <p style={{ margin: "4px 0 0", fontSize: 13, color: "#6b7280" }}>{subtitle}</p>}
    </div>
  );
}

function LoadingSpinner() {
  return (
    <div style={{ display: "flex", alignItems: "center", justifyContent: "center", padding: 60 }}>
      <div style={{
        width: 36, height: 36, borderRadius: "50%",
        border: "3px solid #e5e7eb", borderTopColor: "#1D9E75",
        animation: "spin 0.8s linear infinite"
      }} />
    </div>
  );
}

// ─── HEPATITIS TAB ────────────────────────────────────────────────────────────
function HepatitisTab() {
  const [summary, setSummary] = useState(null);
  const [ageDist, setAgeDist] = useState([]);
  const [symptoms, setSymptoms] = useState([]);
  const [labValues, setLabValues] = useState([]);
  const [scatter, setScatter] = useState([]);
  const [records, setRecords] = useState({ total: 0, data: [] });
  const [costs, setCosts] = useState([]);
  const [page, setPage] = useState(1);
  const [outcomeFilter, setOutcomeFilter] = useState("ALL");
  const [scatterX, setScatterX] = useState("bilirubin");
  const [scatterY, setScatterY] = useState("albumin");
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    setLoading(true);
    Promise.all([
      fetch(`${API}/hepatitis/summary`).then(r => r.json()),
      fetch(`${API}/hepatitis/age-distribution`).then(r => r.json()),
      fetch(`${API}/hepatitis/symptoms`).then(r => r.json()),
      fetch(`${API}/hepatitis/lab-values`).then(r => r.json()),
      fetch(`${API}/hepatitis/costs`).then(r => r.json()),
    ]).then(([s, a, sy, l, c]) => {
      setSummary(s); setAgeDist(a); setSymptoms(sy); setLabValues(l); setCosts(c);
      setLoading(false);
    });
  }, []);

  useEffect(() => {
    fetch(`${API}/hepatitis/scatter?x=${scatterX}&y=${scatterY}`).then(r => r.json()).then(setScatter);
  }, [scatterX, scatterY]);

  useEffect(() => {
    const q = outcomeFilter === "ALL" ? "" : `&outcome=${outcomeFilter}`;
    fetch(`${API}/hepatitis/records?page=${page}&limit=15${q}`).then(r => r.json()).then(setRecords);
  }, [page, outcomeFilter]);

  if (loading) return <LoadingSpinner />;

  const liveData = scatter.filter(d => d.outcome === "LIVE");
  const dieData = scatter.filter(d => d.outcome === "DIE");
  const labChartData = labValues.map(l => ({ name: l.name, "Survived (mean)": l.live_mean, "Died (mean)": l.die_mean }));

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 32 }}>
      {/* Summary Cards */}
      <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(150px, 1fr))", gap: 14 }}>
        <StatCard label="Total Patients" value={summary.total_patients} sub="Records" colorIdx={0} />
        <StatCard label="Survival Rate" value={`${summary.survival_rate}%`} sub={`${summary.live} survived`} colorIdx={0} />
        <StatCard label="Mortality" value={`${(100 - summary.survival_rate).toFixed(1)}%`} sub={`${summary.die} deceased`} colorIdx={1} />
        <StatCard label="Avg Age" value={summary.avg_age} sub="years" colorIdx={2} />
        <StatCard label="Male" value={summary.male_count} sub="patients" colorIdx={3} />
        <StatCard label="Female" value={summary.female_count} sub="patients" colorIdx={4} />
      </div>

      {/* Outcome Pie + Age Distribution */}
      <div style={{ display: "grid", gridTemplateColumns: "1fr 2fr", gap: 20 }}>
        <div style={{ background: "#fff", borderRadius: 16, border: "1px solid #f0f0f0", padding: "20px 16px" }}>
          <SectionHeader title="Outcome Split" subtitle="Live vs Die" />
          <ResponsiveContainer width="100%" height={220}>
            <PieChart>
              <Pie data={[{ name: "Live", value: summary.live }, { name: "Die", value: summary.die }]}
                cx="50%" cy="50%" outerRadius={80} dataKey="value" label={({ name, percent }) => `${name} ${(percent * 100).toFixed(0)}%`}>
                <Cell fill={COLORS.live} />
                <Cell fill={COLORS.die} />
              </Pie>
              <Tooltip />
            </PieChart>
          </ResponsiveContainer>
        </div>
        <div style={{ background: "#fff", borderRadius: 16, border: "1px solid #f0f0f0", padding: "20px 16px" }}>
          <SectionHeader title="Age Distribution by Outcome" subtitle="Stacked by survival status" />
          <ResponsiveContainer width="100%" height={220}>
            <BarChart data={ageDist} margin={{ top: 5, right: 20, left: 0, bottom: 5 }}>
              <CartesianGrid strokeDasharray="3 3" stroke={COLORS.grid} />
              <XAxis dataKey="age_group" tick={{ fontSize: 11 }} />
              <YAxis tick={{ fontSize: 11 }} />
              <Tooltip />
              <Legend />
              <Bar dataKey="LIVE" fill={COLORS.live} radius={[4, 4, 0, 0]} />
              <Bar dataKey="DIE" fill={COLORS.die} radius={[4, 4, 0, 0]} />
            </BarChart>
          </ResponsiveContainer>
        </div>
      </div>

      {/* Lab Values Comparison */}
      <div style={{ background: "#fff", borderRadius: 16, border: "1px solid #f0f0f0", padding: "20px 16px" }}>
        <SectionHeader title="Lab Values — Survived vs Died" subtitle="Mean values by outcome group" />
        <ResponsiveContainer width="100%" height={280}>
          <BarChart data={labChartData} margin={{ top: 5, right: 20, left: 0, bottom: 30 }}>
            <CartesianGrid strokeDasharray="3 3" stroke={COLORS.grid} />
            <XAxis dataKey="name" tick={{ fontSize: 11 }} angle={-20} textAnchor="end" interval={0} />
            <YAxis tick={{ fontSize: 11 }} />
            <Tooltip />
            <Legend />
            <Bar dataKey="Survived (mean)" fill={COLORS.live} radius={[4, 4, 0, 0]} />
            <Bar dataKey="Died (mean)" fill={COLORS.die} radius={[4, 4, 0, 0]} />
          </BarChart>
        </ResponsiveContainer>
      </div>

      {/* Symptoms Prevalence */}
      <div style={{ background: "#fff", borderRadius: 16, border: "1px solid #f0f0f0", padding: "20px 16px" }}>
        <SectionHeader title="Symptom Prevalence" subtitle="% of patients with each symptom" />
        <ResponsiveContainer width="100%" height={260}>
          <BarChart data={symptoms} layout="vertical" margin={{ left: 20, right: 30 }}>
            <CartesianGrid strokeDasharray="3 3" stroke={COLORS.grid} />
            <XAxis type="number" domain={[0, 100]} tickFormatter={v => `${v}%`} tick={{ fontSize: 11 }} />
            <YAxis dataKey="symptom" type="category" tick={{ fontSize: 11 }} width={110} />
            <Tooltip formatter={v => `${v}%`} />
            <Bar dataKey="prevalence" fill="#378ADD" radius={[0, 4, 4, 0]} />
          </BarChart>
        </ResponsiveContainer>
      </div>

      {/* Scatter Plot */}
      <div style={{ background: "#fff", borderRadius: 16, border: "1px solid #f0f0f0", padding: "20px 16px" }}>
        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "flex-start", flexWrap: "wrap", gap: 12, marginBottom: 16 }}>
          <SectionHeader title="Lab Value Correlations" subtitle="Scatter plot by survival outcome" />
          <div style={{ display: "flex", gap: 10 }}>
            {[["X Axis", scatterX, setScatterX], ["Y Axis", scatterY, setScatterY]].map(([label, val, setter]) => (
              <div key={label}>
                <label style={{ fontSize: 11, color: COLORS.muted, display: "block", marginBottom: 4 }}>{label}</label>
                <select value={val} onChange={e => setter(e.target.value)}
                  style={{ fontSize: 12, padding: "5px 8px", borderRadius: 8, border: "1px solid #e5e7eb", background: "#f9fafb", cursor: "pointer" }}>
                  {["bilirubin","alk_phosphate","sgot","albumin","protime","age"].map(c =>
                    <option key={c} value={c}>{c.replace(/_/g, " ")}</option>)}
                </select>
              </div>
            ))}
          </div>
        </div>
        <ResponsiveContainer width="100%" height={300}>
          <ScatterChart margin={{ top: 10, right: 20, bottom: 10, left: 10 }}>
            <CartesianGrid strokeDasharray="3 3" stroke={COLORS.grid} />
            <XAxis dataKey="x" name={scatterX} type="number" tick={{ fontSize: 11 }} label={{ value: scatterX, position: "insideBottom", offset: -5, fontSize: 11 }} />
            <YAxis dataKey="y" name={scatterY} type="number" tick={{ fontSize: 11 }} />
            <Tooltip cursor={{ strokeDasharray: "3 3" }} formatter={(v, n) => [v?.toFixed ? v.toFixed(2) : v, n]} />
            <Legend />
            <Scatter name="Survived" data={liveData.map(d => ({ x: d[scatterX], y: d[scatterY], ...d }))} fill={COLORS.live} fillOpacity={0.7} r={4} />
            <Scatter name="Died" data={dieData.map(d => ({ x: d[scatterX], y: d[scatterY], ...d }))} fill={COLORS.die} fillOpacity={0.7} r={4} />
          </ScatterChart>
        </ResponsiveContainer>
      </div>

      {/* Test Costs */}
      <div style={{ background: "#fff", borderRadius: 16, border: "1px solid #f0f0f0", padding: "20px 16px" }}>
        <SectionHeader title="Diagnostic Test Costs" subtitle="Cost in CAD by test type" />
        <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fill, minmax(180px, 1fr))", gap: 10 }}>
          {costs.map((c, i) => (
            <div key={c.test} style={{
              background: c.delay === "delayed" ? "#FFF7ED" : "#F0FDF4",
              borderRadius: 10, padding: "12px 14px",
              border: `1px solid ${c.delay === "delayed" ? "#fed7aa" : "#bbf7d0"}`
            }}>
              <p style={{ margin: 0, fontSize: 12, fontWeight: 600, color: c.delay === "delayed" ? "#9a3412" : "#14532d" }}>{c.test}</p>
              <p style={{ margin: "4px 0 0", fontSize: 18, fontWeight: 700, color: c.delay === "delayed" ? "#ea580c" : "#16a34a" }}>
                ${c.cost.toFixed(2)}
              </p>
              <span style={{
                fontSize: 10, padding: "2px 8px", borderRadius: 20,
                background: c.delay === "delayed" ? "#fed7aa" : "#bbf7d0",
                color: c.delay === "delayed" ? "#9a3412" : "#166534",
                display: "inline-block", marginTop: 4
              }}>{c.delay}</span>
            </div>
          ))}
        </div>
      </div>

      {/* Records Table */}
      <div style={{ background: "#fff", borderRadius: 16, border: "1px solid #f0f0f0", padding: "20px 16px" }}>
        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 16, flexWrap: "wrap", gap: 10 }}>
          <SectionHeader title={`Patient Records (${records.total})`} subtitle="Raw data table" />
          <select value={outcomeFilter} onChange={e => { setOutcomeFilter(e.target.value); setPage(1); }}
            style={{ fontSize: 12, padding: "6px 10px", borderRadius: 8, border: "1px solid #e5e7eb", background: "#f9fafb" }}>
            <option value="ALL">All Outcomes</option>
            <option value="LIVE">Survived</option>
            <option value="DIE">Deceased</option>
          </select>
        </div>
        <div style={{ overflowX: "auto" }}>
          <table style={{ width: "100%", borderCollapse: "collapse", fontSize: 12 }}>
            <thead>
              <tr style={{ background: "#f9fafb" }}>
                {["Outcome","Age","Sex","Bilirubin","ALK Phos","SGOT","Albumin","Protime","Histology"].map(h =>
                  <th key={h} style={{ padding: "8px 10px", textAlign: "left", fontWeight: 600, color: "#374151", borderBottom: "1px solid #e5e7eb", whiteSpace: "nowrap" }}>{h}</th>)}
              </tr>
            </thead>
            <tbody>
              {records.data.map((r, i) => (
                <tr key={i} style={{ background: i % 2 === 0 ? "#fff" : "#fafafa" }}>
                  <td style={{ padding: "8px 10px" }}>
                    <span style={{
                      padding: "2px 10px", borderRadius: 20, fontSize: 11, fontWeight: 600,
                      background: r.outcome === "LIVE" ? "#D1FAE5" : "#FEE2E2",
                      color: r.outcome === "LIVE" ? "#065F46" : "#991B1B"
                    }}>{r.outcome}</span>
                  </td>
                  <td style={{ padding: "8px 10px", color: "#374151" }}>{r.age}</td>
                  <td style={{ padding: "8px 10px", color: "#374151" }}>{r.sex}</td>
                  <td style={{ padding: "8px 10px", color: "#374151" }}>{r.bilirubin}</td>
                  <td style={{ padding: "8px 10px", color: "#374151" }}>{r.alk_phosphate}</td>
                  <td style={{ padding: "8px 10px", color: "#374151" }}>{r.sgot}</td>
                  <td style={{ padding: "8px 10px", color: "#374151" }}>{r.albumin}</td>
                  <td style={{ padding: "8px 10px", color: "#374151" }}>{r.protime}</td>
                  <td style={{ padding: "8px 10px", color: "#374151" }}>{r.histology}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginTop: 14 }}>
          <span style={{ fontSize: 12, color: COLORS.muted }}>Page {page} of {Math.ceil(records.total / 15)}</span>
          <div style={{ display: "flex", gap: 8 }}>
            <button onClick={() => setPage(p => Math.max(1, p - 1))} disabled={page === 1}
              style={{ padding: "5px 14px", borderRadius: 8, border: "1px solid #e5e7eb", background: page === 1 ? "#f3f4f6" : "#fff", cursor: page === 1 ? "default" : "pointer", fontSize: 12 }}>← Prev</button>
            <button onClick={() => setPage(p => p + 1)} disabled={page >= Math.ceil(records.total / 15)}
              style={{ padding: "5px 14px", borderRadius: 8, border: "1px solid #e5e7eb", background: "#fff", cursor: "pointer", fontSize: 12 }}>Next →</button>
          </div>
        </div>
      </div>
    </div>
  );
}

// ─── ILPD TAB ─────────────────────────────────────────────────────────────────
function ILPDTab() {
  const [summary, setSummary] = useState(null);
  const [ageGender, setAgeGender] = useState([]);
  const [labComp, setLabComp] = useState([]);
  const [scatter, setScatter] = useState([]);
  const [records, setRecords] = useState({ total: 0, data: [] });
  const [corr, setCorr] = useState([]);
  const [page, setPage] = useState(1);
  const [labelFilter, setLabelFilter] = useState("ALL");
  const [scatterX, setScatterX] = useState("total_bilirubin");
  const [scatterY, setScatterY] = useState("albumin");
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    setLoading(true);
    Promise.all([
      fetch(`${API}/ilpd/summary`).then(r => r.json()),
      fetch(`${API}/ilpd/age-gender`).then(r => r.json()),
      fetch(`${API}/ilpd/lab-comparison`).then(r => r.json()),
      fetch(`${API}/ilpd/correlation`).then(r => r.json()),
    ]).then(([s, a, l, c]) => {
      setSummary(s); setAgeGender(a); setLabComp(l); setCorr(c);
      setLoading(false);
    });
  }, []);

  useEffect(() => {
    fetch(`${API}/ilpd/scatter?x=${scatterX}&y=${scatterY}`).then(r => r.json()).then(setScatter);
  }, [scatterX, scatterY]);

  useEffect(() => {
    const q = labelFilter === "ALL" ? "" : `&label=${encodeURIComponent(labelFilter)}`;
    fetch(`${API}/ilpd/records?page=${page}&limit=15${q}`).then(r => r.json()).then(setRecords);
  }, [page, labelFilter]);

  if (loading) return <LoadingSpinner />;

  const ageGrouped = {};
  ageGender.forEach(d => {
    if (!ageGrouped[d.age_group]) ageGrouped[d.age_group] = { age_group: d.age_group, male_patient: 0, female_patient: 0, male_non: 0, female_non: 0 };
    const key = `${d.gender.toLowerCase()}_${d.label === "Liver Patient" ? "patient" : "non"}`;
    ageGrouped[d.age_group][key] = (ageGrouped[d.age_group][key] || 0) + d.count;
  });
  const ageData = Object.values(ageGrouped);

  const patData = scatter.filter(d => d.label === "Liver Patient");
  const nonData = scatter.filter(d => d.label === "Non-Patient");

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 32 }}>
      {/* Summary */}
      <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(150px, 1fr))", gap: 14 }}>
        <StatCard label="Total Records" value={summary.total} sub="ILPD dataset" colorIdx={0} />
        <StatCard label="Liver Patients" value={summary.liver_patients} sub={`${summary.patient_rate}% of total`} colorIdx={1} />
        <StatCard label="Non-Patients" value={summary.non_patients} sub="Control group" colorIdx={2} />
        <StatCard label="Avg Age" value={summary.avg_age} sub="years" colorIdx={3} />
        <StatCard label="Male" value={summary.male_count} sub="patients" colorIdx={4} />
        <StatCard label="Female" value={summary.female_count} sub="patients" colorIdx={5} />
      </div>

      {/* Pie + Age-Gender */}
      <div style={{ display: "grid", gridTemplateColumns: "1fr 2fr", gap: 20 }}>
        <div style={{ background: "#fff", borderRadius: 16, border: "1px solid #f0f0f0", padding: "20px 16px" }}>
          <SectionHeader title="Patient Split" />
          <ResponsiveContainer width="100%" height={220}>
            <PieChart>
              <Pie data={[{ name: "Liver Patient", value: summary.liver_patients }, { name: "Non-Patient", value: summary.non_patients }]}
                cx="50%" cy="50%" outerRadius={80} dataKey="value" label={({ name, percent }) => `${(percent * 100).toFixed(0)}%`}>
                <Cell fill={COLORS.patient} />
                <Cell fill={COLORS.nonPatient} />
              </Pie>
              <Tooltip />
              <Legend />
            </PieChart>
          </ResponsiveContainer>
        </div>
        <div style={{ background: "#fff", borderRadius: 16, border: "1px solid #f0f0f0", padding: "20px 16px" }}>
          <SectionHeader title="Age & Gender Distribution" subtitle="Patients vs Non-patients" />
          <ResponsiveContainer width="100%" height={220}>
            <BarChart data={ageData} margin={{ top: 5, right: 10, left: 0, bottom: 5 }}>
              <CartesianGrid strokeDasharray="3 3" stroke={COLORS.grid} />
              <XAxis dataKey="age_group" tick={{ fontSize: 11 }} />
              <YAxis tick={{ fontSize: 11 }} />
              <Tooltip />
              <Legend iconSize={10} wrapperStyle={{ fontSize: 11 }} />
              <Bar dataKey="male_patient" name="Male Patient" fill={COLORS.male} radius={[3, 3, 0, 0]} stackId="p" />
              <Bar dataKey="female_patient" name="Female Patient" fill={COLORS.female} radius={[3, 3, 0, 0]} stackId="p" />
            </BarChart>
          </ResponsiveContainer>
        </div>
      </div>

      {/* Lab Comparison */}
      <div style={{ background: "#fff", borderRadius: 16, border: "1px solid #f0f0f0", padding: "20px 16px" }}>
        <SectionHeader title="Lab Markers — Patients vs Non-Patients" subtitle="Mean values comparison" />
        <ResponsiveContainer width="100%" height={300}>
          <BarChart data={labComp} margin={{ top: 5, right: 20, left: 0, bottom: 40 }}>
            <CartesianGrid strokeDasharray="3 3" stroke={COLORS.grid} />
            <XAxis dataKey="name" tick={{ fontSize: 10 }} angle={-25} textAnchor="end" interval={0} />
            <YAxis tick={{ fontSize: 11 }} />
            <Tooltip formatter={v => v?.toFixed ? v.toFixed(2) : v} />
            <Legend />
            <Bar dataKey="patient_mean" name="Liver Patient (mean)" fill={COLORS.patient} radius={[4, 4, 0, 0]} />
            <Bar dataKey="non_patient_mean" name="Non-Patient (mean)" fill={COLORS.nonPatient} radius={[4, 4, 0, 0]} />
          </BarChart>
        </ResponsiveContainer>
      </div>

      {/* Scatter */}
      <div style={{ background: "#fff", borderRadius: 16, border: "1px solid #f0f0f0", padding: "20px 16px" }}>
        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "flex-start", flexWrap: "wrap", gap: 12, marginBottom: 16 }}>
          <SectionHeader title="Feature Scatter Plot" subtitle="Sample of 300 records" />
          <div style={{ display: "flex", gap: 10 }}>
            {[["X Axis", scatterX, setScatterX], ["Y Axis", scatterY, setScatterY]].map(([label, val, setter]) => (
              <div key={label}>
                <label style={{ fontSize: 11, color: COLORS.muted, display: "block", marginBottom: 4 }}>{label}</label>
                <select value={val} onChange={e => setter(e.target.value)}
                  style={{ fontSize: 12, padding: "5px 8px", borderRadius: 8, border: "1px solid #e5e7eb", background: "#f9fafb" }}>
                  {["age","total_bilirubin","direct_bilirubin","alk_phosphotase","alamine_aminotransferase","aspartate_aminotransferase","total_proteins","albumin","ag_ratio"].map(c =>
                    <option key={c} value={c}>{c.replace(/_/g, " ")}</option>)}
                </select>
              </div>
            ))}
          </div>
        </div>
        <ResponsiveContainer width="100%" height={300}>
          <ScatterChart margin={{ top: 10, right: 20, bottom: 20, left: 10 }}>
            <CartesianGrid strokeDasharray="3 3" stroke={COLORS.grid} />
            <XAxis dataKey="x" type="number" name={scatterX} tick={{ fontSize: 11 }} label={{ value: scatterX.replace(/_/g," "), position: "insideBottom", offset: -10, fontSize: 11 }} />
            <YAxis dataKey="y" type="number" name={scatterY} tick={{ fontSize: 11 }} />
            <Tooltip cursor={{ strokeDasharray: "3 3" }} formatter={(v, n) => [v?.toFixed ? v.toFixed(2) : v, n]} />
            <Legend />
            <Scatter name="Liver Patient" data={patData.map(d => ({ x: d[scatterX], y: d[scatterY] }))} fill={COLORS.patient} fillOpacity={0.6} r={4} />
            <Scatter name="Non-Patient" data={nonData.map(d => ({ x: d[scatterX], y: d[scatterY] }))} fill={COLORS.nonPatient} fillOpacity={0.6} r={4} />
          </ScatterChart>
        </ResponsiveContainer>
      </div>

      {/* Records Table */}
      <div style={{ background: "#fff", borderRadius: 16, border: "1px solid #f0f0f0", padding: "20px 16px" }}>
        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 16, flexWrap: "wrap", gap: 10 }}>
          <SectionHeader title={`ILPD Records (${records.total})`} subtitle="Filtered patient data" />
          <select value={labelFilter} onChange={e => { setLabelFilter(e.target.value); setPage(1); }}
            style={{ fontSize: 12, padding: "6px 10px", borderRadius: 8, border: "1px solid #e5e7eb", background: "#f9fafb" }}>
            <option value="ALL">All Records</option>
            <option value="Liver Patient">Liver Patients</option>
            <option value="Non-Patient">Non-Patients</option>
          </select>
        </div>
        <div style={{ overflowX: "auto" }}>
          <table style={{ width: "100%", borderCollapse: "collapse", fontSize: 12 }}>
            <thead>
              <tr style={{ background: "#f9fafb" }}>
                {["Label","Age","Gender","Total Bili","Direct Bili","ALK Phos","ALT","AST","Total Prot","Albumin","A/G Ratio"].map(h =>
                  <th key={h} style={{ padding: "8px 10px", textAlign: "left", fontWeight: 600, color: "#374151", borderBottom: "1px solid #e5e7eb", whiteSpace: "nowrap" }}>{h}</th>)}
              </tr>
            </thead>
            <tbody>
              {records.data.map((r, i) => (
                <tr key={i} style={{ background: i % 2 === 0 ? "#fff" : "#fafafa" }}>
                  <td style={{ padding: "8px 10px" }}>
                    <span style={{
                      padding: "2px 10px", borderRadius: 20, fontSize: 11, fontWeight: 600,
                      background: r.label === "Liver Patient" ? "#EDE9FE" : "#ECFDF5",
                      color: r.label === "Liver Patient" ? "#5B21B6" : "#065F46"
                    }}>{r.label}</span>
                  </td>
                  {["age","gender","total_bilirubin","direct_bilirubin","alk_phosphotase","alamine_aminotransferase","aspartate_aminotransferase","total_proteins","albumin","ag_ratio"].map(k =>
                    <td key={k} style={{ padding: "8px 10px", color: "#374151" }}>{typeof r[k] === "number" ? r[k].toFixed ? r[k].toFixed(2) : r[k] : r[k]}</td>
                  )}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginTop: 14 }}>
          <span style={{ fontSize: 12, color: COLORS.muted }}>Page {page} of {Math.ceil(records.total / 15)}</span>
          <div style={{ display: "flex", gap: 8 }}>
            <button onClick={() => setPage(p => Math.max(1, p - 1))} disabled={page === 1}
              style={{ padding: "5px 14px", borderRadius: 8, border: "1px solid #e5e7eb", background: page === 1 ? "#f3f4f6" : "#fff", cursor: page === 1 ? "default" : "pointer", fontSize: 12 }}>← Prev</button>
            <button onClick={() => setPage(p => p + 1)} disabled={page >= Math.ceil(records.total / 15)}
              style={{ padding: "5px 14px", borderRadius: 8, border: "1px solid #e5e7eb", background: "#fff", cursor: "pointer", fontSize: 12 }}>Next →</button>
          </div>
        </div>
      </div>
    </div>
  );
}

// ─── OVERVIEW TAB ─────────────────────────────────────────────────────────────
function OverviewTab() {
  const datasets = [
    {
      name: "Hepatitis Dataset", records: 155, features: 20, year: 1988, source: "UCI ML Repository",
      desc: "Hepatitis patient survival data with lab values, symptoms, and demographic features. Donated by G.Gong (CMU).",
      color: "#E1F5EE", textColor: "#0F6E56", borderColor: "#9FE1CB",
      features_list: ["Class (DIE/LIVE)","Age","Sex","Steroids","Antivirals","Fatigue","Malaise","Anorexia","Liver Big/Firm","Spiders","Ascites","Varices","Bilirubin","ALK Phosphate","SGOT","Albumin","Protime","Histology"],
      stats: [{ label: "Live", value: "123 (79%)" }, { label: "Die", value: "32 (21%)" }, { label: "Missing", value: "167 values" }]
    },
    {
      name: "Indian Liver Patient Dataset (ILPD)", records: 583, features: 11, year: 2012, source: "UCI ML Repository",
      desc: "Liver disease data from North East Andhra Pradesh, India. 416 liver patients and 167 non-patients.",
      color: "#EEEDFE", textColor: "#3C3489", borderColor: "#CECBF6",
      features_list: ["Age","Gender","Total Bilirubin","Direct Bilirubin","Alkaline Phosphotase","ALT","AST","Total Proteins","Albumin","A/G Ratio","Dataset (label)"],
      stats: [{ label: "Liver Patients", value: "416 (71%)" }, { label: "Non-Patients", value: "167 (29%)" }, { label: "Missing", value: "4 values" }]
    }
  ];

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 28 }}>
      <div style={{ background: "linear-gradient(135deg, #1D9E75 0%, #0F6E56 100%)", borderRadius: 20, padding: "32px 28px", color: "#fff" }}>
        <h1 style={{ margin: 0, fontSize: 26, fontWeight: 800, letterSpacing: "-0.5px" }}>🫀 Liver Disease Analytics</h1>
        <p style={{ margin: "10px 0 0", fontSize: 15, opacity: 0.9, lineHeight: 1.6 }}>
          A full-stack analytics platform for exploring hepatitis survival and Indian liver patient datasets.
          Built with Python FastAPI + React.
        </p>
        <div style={{ display: "flex", gap: 20, marginTop: 20, flexWrap: "wrap" }}>
          {[["2 Datasets","Combined analysis"],["738 Total Records","Across both datasets"],["31 Features","Combined columns"]].map(([v, l]) => (
            <div key={v} style={{ background: "rgba(255,255,255,0.15)", borderRadius: 12, padding: "10px 18px" }}>
              <p style={{ margin: 0, fontSize: 18, fontWeight: 700 }}>{v}</p>
              <p style={{ margin: 0, fontSize: 12, opacity: 0.8 }}>{l}</p>
            </div>
          ))}
        </div>
      </div>

      {datasets.map(ds => (
        <div key={ds.name} style={{ background: "#fff", borderRadius: 16, border: "1px solid #f0f0f0", padding: "24px 22px" }}>
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "flex-start", flexWrap: "wrap", gap: 16 }}>
            <div style={{ flex: 1, minWidth: 260 }}>
              <div style={{ display: "flex", alignItems: "center", gap: 12, marginBottom: 10 }}>
                <span style={{ background: ds.color, color: ds.textColor, padding: "4px 14px", borderRadius: 20, fontSize: 12, fontWeight: 600, border: `1px solid ${ds.borderColor}` }}>{ds.year}</span>
                <span style={{ fontSize: 11, color: COLORS.muted }}>{ds.source}</span>
              </div>
              <h3 style={{ margin: 0, fontSize: 18, fontWeight: 700, color: "#111827" }}>{ds.name}</h3>
              <p style={{ margin: "8px 0 16px", fontSize: 13, color: COLORS.muted, lineHeight: 1.6 }}>{ds.desc}</p>
              <div style={{ display: "flex", gap: 10, flexWrap: "wrap" }}>
                {ds.stats.map(s => (
                  <div key={s.label} style={{ background: "#f9fafb", borderRadius: 10, padding: "8px 14px", border: "1px solid #e5e7eb" }}>
                    <p style={{ margin: 0, fontSize: 10, color: COLORS.muted, textTransform: "uppercase", letterSpacing: "0.05em" }}>{s.label}</p>
                    <p style={{ margin: "2px 0 0", fontSize: 15, fontWeight: 700, color: "#111827" }}>{s.value}</p>
                  </div>
                ))}
              </div>
            </div>
            <div style={{ minWidth: 260 }}>
              <p style={{ margin: "0 0 10px", fontSize: 12, fontWeight: 600, color: "#374151", textTransform: "uppercase", letterSpacing: "0.05em" }}>Features ({ds.features})</p>
              <div style={{ display: "flex", flexWrap: "wrap", gap: 6 }}>
                {ds.features_list.map(f => (
                  <span key={f} style={{ background: ds.color, color: ds.textColor, padding: "3px 10px", borderRadius: 20, fontSize: 11, border: `1px solid ${ds.borderColor}` }}>{f}</span>
                ))}
              </div>
            </div>
          </div>
        </div>
      ))}

      <div style={{ background: "#fff", borderRadius: 16, border: "1px solid #f0f0f0", padding: "24px 22px" }}>
        <SectionHeader title="API Endpoints" subtitle="Available backend routes" />
        <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fill, minmax(300px, 1fr))", gap: 10 }}>
          {[
            ["GET /api/hepatitis/summary","Dataset statistics overview"],
            ["GET /api/hepatitis/age-distribution","Survival by age group"],
            ["GET /api/hepatitis/symptoms","Symptom prevalence"],
            ["GET /api/hepatitis/lab-values","Lab markers analysis"],
            ["GET /api/hepatitis/scatter","Lab value correlations"],
            ["GET /api/hepatitis/records","Paginated patient records"],
            ["GET /api/hepatitis/costs","Diagnostic test costs"],
            ["GET /api/ilpd/summary","ILPD dataset overview"],
            ["GET /api/ilpd/age-gender","Age & gender breakdown"],
            ["GET /api/ilpd/lab-comparison","Patient vs non-patient labs"],
            ["GET /api/ilpd/scatter","Feature scatter data"],
            ["GET /api/ilpd/records","Paginated ILPD records"],
            ["GET /api/ilpd/correlation","Feature correlations"],
          ].map(([ep, desc]) => (
            <div key={ep} style={{ background: "#f9fafb", borderRadius: 10, padding: "10px 14px", border: "1px solid #e5e7eb" }}>
              <code style={{ fontSize: 11, color: "#1D9E75", fontFamily: "monospace", display: "block", marginBottom: 4 }}>{ep}</code>
              <p style={{ margin: 0, fontSize: 12, color: COLORS.muted }}>{desc}</p>
            </div>
          ))}
        </div>
      </div>
    </div>
  );
}

// ─── ROOT APP ─────────────────────────────────────────────────────────────────
export default function App() {
  const [activeTab, setActiveTab] = useState("overview");

  const tabs = [
    { id: "overview", label: "📊 Overview" },
    { id: "hepatitis", label: "🧬 Hepatitis Dataset" },
    { id: "ilpd", label: "🫀 ILPD Dataset" },
  ];

  return (
    <div style={{ minHeight: "100vh", background: "#F8FAFC", fontFamily: "'Inter', sans-serif" }}>
      <style>{`
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
        * { box-sizing: border-box; }
        @keyframes spin { to { transform: rotate(360deg); } }
        button:hover { opacity: 0.85; }
        select:focus { outline: 2px solid #1D9E75; outline-offset: 2px; }
      `}</style>

      {/* Header */}
      <header style={{ background: "#fff", borderBottom: "1px solid #e5e7eb", position: "sticky", top: 0, zIndex: 100 }}>
        <div style={{ maxWidth: 1200, margin: "0 auto", padding: "0 20px", display: "flex", alignItems: "center", justifyContent: "space-between", height: 60 }}>
          <div style={{ display: "flex", alignItems: "center", gap: 10 }}>
            <div style={{ width: 32, height: 32, background: "#1D9E75", borderRadius: 8, display: "flex", alignItems: "center", justifyContent: "center", fontSize: 16 }}>🫀</div>
            <div>
              <h1 style={{ margin: 0, fontSize: 16, fontWeight: 700, color: "#111827", lineHeight: 1.2 }}>LiverAnalytics</h1>
              <p style={{ margin: 0, fontSize: 11, color: "#9CA3AF" }}>Medical Dataset Dashboard</p>
            </div>
          </div>
          <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
            <div style={{ width: 8, height: 8, borderRadius: "50%", background: "#1D9E75", animation: "pulse 2s infinite" }} />
            <span style={{ fontSize: 12, color: "#6b7280" }}>API Connected</span>
          </div>
        </div>
      </header>

      {/* Tabs */}
      <div style={{ background: "#fff", borderBottom: "1px solid #e5e7eb" }}>
        <div style={{ maxWidth: 1200, margin: "0 auto", padding: "0 20px", display: "flex", gap: 0, overflowX: "auto" }}>
          {tabs.map(t => (
            <button key={t.id} onClick={() => setActiveTab(t.id)}
              style={{
                padding: "14px 20px", border: "none", background: "transparent", cursor: "pointer", fontSize: 13, fontWeight: 500,
                color: activeTab === t.id ? "#1D9E75" : "#6b7280",
                borderBottom: activeTab === t.id ? "2px solid #1D9E75" : "2px solid transparent",
                whiteSpace: "nowrap", transition: "color 0.15s"
              }}>
              {t.label}
            </button>
          ))}
        </div>
      </div>

      {/* Content */}
      <main style={{ maxWidth: 1200, margin: "0 auto", padding: "28px 20px" }}>
        {activeTab === "overview" && <OverviewTab />}
        {activeTab === "hepatitis" && <HepatitisTab />}
        {activeTab === "ilpd" && <ILPDTab />}
      </main>
    </div>
  );
}
