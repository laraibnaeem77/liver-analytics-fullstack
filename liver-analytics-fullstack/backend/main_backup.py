from fastapi import FastAPI, Query
from fastapi.middleware.cors import CORSMiddleware
import pandas as pd
import numpy as np
from typing import Optional
import json

app = FastAPI(title="Liver Disease Analytics API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ─── Load Hepatitis Dataset ───────────────────────────────────────────────────
HEP_COLS = [
    "class", "age", "sex", "steroid", "antiviral", "fatigue",
    "malaise", "anorexia", "liver_big", "liver_firm", "spleen_palpable",
    "spiders", "ascites", "varices", "bilirubin", "alk_phosphate",
    "sgot", "albumin", "protime", "histology"
]

hep_df = pd.read_csv(
    "hepatitis.data",
    header=None,
    names=HEP_COLS,
    na_values="?"
)
# Decode categoricals
hep_df["class_label"] = hep_df["class"].map({1: "DIE", 2: "LIVE"})
hep_df["sex_label"] = hep_df["sex"].map({1: "Male", 2: "Female"})
binary_cols = ["steroid","antiviral","fatigue","malaise","anorexia",
               "liver_big","liver_firm","spleen_palpable","spiders",
               "ascites","varices","histology"]
for c in binary_cols:
    hep_df[c + "_label"] = hep_df[c].map({1: "No", 2: "Yes"})

# ─── Load ILPD Dataset ────────────────────────────────────────────────────────
ILPD_COLS = [
    "age", "gender", "total_bilirubin", "direct_bilirubin",
    "alk_phosphotase", "alamine_aminotransferase", "aspartate_aminotransferase",
    "total_proteins", "albumin", "ag_ratio", "dataset"
]
ilpd_df = pd.read_csv("Indian_Liver_Patient_Dataset__ILPD_.csv", header=None, names=ILPD_COLS)
ilpd_df["label"] = ilpd_df["dataset"].map({1: "Liver Patient", 2: "Non-Patient"})

# ─── Load Cost Data ───────────────────────────────────────────────────────────
def parse_cost_file(path):
    data = {}
    with open(path) as f:
        for line in f:
            line = line.strip()
            if ":" in line:
                k, v = line.split(":", 1)
                data[k.strip()] = v.strip()
    return data

cost_data = parse_cost_file("hepatitis.cost")
delay_data = parse_cost_file("hepatitis.delay")


# ═══════════════════════════════════════════════════════════════════════════════
# HEPATITIS ENDPOINTS
# ═══════════════════════════════════════════════════════════════════════════════

@app.get("/api/hepatitis/summary")
def hepatitis_summary():
    total = len(hep_df)
    live = int((hep_df["class"] == 2).sum())
    die = int((hep_df["class"] == 1).sum())
    missing = int(hep_df.isnull().sum().sum())
    avg_age = round(float(hep_df["age"].mean()), 1)
    return {
        "total_patients": total,
        "live": live,
        "die": die,
        "survival_rate": round(live / total * 100, 1),
        "missing_values": missing,
        "avg_age": avg_age,
        "male_count": int((hep_df["sex"] == 1).sum()),
        "female_count": int((hep_df["sex"] == 2).sum()),
    }

@app.get("/api/hepatitis/age-distribution")
def hep_age_distribution():
    bins = [10, 20, 30, 40, 50, 60, 70, 80, 90]
    labels = ["10-19","20-29","30-39","40-49","50-59","60-69","70-79","80+"]
    hep_df["age_group"] = pd.cut(hep_df["age"], bins=bins, labels=labels, right=False)
    grouped = hep_df.groupby(["age_group", "class_label"], observed=True).size().reset_index(name="count")
    result = {}
    for age_g in labels:
        result[age_g] = {"LIVE": 0, "DIE": 0}
    for _, row in grouped.iterrows():
        ag = str(row["age_group"])
        if ag in result:
            result[ag][row["class_label"]] = int(row["count"])
    return [{"age_group": k, **v} for k, v in result.items()]

@app.get("/api/hepatitis/symptoms")
def hep_symptoms():
    sym_cols = ["fatigue","malaise","anorexia","liver_big","liver_firm",
                "spleen_palpable","spiders","ascites","varices"]
    results = []
    for col in sym_cols:
        yes_count = int((hep_df[col] == 2).sum())
        no_count = int((hep_df[col] == 1).sum())
        results.append({
            "symptom": col.replace("_", " ").title(),
            "yes": yes_count,
            "no": no_count,
            "prevalence": round(yes_count / (yes_count + no_count) * 100, 1) if (yes_count + no_count) > 0 else 0
        })
    return sorted(results, key=lambda x: -x["prevalence"])

@app.get("/api/hepatitis/lab-values")
def hep_lab_values():
    labs = ["bilirubin", "alk_phosphate", "sgot", "albumin", "protime"]
    result = []
    for lab in labs:
        col = hep_df[lab].dropna()
        live_vals = hep_df[hep_df["class"] == 2][lab].dropna()
        die_vals = hep_df[hep_df["class"] == 1][lab].dropna()
        result.append({
            "name": lab.replace("_", " ").upper(),
            "mean": round(float(col.mean()), 2),
            "median": round(float(col.median()), 2),
            "std": round(float(col.std()), 2),
            "live_mean": round(float(live_vals.mean()), 2) if len(live_vals) > 0 else None,
            "die_mean": round(float(die_vals.mean()), 2) if len(die_vals) > 0 else None,
            "cost": cost_data.get(lab, "N/A"),
            "delay": delay_data.get(lab, "N/A").replace(".", ""),
        })
    return result

@app.get("/api/hepatitis/scatter")
def hep_scatter(x: str = "bilirubin", y: str = "albumin"):
    valid_cols = ["bilirubin","alk_phosphate","sgot","albumin","protime","age"]
    if x not in valid_cols: x = "bilirubin"
    if y not in valid_cols: y = "albumin"
    subset = hep_df[[x, y, "class_label", "age", "sex_label"]].dropna()
    return subset.rename(columns={"class_label": "outcome", "sex_label": "sex"}).to_dict(orient="records")

@app.get("/api/hepatitis/records")
def hep_records(page: int = 1, limit: int = 20, outcome: Optional[str] = None):
    df = hep_df.copy()
    if outcome in ["LIVE","DIE"]:
        df = df[df["class_label"] == outcome]
    total = len(df)
    start = (page - 1) * limit
    subset = df.iloc[start:start+limit][[
        "class_label","age","sex_label","bilirubin","alk_phosphate","sgot","albumin","protime","histology_label"
    ]].rename(columns={
        "class_label":"outcome","sex_label":"sex","histology_label":"histology"
    })
    return {"total": total, "page": page, "data": subset.fillna("N/A").to_dict(orient="records")}

@app.get("/api/hepatitis/costs")
def hep_costs():
    result = []
    for test, cost in cost_data.items():
        try:
            c = float(cost)
        except:
            c = 0
        result.append({
            "test": test.replace("_"," ").title(),
            "cost": c,
            "delay": delay_data.get(test, "immediate").replace(".", "")
        })
    return sorted(result, key=lambda x: -x["cost"])

# ═══════════════════════════════════════════════════════════════════════════════
# ILPD ENDPOINTS
# ═══════════════════════════════════════════════════════════════════════════════

@app.get("/api/ilpd/summary")
def ilpd_summary():
    total = len(ilpd_df)
    patients = int((ilpd_df["dataset"] == 1).sum())
    non_patients = int((ilpd_df["dataset"] == 2).sum())
    return {
        "total": total,
        "liver_patients": patients,
        "non_patients": non_patients,
        "patient_rate": round(patients / total * 100, 1),
        "avg_age": round(float(ilpd_df["age"].mean()), 1),
        "male_count": int((ilpd_df["gender"] == "Male").sum()),
        "female_count": int((ilpd_df["gender"] == "Female").sum()),
    }

@app.get("/api/ilpd/age-gender")
def ilpd_age_gender():
    bins = [0, 20, 30, 40, 50, 60, 70, 100]
    labels = ["<20","20-29","30-39","40-49","50-59","60-69","70+"]
    ilpd_df["age_group"] = pd.cut(ilpd_df["age"], bins=bins, labels=labels, right=False)
    result = ilpd_df.groupby(["age_group","gender","label"], observed=True).size().reset_index(name="count")
    return result.to_dict(orient="records")

@app.get("/api/ilpd/lab-comparison")
def ilpd_lab_comparison():
    labs = ["total_bilirubin","direct_bilirubin","alk_phosphotase",
            "alamine_aminotransferase","aspartate_aminotransferase","total_proteins","albumin","ag_ratio"]
    result = []
    for lab in labs:
        p = ilpd_df[ilpd_df["dataset"]==1][lab].dropna()
        n = ilpd_df[ilpd_df["dataset"]==2][lab].dropna()
        result.append({
            "name": lab.replace("_"," ").title(),
            "patient_mean": round(float(p.mean()),2) if len(p)>0 else 0,
            "non_patient_mean": round(float(n.mean()),2) if len(n)>0 else 0,
            "patient_median": round(float(p.median()),2) if len(p)>0 else 0,
            "non_patient_median": round(float(n.median()),2) if len(n)>0 else 0,
        })
    return result

@app.get("/api/ilpd/scatter")
def ilpd_scatter(x: str = "total_bilirubin", y: str = "albumin"):
    valid = ["age","total_bilirubin","direct_bilirubin","alk_phosphotase",
             "alamine_aminotransferase","aspartate_aminotransferase","total_proteins","albumin","ag_ratio"]
    if x not in valid: x = "total_bilirubin"
    if y not in valid: y = "albumin"
    subset = ilpd_df[[x, y, "label", "gender", "age"]].dropna()
    # sample for performance
    if len(subset) > 300:
        subset = subset.sample(300, random_state=42)
    return subset.to_dict(orient="records")

@app.get("/api/ilpd/records")
def ilpd_records(page: int = 1, limit: int = 20, label: Optional[str] = None):
    df = ilpd_df.copy()
    if label in ["Liver Patient","Non-Patient"]:
        df = df[df["label"] == label]
    total = len(df)
    start = (page-1)*limit
    subset = df.iloc[start:start+limit][[
        "age","gender","total_bilirubin","direct_bilirubin","alk_phosphotase",
        "alamine_aminotransferase","aspartate_aminotransferase","total_proteins","albumin","ag_ratio","label"
    ]]
    return {"total": total, "page": page, "data": subset.fillna("N/A").to_dict(orient="records")}

@app.get("/api/ilpd/correlation")
def ilpd_correlation():
    num_cols = ["age","total_bilirubin","direct_bilirubin","alk_phosphotase",
                "alamine_aminotransferase","aspartate_aminotransferase","total_proteins","albumin","ag_ratio","dataset"]
    corr = ilpd_df[num_cols].corr()
    result = []
    for col in corr.columns:
        for idx in corr.index:
            result.append({"x": col.replace("_"," ").title(), "y": idx.replace("_"," ").title(), "value": round(float(corr.loc[idx,col]),3)})
    return result

@app.get("/api/overview")
def overview():
    return {
        "datasets": [
            {"name":"Hepatitis Dataset","records":len(hep_df),"features":20,"source":"UCI ML Repository","year":1988},
            {"name":"Indian Liver Patient Dataset","records":len(ilpd_df),"features":11,"source":"UCI ML Repository","year":2012},
        ]
    }
