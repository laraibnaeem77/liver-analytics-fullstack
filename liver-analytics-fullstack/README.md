# 🫀 LiverAnalytics — Medical Dataset Dashboard

A full-stack analytics platform for exploring two liver disease datasets:
- **Hepatitis Dataset** (UCI, 1988) — 155 patients, 20 features
- **Indian Liver Patient Dataset / ILPD** (UCI, 2012) — 583 records, 11 features

---

## 📁 Project Structure

```
liver-dashboard/
├── backend/
│   ├── main.py                          # FastAPI application
│   ├── requirements.txt
│   ├── hepatitis.data                   # Raw hepatitis dataset
│   ├── hepatitis.cost                   # Test cost data
│   ├── hepatitis.delay                  # Test delay info
│   ├── hepatitis.expense                # Discounted costs
│   ├── hepatitis.group                  # Test groupings
│   └── Indian_Liver_Patient_Dataset__ILPD_.csv
└── frontend/
    ├── index.html
    ├── package.json
    ├── vite.config.js
    └── src/
        ├── main.jsx
        └── App.jsx                      # Main React component
```

---

## 🚀 Setup & Run

### 1. Backend (Python FastAPI)

```bash
cd backend

# Create a virtual environment (recommended)
python -m venv venv
source venv/bin/activate        # Linux/Mac
# OR: venv\Scripts\activate     # Windows

# Install dependencies
pip install -r requirements.txt

# Run the server
uvicorn main:app --reload --host 0.0.0.0 --port 8000
```

The API will be available at: **http://localhost:8000**
Interactive API docs: **http://localhost:8000/docs**

---

### 2. Frontend (React + Vite)

```bash
cd frontend

# Install dependencies
npm install

# Start dev server
npm run dev
```

The app will be available at: **http://localhost:3000**

---

## 📡 API Endpoints

### Hepatitis Dataset
| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/api/hepatitis/summary` | Dataset stats (total, live, die, avg age) |
| GET | `/api/hepatitis/age-distribution` | Survival counts per age group |
| GET | `/api/hepatitis/symptoms` | Symptom prevalence (%) |
| GET | `/api/hepatitis/lab-values` | Lab marker means by outcome |
| GET | `/api/hepatitis/scatter?x=&y=` | Scatter plot data (two lab features) |
| GET | `/api/hepatitis/records?page=&limit=&outcome=` | Paginated patient records |
| GET | `/api/hepatitis/costs` | Diagnostic test costs (from .cost file) |

### ILPD Dataset
| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/api/ilpd/summary` | Dataset overview |
| GET | `/api/ilpd/age-gender` | Age/gender/label breakdown |
| GET | `/api/ilpd/lab-comparison` | Patient vs non-patient lab means |
| GET | `/api/ilpd/scatter?x=&y=` | Scatter data (sampled 300 pts) |
| GET | `/api/ilpd/records?page=&limit=&label=` | Paginated records |
| GET | `/api/ilpd/correlation` | Feature correlation matrix |

### General
| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/api/overview` | Summary of both datasets |

---

## 🎨 Frontend Features

### Overview Tab
- Hero banner with dataset info
- Feature list badges for each dataset
- Full API endpoint reference card

### Hepatitis Tab
- 6 stat cards (total, survival rate, mortality, avg age, gender)
- Outcome pie chart + age distribution stacked bar chart
- Lab values comparison bar chart (survived vs died)
- Symptom prevalence horizontal bar chart
- Interactive scatter plot (choose any 2 lab axes)
- Test cost cards (color-coded by immediate/delayed)
- Paginated & filterable patient records table

### ILPD Tab
- 6 stat cards (total, liver patients, non-patients, avg age, gender)
- Patient split pie chart + age/gender stacked bar
- Lab markers comparison bar chart
- Interactive scatter plot (choose any 2 features)
- Paginated & filterable patient records table

---

## 🛠 Tech Stack

| Layer | Technology |
|-------|-----------|
| Backend API | Python 3.10+, FastAPI, Uvicorn |
| Data Processing | Pandas, NumPy |
| Frontend Framework | React 18, Vite |
| Charts | Recharts |
| HTTP Client | Native Fetch API |

---

## 📊 Dataset Attributes

### Hepatitis (20 features)
`class` · `age` · `sex` · `steroid` · `antiviral` · `fatigue` · `malaise` · `anorexia` · `liver_big` · `liver_firm` · `spleen_palpable` · `spiders` · `ascites` · `varices` · `bilirubin` · `alk_phosphate` · `sgot` · `albumin` · `protime` · `histology`

### ILPD (11 features)
`age` · `gender` · `total_bilirubin` · `direct_bilirubin` · `alk_phosphotase` · `alamine_aminotransferase` · `aspartate_aminotransferase` · `total_proteins` · `albumin` · `ag_ratio` · `dataset`
