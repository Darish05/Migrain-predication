# Migraine Prediction App

A lightweight, professional migraine risk and severity prediction application powered by machine learning.

## About the Project

This application provides **clinical-grade migraine prediction** using calibrated machine learning models. It predicts:
- **Migraine Risk**: Binary classification (0-1 probability) + risk band assignment (Low/Medium/High)
- **Migraine Severity**: Regression prediction (0-10 scale) both conditional (if migraine occurs) and unconditional (expected)
- **Feature Explainability**: SHAP-style feature importance showing which patient factors most influenced each prediction

The app uses synthetic data augmentation to improve model robustness and combines multiple learners (scikit-learn, XGBoost, LightGBM) with hyperparameter tuning and probability calibration for reliable predictions.

## Technology Stack

| Component | Technology |
|-----------|-----------|
| Backend | FastAPI + Uvicorn |
| Frontend | React 18 + TypeScript + Vite |
| ML Models | scikit-learn, XGBoost, LightGBM |
| Data | Pandas, NumPy |
| Testing | Pytest |

## Project Structure

```
Migraine_CICD/
├── app.py                      # FastAPI backend
├── migraine_models_enhanced.py # Model training & prediction
├── requirements.txt            # Python dependencies
├── data/
│   └── raw/
│       └── migraine_dataset.csv # Training data
├── frontend/                   # React UI
│   ├── src/
│   │   ├── App.tsx            # Main UI component
│   │   ├── api.ts             # API client
│   │   ├── main.tsx           # Entry point
│   │   └── styles.css         # Styling
│   ├── package.json           # Node dependencies
│   ├── tsconfig.json
│   ├── vite.config.ts
│   └── index.html
├── tests/
│   ├── test_api.py            # API endpoint tests
│   └── test_models.py         # Model & synthetic data tests
└── README.md
```

---

## Prerequisites

### Windows & Linux (Common)

1. **Python 3.10+**
   - Download from: https://www.python.org/downloads/
   - Verify: `python --version`

2. **Node.js 18+** (for frontend)
   - Download from: https://nodejs.org/
   - Verify: `node --version` and `npm --version`

3. **Git** (optional, for cloning)
   - https://git-scm.com/

---

## Setup & Run Instructions

### Option 1: Quick Start (All Platforms)

#### Step 1: Clone/Navigate to Project
```bash
cd /path/to/Migraine_CICD
```

#### Step 2: Create Python Virtual Environment

**Linux/Mac:**
```bash
python3 -m venv venv
source venv/bin/activate
```

**Windows (PowerShell):**
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

**Windows (Command Prompt):**
```cmd
python -m venv venv
venv\Scripts\activate.bat
```

#### Step 3: Install Python Dependencies
```bash
pip install -r requirements.txt
```

#### Step 4: Train & Start Backend
```bash
# This will generate synthetic data, train models, and start the API
uvicorn app:app --reload --host 0.0.0.0 --port 8000
```

The backend will be available at: **http://localhost:8000**

API health check: **http://localhost:8000/health**

#### Step 5: Start Frontend (New Terminal)

Keep the backend running in the first terminal. Open a second terminal:

**Linux/Mac:**
```bash
cd frontend
npm install
npm run dev
```

**Windows (same commands):**
```bash
cd frontend
npm install
npm run dev
```

The frontend will be available at: **http://localhost:5173**

---

### Step-by-Step Detailed Setup

#### For Linux

```bash
# 1. Navigate to project
cd ~/Dar_proj/Migraine_CICD

# 2. Create virtual environment
python3 -m venv venv

# 3. Activate virtual environment
source venv/bin/activate

# 4. Install dependencies
pip install --upgrade pip
pip install -r requirements.txt

# 5. Start the backend (Terminal 1)
uvicorn app:app --reload --host 0.0.0.0 --port 8000

# 6. In a new terminal, start the frontend (Terminal 2)
source venv/bin/activate  # If needed for path
cd frontend
npm install
npm run dev

# 7. Open browser and navigate to http://localhost:5173
```

#### For Windows (PowerShell)

```powershell
# 1. Navigate to project
cd C:\path\to\Migraine_CICD

# 2. Create virtual environment
python -m venv venv

# 3. Activate virtual environment
.\venv\Scripts\Activate.ps1

# 4. Install dependencies
pip install --upgrade pip
pip install -r requirements.txt

# 5. Start the backend (Terminal 1)
uvicorn app:app --reload --host 0.0.0.0 --port 8000

# 6. In a new terminal, start the frontend (Terminal 2)
.\venv\Scripts\Activate.ps1
cd frontend
npm install
npm run dev

# 7. Open browser and navigate to http://localhost:5173
```

#### For Windows (Command Prompt)

```cmd
REM 1. Navigate to project
cd C:\path\to\Migraine_CICD

REM 2. Create virtual environment
python -m venv venv

REM 3. Activate virtual environment
venv\Scripts\activate.bat

REM 4. Install dependencies
pip install --upgrade pip
pip install -r requirements.txt

REM 5. Start the backend (Terminal 1)
uvicorn app:app --reload --host 0.0.0.0 --port 8000

REM 6. In a new terminal, start the frontend (Terminal 2)
venv\Scripts\activate.bat
cd frontend
npm install
npm run dev

REM 7. Open browser and navigate to http://localhost:5173
```

---

## Usage

### Web Interface
1. Fill in patient data (age, stress level, sleep quality, etc.)
2. Click "Run Prediction"
3. View results:
   - Risk probability & risk band
   - Severity if migraine occurs & expected severity
   - Feature importance chart showing which factors influenced the prediction

### API Endpoints

**Health Check:**
```bash
GET http://localhost:8000/health
```

**Make Prediction:**
```bash
POST http://localhost:8000/predict
Content-Type: application/json

{
  "age": 35,
  "gender": 1,
  "sleep_hours": 7,
  "sleep_quality": 6,
  "stress_level": 7,
  ...
}
```

**Get Models Info:**
```bash
GET http://localhost:8000/models-info
```

---

## Testing

Run the test suite:

**Linux/Mac:**
```bash
source venv/bin/activate
pytest tests/ -v
```

**Windows (PowerShell):**
```powershell
.\venv\Scripts\Activate.ps1
pytest tests/ -v
```

**Windows (Command Prompt):**
```cmd
venv\Scripts\activate.bat
pytest tests/ -v
```

---

## Troubleshooting

| Issue | Solution |
|-------|----------|
| `ModuleNotFoundError: No module named 'fastapi'` | Run `pip install -r requirements.txt` in activated venv |
| `npm: command not found` | Install Node.js from https://nodejs.org/ |
| Port 8000 already in use | Use `uvicorn app:app --reload --port 8001` |
| Port 5173 already in use | Vite will automatically use next available port |
| Python version error | Ensure Python 3.10+ with `python --version` |

---

## Development Notes

- Models are trained on startup if not already persisted
- Synthetic data is generated to augment the training dataset
- Feature importance uses permutation-based methods
- All predictions include local explanations for interpretability

---

## License

MIT
