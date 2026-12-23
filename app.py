"""
Project GreenSort - Intelligent Waste Management and Recycling
Member 4: App, dashboard and integration (Nagendra)
Flask + HTML/CSS/JS + Chart.js

The dashboard loads the team's trained models from these folders
(drop the files in, restart the app, done):
    models/forecast_model.joblib     Inchara (Member 1)
    models/classifier_model.joblib   Gowri   (Member 2)
    models/cluster_model.joblib      Jeevan  (Member 3)
    metrics/forecast_metrics.json    {"MAE":..,"RMSE":..,"R2":..}
    metrics/classifier_metrics.json  {"Accuracy":..,"F1_macro":..}
    metrics/cluster_metrics.json     {"Best_k":..,"Silhouette":..}

Teammates must save the FULL pipeline (preprocessing + model) with joblib,
trained on a DataFrame with exactly the input columns below.
Data: cleaned_data.csv next to this file (25,203 records).

Version 3 - real municipal workflow:
  * Login with separate demo accounts (planner / collection staff / admin),
    each seeing a dashboard for their job. Passwords are hashed in a small
    SQLite database (greensort.db, created automatically on first run).
  * Upload a CSV report and get predictions for every row at once
    (forecast + waste type + city group), a summary, and a downloadable
    results file. Every upload is saved in the database as history.
  * The manual forms remain as a quick single check / what-if tool.
Run:  pip install -r requirements.txt
      python app.py   ->  http://127.0.0.1:5000
"""
import io
import json
import os
import sqlite3
from datetime import datetime, timezone
from functools import wraps

import pandas as pd
from flask import (Flask, Response, jsonify, redirect, render_template_string,
                   request, session, url_for)
from werkzeug.security import check_password_hash, generate_password_hash

BASE = os.path.dirname(os.path.abspath(__file__))
app = Flask(__name__)
# Session signing key: set GREENSORT_SECRET in production; dev fallback for demo.
app.secret_key = os.environ.get("GREENSORT_SECRET", "greensort-dev-secret-change-me")

FORECAST_INPUTS = ["Year", "Month", "Season", "City_Category",
                   "Waste_Type", "Population_Density", "Urbanization_Rate"]
CLASSIFIER_INPUTS = ["Season", "City_Category", "Population_Density",
                     "Daily_Waste_Generation_Tons", "Recycling_Rate",
                     "Municipal_Efficiency_Score"]
CLUSTER_INPUTS = ["Daily_Waste_Generation_Tons", "Recycling_Rate",
                  "Waste_Segregation_Rate", "Municipal_Efficiency_Score"]

GUIDE = {
    "organic": "Green bin. Compost it - do not mix with plastic or glass.",
    "construction": "Separate construction-debris collection. Do not mix with household waste.",
    "plastic": "Blue bin. Rinse, dry, and send for recycling.",
    "paper": "Blue bin. Keep dry; wet/soiled paper goes to general waste.",
    "metal": "Blue bin. Scrap / recycling collection.",
    "glass": "Separate glass bin. Wrap broken glass before disposal.",
    "biomedical": "Biomedical bag. Authorised biomedical-waste pickup only.",
    "e-waste": "Do NOT bin it. Hand over to an authorised e-waste collector.",
    "hazardous": "Red bin. Sealed container, authorised hazardous-waste pickup only.",
}

# ---------------------------------------------------------------------------
# Database (SQLite) + login
# One small file, greensort.db, next to app.py. It stores users (hashed
# passwords only) and a history of uploaded report batches. The ML models
# themselves still live in models/ - the database is for people and history.
# ---------------------------------------------------------------------------
DB_PATH = os.path.join(BASE, "greensort.db")

# Demo accounts seeded on first run so judges can log in immediately.
# Passwords are stored only as hashes (werkzeug), never as plain text.
DEMO_USERS = [
    ("planner@greensort.demo", "City Planner", "planner", "planner123"),
    ("staff@greensort.demo", "Collection Staff", "staff", "staff123"),
    ("admin@greensort.demo", "Admin", "admin", "admin123"),
]

# Columns a municipal report can contain (union of all three model inputs
# plus City, so results can be read city by city).
REPORT_COLUMNS = ["City", "Year", "Month", "Season", "City_Category",
                  "Waste_Type", "Population_Density", "Urbanization_Rate",
                  "Daily_Waste_Generation_Tons", "Recycling_Rate",
                  "Waste_Segregation_Rate", "Municipal_Efficiency_Score"]
NUMERIC_COLUMNS = ["Year", "Month", "Population_Density", "Urbanization_Rate",
                   "Daily_Waste_Generation_Tons", "Recycling_Rate",
                   "Waste_Segregation_Rate", "Municipal_Efficiency_Score"]
GROUP_NAMES = {0: "High-volume generators", 1: "Better performers",
               2: "Needs urgent support"}
DANGEROUS_TYPES = {"Biomedical", "Hazardous", "E-Waste"}
MAX_REPORT_ROWS = 5000


def db():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    """Create tables and seed demo users (only when the users table is empty)."""
    conn = db()
    try:
        conn.execute("""CREATE TABLE IF NOT EXISTS users(
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            email TEXT UNIQUE NOT NULL, name TEXT NOT NULL,
            role TEXT NOT NULL, password_hash TEXT NOT NULL)""")
        conn.execute("""CREATE TABLE IF NOT EXISTS batches(
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER NOT NULL, filename TEXT NOT NULL,
            rows INTEGER NOT NULL, summary_json TEXT NOT NULL,
            created_at TEXT NOT NULL)""")
        count = conn.execute("SELECT COUNT(*) FROM users").fetchone()[0]
        if count == 0:
            for email, name, role, password in DEMO_USERS:
                conn.execute(
                    "INSERT INTO users(email,name,role,password_hash) VALUES(?,?,?,?)",
                    (email, name, role, generate_password_hash(password)))
        conn.commit()
    finally:
        conn.close()


try:
    init_db()
except Exception:
    pass  # DB trouble must never stop the dashboard from starting.


def current_user():
    if "user_id" not in session:
        return None
    return {"id": session["user_id"], "email": session.get("email", ""),
            "name": session.get("name", ""), "role": session.get("role", "")}


def login_required(view):
    @wraps(view)
    def wrapped(*args, **kwargs):
        if current_user() is None:
            if request.path.startswith("/api/"):
                return jsonify({"error": "Please log in first."}), 401
            return redirect(url_for("login"))
        return view(*args, **kwargs)
    return wrapped


def save_batch(user_id, filename, rows, summary):
    """Save upload history. Fail-safe: returns None instead of raising."""
    try:
        conn = db()
        try:
            cur = conn.execute(
                "INSERT INTO batches(user_id,filename,rows,summary_json,created_at)"
                " VALUES(?,?,?,?,?)",
                (user_id, filename, rows, json.dumps(summary),
                 datetime.now(timezone.utc).isoformat(timespec="seconds")))
            conn.commit()
            return cur.lastrowid
        finally:
            conn.close()
    except Exception:
        return None


def process_report(df, filename, user):
    """Run every model whose input columns are present in the report.

    Returns (payload_dict, error_message). Never raises on a bad report:
    problems are reported in plain English and other models still run.
    """
    if df is None or len(df) == 0:
        return None, "The report has no data rows. Please check the file and try again."
    if len(df) > MAX_REPORT_ROWS:
        return None, (f"This report has {len(df):,} rows. Please upload at most "
                      f"{MAX_REPORT_ROWS:,} rows at a time.")
    df = df.copy()
    df.columns = [str(c).strip() for c in df.columns]
    for col in NUMERIC_COLUMNS:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    present_union = [c for c in REPORT_COLUMNS if c in df.columns]
    rows_with_gaps = int(df[present_union].isna().any(axis=1).sum()) if present_union else len(df)

    results = df.copy()
    skipped = []
    summary = {"rows_processed": int(len(df)), "rows_with_missing_values": rows_with_gaps}

    specs = [
        ("forecast", "Forecasting", "forecast_model.joblib", FORECAST_INPUTS),
        ("classifier", "Classification", "classifier_model.joblib", CLASSIFIER_INPUTS),
        ("cluster", "City grouping", "cluster_model.joblib", CLUSTER_INPUTS),
    ]
    for key, label, model_file, inputs in specs:
        missing = [c for c in inputs if c not in df.columns]
        if missing:
            skipped.append({"model": label,
                            "reason": "missing columns: " + ", ".join(missing)})
            continue
        model = load_model(model_file)
        if model is None:
            skipped.append({"model": label,
                            "reason": "model file not loaded on this computer"})
            continue
        complete = df[inputs].notna().all(axis=1)
        if not complete.any():
            skipped.append({"model": label,
                            "reason": "no complete rows for this model"})
            continue
        try:
            preds = model.predict(df.loc[complete, inputs])
        except Exception as e:
            skipped.append({"model": label,
                            "reason": f"prediction failed ({type(e).__name__})"})
            continue
        if key == "forecast":
            values = [round(float(v), 2) for v in preds]
            results.loc[complete, "Predicted_Tons_Per_Day"] = values
            summary["forecast_avg_tons_per_day"] = round(sum(values) / len(values), 2)
            summary["forecast_total_tons_per_day"] = round(sum(values), 2)
            summary["forecast_rows"] = len(values)
        elif key == "classifier":
            labels = [str(v) for v in preds]
            results.loc[complete, "Predicted_Waste_Type"] = labels
            results.loc[complete, "Guidance"] = [
                GUIDE.get(v.lower(), "Segregate at source.") for v in labels]
            counts = {}
            for v in labels:
                counts[v] = counts.get(v, 0) + 1
            summary["category_counts"] = dict(
                sorted(counts.items(), key=lambda kv: -kv[1]))
            summary["dangerous_count"] = sum(
                n for name, n in counts.items() if name in DANGEROUS_TYPES)
            summary["classified_rows"] = len(labels)
        elif key == "cluster":
            groups = [int(v) for v in preds]
            results.loc[complete, "City_Group"] = groups
            results.loc[complete, "Group_Name"] = [
                GROUP_NAMES.get(g, f"Group {g}") for g in groups]
            counts = {}
            for g in groups:
                name = GROUP_NAMES.get(g, f"Group {g}")
                counts[name] = counts.get(name, 0) + 1
            summary["cluster_counts"] = counts
            summary["needs_urgent_support_count"] = counts.get(
                "Needs urgent support", 0)
            summary["clustered_rows"] = len(groups)

    if len(skipped) == len(specs):
        reasons = "; ".join(f"{s['model']}: {s['reason']}" for s in skipped)
        return None, ("We could not run any model on this report (" + reasons +
                      "). Please download the template and match its columns.")

    # JSON-safe rows (NaN -> None) for the table + downloadable results.
    clean = results.where(pd.notnull(results), None)
    rows = clean.to_dict(orient="records")
    batch_id = save_batch(user["id"], filename, int(len(df)), summary)
    return {"summary": summary, "skipped": skipped,
            "columns": list(results.columns), "rows": rows,
            "batch_id": batch_id, "filename": filename}, None


_df = None


def data():
    global _df
    if _df is None:
        _df = pd.read_csv(os.path.join(BASE, "cleaned_data.csv"))
    return _df


def load_model(name):
    path = os.path.join(BASE, "models", name)
    if not os.path.exists(path):
        return None
    import joblib
    return joblib.load(path)


def metrics(name):
    path = os.path.join(BASE, "metrics", name)
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return {}


def predict(model_file, inputs, payload):
    model = load_model(model_file)
    if model is None:
        return None, "Model file not found in models/ folder."
    row = {}
    for col in inputs:
        if col not in payload or payload[col] in ("", None):
            return None, f"Missing input: {col}"
        row[col] = payload[col]
    X = pd.DataFrame([row], columns=inputs)
    for col in X.columns:
        converted = pd.to_numeric(X[col], errors="coerce")
        if converted.notna().all():
            X[col] = converted
    try:
        return model.predict(X)[0], None
    except Exception as e:
        return None, f"Prediction error: {type(e).__name__}: {e}"


@app.route("/api/summary")
@login_required
def summary():
    df = data()
    by_type = df.groupby("Waste_Type")["Daily_Waste_Generation_Tons"].mean().sort_values(ascending=False)
    by_year = df.groupby("Year")["Daily_Waste_Generation_Tons"].mean()
    by_city = df.groupby("City")["Daily_Waste_Generation_Tons"].mean().sort_values(ascending=False).head(8)
    return jsonify({
        "records": int(len(df)), "cities": int(df["City"].nunique()),
        "avg_daily_tons": round(float(df["Daily_Waste_Generation_Tons"].mean()), 1),
        "avg_recycling": round(float(df["Recycling_Rate"].mean()), 1),
        "avg_segregation": round(float(df["Waste_Segregation_Rate"].mean()), 1),
        "by_type": {"labels": list(by_type.index), "values": [round(float(v), 1) for v in by_type]},
        "by_year": {"labels": [int(y) for y in by_year.index], "values": [round(float(v), 1) for v in by_year]},
        "by_city": {"labels": list(by_city.index), "values": [round(float(v), 1) for v in by_city]},
        "metrics": {"forecast": metrics("forecast_metrics.json"),
                    "classifier": metrics("classifier_metrics.json"),
                    "cluster": metrics("cluster_metrics.json")},
        "models_ready": {n: os.path.exists(os.path.join(BASE, "models", f)) for n, f in
                         [("forecast", "forecast_model.joblib"),
                          ("classifier", "classifier_model.joblib"),
                          ("cluster", "cluster_model.joblib")]},
    })


@app.route("/api/forecast", methods=["POST"])
@login_required
def forecast():
    pred, err = predict("forecast_model.joblib", FORECAST_INPUTS, request.get_json(force=True))
    if err:
        return jsonify({"error": err}), 400
    return jsonify({"prediction_tons_per_day": round(float(pred), 2)})


@app.route("/api/classify", methods=["POST"])
@login_required
def classify():
    pred, err = predict("classifier_model.joblib", CLASSIFIER_INPUTS, request.get_json(force=True))
    if err:
        return jsonify({"error": err}), 400
    label = str(pred)
    return jsonify({"category": label, "guidance": GUIDE.get(label.lower(), "Segregate at source.")})


@app.route("/api/cluster", methods=["POST"])
@login_required
def cluster():
    pred, err = predict("cluster_model.joblib", CLUSTER_INPUTS, request.get_json(force=True))
    if err:
        return jsonify({"error": err}), 400
    return jsonify({"cluster": int(pred)})


LOGIN_PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>GreenSort - Log in</title>
<style>
:root{--bg:#0a120d;--panel:#111c14;--panel2:#16241a;--line:#223528;--text:#e8f2ea;--muted:#9db4a4;--green:#3ddc84;--lime:#b8e62e}
*{box-sizing:border-box}body{margin:0;font-family:Segoe UI,system-ui,sans-serif;background:radial-gradient(1000px 500px at 80% -10%,#1d3a24,var(--bg));color:var(--text);min-height:100vh;display:flex;align-items:center;justify-content:center;padding:20px}
.box{width:100%;max-width:460px;background:linear-gradient(160deg,var(--panel2),var(--panel));border:1px solid var(--line);border-radius:20px;padding:30px}
h1{margin:0;font-size:38px;letter-spacing:-1px}h1 span{color:var(--green)}
.sub{color:var(--muted);line-height:1.55;margin:10px 0 20px}
label{display:block;font-weight:600;font-size:14px;margin:14px 0 5px}
input{width:100%;padding:12px;border-radius:10px;border:1px solid var(--line);background:#0c1710;color:var(--text);font-size:15px}
button{margin-top:20px;width:100%;padding:14px;border:0;border-radius:12px;background:linear-gradient(90deg,var(--green),var(--lime));color:#07130b;font-weight:800;font-size:16px;cursor:pointer}
.error{background:rgba(255,90,90,.12);border:1px solid rgba(255,90,90,.5);color:#ffb3b3;padding:11px 14px;border-radius:10px;font-size:14px;line-height:1.45}
.demo{margin-top:22px;border:1px dashed var(--line);border-radius:12px;padding:14px 16px;background:#0c1710}
.demo b{color:var(--lime);font-size:13px;text-transform:uppercase;letter-spacing:1px}
.demo p{color:var(--muted);font-size:13px;line-height:1.5;margin:6px 0 10px}
.demo button{margin:6px 0 0;padding:10px 12px;background:transparent;border:1px solid var(--green);color:var(--green);font-size:14px;text-align:left}
.demo button:hover{background:rgba(61,220,132,.12)}
footer{color:var(--muted);text-align:center;font-size:12.5px;margin-top:18px;line-height:1.6}
</style></head><body>
<div class="box">
<h1>Green<span>Sort</span></h1>
<div class="sub">Smarter waste management for cities. Log in with your role account — planners, collection staff and admins each get a dashboard built for their job.</div>
{% if error %}<div class="error">{{ error }}</div>{% endif %}
<form method="post" action="/login">
<label>Email</label><input id="email" name="email" type="email" required placeholder="you@greensort.demo">
<label>Password</label><input id="password" name="password" type="password" required placeholder="Your password">
<button type="submit">Log in</button>
</form>
<div class="demo"><b>Demo accounts for judges</b>
<p>Tap one to fill the form, then press Log in. Each role sees a different dashboard.</p>
<button type="button" onclick="fillDemo('planner@greensort.demo','planner123')">City Planner — planner@greensort.demo / planner123</button>
<button type="button" onclick="fillDemo('staff@greensort.demo','staff123')">Collection Staff — staff@greensort.demo / staff123</button>
<button type="button" onclick="fillDemo('admin@greensort.demo','admin123')">Admin — admin@greensort.demo / admin123</button>
</div>
<footer>Built by Team GreenSort — Inchara (forecasting) · Gowri (classification) · Jeevan (clustering) · Nagendra (app &amp; integration)</footer>
</div>
<script>
function fillDemo(email,password){
 document.getElementById("email").value=email;
 document.getElementById("password").value=password;
}
</script></body></html>"""


@app.route("/login", methods=["GET", "POST"])
def login():
    if current_user() is not None:
        return redirect(url_for("index"))
    error = None
    if request.method == "POST":
        email = (request.form.get("email") or "").strip().lower()
        password = request.form.get("password") or ""
        row = None
        try:
            conn = db()
            try:
                row = conn.execute(
                    "SELECT * FROM users WHERE email=?", (email,)).fetchone()
            finally:
                conn.close()
        except Exception:
            row = None
        if row is not None and check_password_hash(row["password_hash"], password):
            session.clear()
            session["user_id"] = row["id"]
            session["email"] = row["email"]
            session["name"] = row["name"]
            session["role"] = row["role"]
            return redirect(url_for("index"))
        error = "That email or password is not correct. Please try again, or tap a demo account below."
    return render_template_string(LOGIN_PAGE, error=error)


@app.route("/logout")
def logout():
    session.clear()
    return redirect(url_for("login"))


@app.route("/api/me")
@login_required
def me():
    return jsonify(current_user())


@app.route("/api/template")
@login_required
def template():
    """Downloadable report template with two example rows."""
    examples = [
        ["Mumbai", 2026, 6, "Summer", "Metro", "Organic", 20000, 92, 420.5, 38.0, 62.0, 7.2],
        ["Mysuru", 2026, 6, "Summer", "Tier-2", "Plastic", 6500, 58, 95.0, 44.0, 57.0, 6.1],
    ]
    buf = io.StringIO()
    buf.write(",".join(REPORT_COLUMNS) + "\n")
    for row in examples:
        buf.write(",".join(str(v) for v in row) + "\n")
    return Response(buf.getvalue(), mimetype="text/csv", headers={
        "Content-Disposition": "attachment; filename=greensort_report_template.csv"})


@app.route("/api/upload", methods=["POST"])
@login_required
def upload():
    f = request.files.get("report")
    if f is None or not f.filename:
        return jsonify({"error": "Please choose a report file first."}), 400
    name = f.filename
    lower = name.lower()
    try:
        if lower.endswith(".csv"):
            df = pd.read_csv(io.BytesIO(f.read()))
        elif lower.endswith((".xlsx", ".xls")):
            try:
                df = pd.read_excel(io.BytesIO(f.read()))
            except ImportError:
                return jsonify({"error": "Excel files need the openpyxl package. "
                                "Please save the report as CSV and upload again."}), 400
        else:
            return jsonify({"error": "Please upload a CSV report (or Excel .xlsx). "
                            "Download the template if you are not sure of the format."}), 400
    except Exception:
        return jsonify({"error": "We could not read that file. Please check it is a "
                        "valid CSV report and try again."}), 400
    payload, error = process_report(df, name, current_user())
    if error:
        return jsonify({"error": error}), 400
    return jsonify(payload)


@app.route("/api/sample", methods=["POST"])
@login_required
def sample():
    """Run the bundled sample report so judges can test in one click."""
    path = os.path.join(BASE, "sample_report.csv")
    try:
        if os.path.exists(path):
            df = pd.read_csv(path)
        else:
            df = data()[REPORT_COLUMNS].sample(n=20, random_state=42)
    except Exception:
        return jsonify({"error": "Sample report is not available on this computer."}), 400
    payload, error = process_report(df, "sample_report.csv", current_user())
    if error:
        return jsonify({"error": error}), 400
    return jsonify(payload)


@app.route("/api/history")
@login_required
def history():
    user = current_user()
    try:
        conn = db()
        try:
            if user["role"] == "admin":
                rows = conn.execute(
                    "SELECT b.*, u.name AS user_name, u.role AS user_role FROM batches b"
                    " JOIN users u ON u.id=b.user_id ORDER BY b.id DESC LIMIT 10").fetchall()
            else:
                rows = conn.execute(
                    "SELECT b.*, u.name AS user_name, u.role AS user_role FROM batches b"
                    " JOIN users u ON u.id=b.user_id WHERE b.user_id=?"
                    " ORDER BY b.id DESC LIMIT 10", (user["id"],)).fetchall()
        finally:
            conn.close()
    except Exception:
        return jsonify({"batches": []})
    batches = []
    for r in rows:
        try:
            summary = json.loads(r["summary_json"])
        except Exception:
            summary = {}
        batches.append({"id": r["id"], "filename": r["filename"], "rows": r["rows"],
                        "user_name": r["user_name"], "user_role": r["user_role"],
                        "created_at": r["created_at"], "summary": summary})
    return jsonify({"batches": batches})


@app.route("/api/users")
@login_required
def users():
    if current_user()["role"] != "admin":
        return jsonify({"error": "Only admins can see the user list."}), 403
    try:
        conn = db()
        try:
            rows = conn.execute(
                "SELECT id,email,name,role FROM users ORDER BY id").fetchall()
        finally:
            conn.close()
    except Exception:
        return jsonify({"users": []})
    return jsonify({"users": [dict(r) for r in rows]})


PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>GreenSort - Smarter Waste Management for Cities</title>
<script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.1/dist/chart.umd.min.js"></script>
<style>
:root{--bg:#0a120d;--panel:#111c14;--panel2:#16241a;--line:#223528;--text:#e8f2ea;--muted:#9db4a4;--green:#3ddc84;--lime:#b8e62e;--amber:#ffb020}
*{box-sizing:border-box}body{margin:0;font-family:Segoe UI,system-ui,sans-serif;background:radial-gradient(1000px 500px at 80% -10%,#1d3a24,var(--bg));color:var(--text)}
header{padding:28px 36px 8px;display:flex;justify-content:space-between;align-items:end;flex-wrap:wrap;gap:12px;max-width:1280px;margin:auto}
h1{margin:0;font-size:42px;letter-spacing:-1px}h1 span{color:var(--green)}
.sub{color:var(--muted);margin-top:8px;max-width:720px;line-height:1.5;font-size:16px}
.badge{border:1px solid var(--line);background:var(--panel);padding:8px 14px;border-radius:999px;color:var(--muted);font-size:13px;white-space:nowrap}
main{padding:18px 36px 40px;max-width:1280px;margin:auto}
.howto{display:flex;gap:12px;flex-wrap:wrap;background:linear-gradient(160deg,var(--panel2),var(--panel));border:1px solid var(--line);border-radius:16px;padding:14px 18px;margin-bottom:16px;align-items:center}
.howto b{color:var(--green)}
.step{display:flex;align-items:center;gap:8px;color:var(--muted);font-size:14px}
.step i{font-style:normal;background:var(--green);color:#07130b;font-weight:800;width:24px;height:24px;border-radius:50%;display:inline-flex;align-items:center;justify-content:center;font-size:13px}
.kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:16px}
.card{background:linear-gradient(160deg,var(--panel2),var(--panel));border:1px solid var(--line);border-radius:18px;padding:20px}
.kpi b{font-size:34px;display:block;margin:4px 0}.kpi small{color:var(--muted);text-transform:uppercase;letter-spacing:1px;font-size:11px}
.kpi p{color:var(--muted);margin:4px 0 0;font-size:13px;line-height:1.45}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(330px,1fr));gap:16px;margin-top:16px}
h2{margin:0 0 6px;font-size:19px;line-height:1.3}
.takeaway{color:var(--muted);font-size:13.5px;line-height:1.5;margin:0 0 12px}
canvas{max-height:260px}
.toolnum{display:inline-block;background:rgba(61,220,132,.15);color:var(--green);border:1px solid var(--line);font-size:12px;font-weight:700;padding:4px 10px;border-radius:999px;margin-bottom:10px}
.why{color:var(--muted);font-size:14px;line-height:1.55;margin:0 0 6px}
.quality{display:block;margin:10px 0 4px;padding:9px 12px;border-radius:10px;background:#0c1710;border:1px solid var(--line);color:var(--lime);font-size:13px;line-height:1.45}
.presets{display:flex;gap:8px;flex-wrap:wrap;margin-top:14px}
.presets span{color:var(--muted);font-size:13px;align-self:center}
.preset{width:auto;margin:0;padding:8px 14px;border-radius:999px;background:transparent;border:1px solid var(--green);color:var(--green);font-size:13px;font-weight:600}
.preset:hover{background:rgba(61,220,132,.12)}
label{display:block;color:var(--text);font-size:14px;font-weight:600;margin:14px 0 5px}
.hint{color:var(--muted);font-size:12.5px;margin-top:4px;line-height:1.4}
input,select{width:100%;padding:11px 12px;border-radius:10px;border:1px solid var(--line);background:#0c1710;color:var(--text);font-size:15px}
button{margin-top:18px;width:100%;padding:14px;border:0;border-radius:12px;background:linear-gradient(90deg,var(--green),var(--lime));color:#07130b;font-weight:800;cursor:pointer;font-size:16px}
.result{margin-top:16px;padding:16px;border-radius:12px;background:#0c1710;border:1px dashed var(--line);min-height:56px;color:var(--muted);line-height:1.55;font-size:14.5px}
.result b{color:var(--green);font-size:21px}
.result .plain{color:var(--text)}
.status{display:flex;gap:10px;flex-wrap:wrap;margin-top:16px}
.pill{padding:7px 12px;border-radius:999px;border:1px solid var(--line);font-size:13px;color:var(--muted)}
.pill.on{color:#07130b;background:var(--green);border-color:var(--green);font-weight:700}
.profiles{display:grid;gap:10px;margin-top:16px}
.profile{border:1px solid var(--line);border-radius:12px;padding:12px 14px;background:#0c1710}
.profile h3{margin:0 0 4px;font-size:15px}
.profile p{margin:0;color:var(--muted);font-size:13px;line-height:1.5}
.profile.hit{border-color:var(--green);box-shadow:0 0 0 1px var(--green) inset}
.profile.hit h3{color:var(--green)}
.sectiontitle{margin:30px 0 4px;font-size:24px}
.sectionsub{color:var(--muted);margin:0;line-height:1.5}
footer{color:var(--muted);text-align:center;padding:0 20px 30px;font-size:13.5px;line-height:1.7}
.userbar{display:flex;gap:10px;align-items:center;flex-wrap:wrap}
.userchip{border:1px solid var(--line);background:var(--panel);padding:8px 14px;border-radius:999px;font-size:13px;color:var(--text)}
.userchip b{color:var(--green)}
.logout{width:auto;margin:0;padding:8px 16px;border-radius:999px;background:transparent;border:1px solid var(--green);color:var(--green);font-size:13px;font-weight:700;text-decoration:none}
.upload{border:1px solid var(--green);border-radius:18px;padding:22px;background:linear-gradient(160deg,#18301f,var(--panel));margin-bottom:16px}
.upload h2{font-size:23px}
.upload .why{max-width:820px}
.uploadbtns{display:flex;gap:10px;flex-wrap:wrap;margin-top:16px;align-items:center}
.uploadbtns button,.uploadbtns a.btn{width:auto;margin:0;padding:12px 18px;border-radius:12px;font-size:15px;font-weight:800;text-decoration:none;display:inline-block}
a.btn.ghost{background:transparent;border:1px solid var(--green);color:var(--green)}
button.ghost{background:transparent;border:1px solid var(--green);color:var(--green)}
input[type=file]{width:auto;max-width:100%}
.sumgrid{display:grid;grid-template-columns:repeat(auto-fit,minmax(180px,1fr));gap:12px;margin-top:16px}
.sumcard{background:#0c1710;border:1px solid var(--line);border-radius:14px;padding:14px}
.sumcard small{color:var(--muted);text-transform:uppercase;letter-spacing:1px;font-size:11px}
.sumcard b{font-size:26px;display:block;margin:4px 0;color:var(--green)}
.sumcard p{color:var(--muted);font-size:13px;line-height:1.5;margin:0}
.tablewrap{overflow:auto;max-height:420px;margin-top:16px;border:1px solid var(--line);border-radius:12px}
table{border-collapse:collapse;width:100%;font-size:13px;min-width:760px}
th,td{padding:9px 11px;border-bottom:1px solid var(--line);text-align:left;vertical-align:top}
th{background:#0c1710;color:var(--lime);position:sticky;top:0}
td{color:var(--text)}
.skipped{color:var(--amber);font-size:13.5px;line-height:1.55;margin-top:12px}
.historyitem{border:1px solid var(--line);border-radius:12px;padding:12px 14px;background:#0c1710;margin-top:10px}
.historyitem b{color:var(--green)}
.historyitem span{color:var(--muted);font-size:13px;line-height:1.55}
.bigtool label{font-size:16px}.bigtool input,.bigtool select{padding:14px;font-size:17px}
.bigtool button{padding:17px;font-size:18px}.bigtool .result{font-size:16px}
.hidden{display:none!important}
@media(max-width:640px){header,main{padding-left:18px;padding-right:18px}h1{font-size:34px}}
</style></head><body>
<header><div><h1>Green<span>Sort</span></h1>
<div class="sub">GreenSort helps a city handle its waste better: it predicts how much waste is coming, identifies what type of waste it is, and shows how well the city is managing it — learned from real data on 130 Indian cities.</div></div>
<div class="userbar"><span class="badge" id="records">Loading data...</span>
<span class="userchip" id="userChip">Logged in as <b>{{ user_name }}</b> · {{ user_role }}</span>
<a class="logout" href="/logout">Log out</a></div></header>
<main>
<div class="howto"><b>How to use:</b>
<span class="step"><i>1</i> Upload your municipal report below</span>
<span class="step"><i>2</i> GreenSort reads every row and runs the models</span>
<span class="step"><i>3</i> Read the summary, download the results</span></div>


<section class="upload" id="uploadSection">
<span class="toolnum">Main workflow · Report upload</span>
<h2>Upload a municipal report, get decisions for every row</h2>
<p class="why">Nobody should type values one by one. Export the daily report from your weighbridge, collection vehicles or ward office as a CSV, upload it here, and GreenSort forecasts waste, identifies waste types with bin guidance, and groups cities — for the whole report at once.</p>
<div class="uploadbtns">
<a class="btn ghost" href="/api/template">Download report template</a>
<button class="ghost" type="button" onclick="trySample()">Try sample report</button>
<input type="file" id="reportFile" accept=".csv,.xlsx,.xls">
<button type="button" onclick="uploadReport()">Upload and analyse</button>
</div>
<div class="hint">CSV works best. Excel (.xlsx) also works when supported. Up to 5,000 rows. If a column is missing, GreenSort tells you exactly which one and still runs the other models.</div>
<div class="result" id="uploadStatus">Your report summary will appear here. New here? Tap “Try sample report”.</div>
<div class="sumgrid" id="uploadSummary"></div>
<div class="skipped" id="uploadSkipped"></div>
<div class="uploadbtns"><button class="ghost hidden" type="button" id="downloadResultsBtn" onclick="downloadResults()">Download results CSV</button></div>
<div class="tablewrap hidden" id="resultsWrap"><table id="resultsTable"></table></div>
<div class="hint hidden" id="resultsNote"></div>
</section>

<section class="kpis" id="overviewKpis">
<div class="card kpi"><small>Average daily waste</small><b><span id="kpiTons">-</span> tons</b><p>Per record in our data — one city entry. A typical entry is about 224 tons of waste in a single day.</p></div>
<div class="card kpi"><small>Average recycling</small><b id="kpiRec">-</b><p>Share of waste that gets recycled instead of dumped. Higher is better — the average city recycles only about a third.</p></div>
<div class="card kpi"><small>Average segregation</small><b id="kpiSeg">-</b><p>Share of waste separated at the source (wet vs dry) before collection. Separation is what makes recycling possible.</p></div>
<div class="card kpi"><small>Cities studied</small><b id="kCities">-</b><p>Indian cities in the dataset, covering 2015 to 2026 — over 25,000 records in total.</p></div>
</section>
<div class="status" id="status"></div>

<h2 class="sectiontitle" id="chartsTitle">What the data says</h2>
<p class="sectionsub" id="chartsSub">Three quick pictures from 25,203 city records before you try the tools.</p>
<section class="grid" id="chartsGrid">
<div class="card"><h2>Which waste is biggest?</h2><p class="takeaway">Organic (food and garden) waste dominates by far — composting it is the single biggest win for any city.</p><canvas id="cType"></canvas></div>
<div class="card"><h2>Is waste growing over time?</h2><p class="takeaway">Daily waste dipped around 2020, then climbed again and is at its highest in 2026. Cities need capacity planned ahead, not after.</p><canvas id="cYear"></canvas></div>
<div class="card"><h2>Which cities generate the most?</h2><p class="takeaway">Mumbai and Delhi top the list, followed by Kolkata and Bangalore — the biggest cities need the biggest waste systems.</p><canvas id="cCity"></canvas></div>
</section>

<h2 class="sectiontitle" id="toolsTitle">Quick single check</h2>
<p class="sectionsub" id="toolsSub">For one question or a what-if scenario. For real daily work, upload the report above. Each tool is a trained machine-learning model and the examples are one click.</p>
<section class="grid">

<div class="card" id="cardForecast"><span class="toolnum">Tool 1 · Forecasting · by Inchara</span>
<h2>How much waste will be generated?</h2>
<p class="why">For city planners: know tomorrow's waste today, so trucks, workers and processing plants are ready before the waste arrives.</p>
<span class="quality" id="qForecast">Random Forest model · R² 0.90 — explains about 90% of the variation · typical error ±57 tons/day</span>
<div class="presets"><span>Try:</span>
<button class="preset" onclick="presetForecast('metro')">Big metro city</button>
<button class="preset" onclick="presetForecast('town')">Small town</button></div>
<label>Year</label><input id="fYear" type="number" value="2026">
<label>Month</label><select id="fMonth"><option value="1">January</option><option value="2">February</option><option value="3">March</option><option value="4">April</option><option value="5">May</option><option value="6" selected>June</option><option value="7">July</option><option value="8">August</option><option value="9">September</option><option value="10">October</option><option value="11">November</option><option value="12">December</option></select>
<label>Season</label><select id="fSeason"><option>Winter</option><option selected>Summer</option><option>Monsoon</option></select>
<label>City size</label><select id="fCat"><option value="Metro">Metro — very large city</option><option value="Tier-1">Tier-1 — large city</option><option value="Tier-2" selected>Tier-2 — medium city</option><option value="Tier-3">Tier-3 — small town</option></select>
<label>Type of waste</label><select id="fType"><option>Organic</option><option>Construction</option><option>Plastic</option><option>Paper</option><option>Metal</option><option>Glass</option><option>Biomedical</option><option>E-Waste</option><option>Hazardous</option></select>
<label>People per square kilometre</label><input id="fDen" type="number" value="8000">
<div class="hint">How crowded the city is. A dense metro can be 15,000+; a small town may be under 3,000.</div>
<label>Urbanization (%)</label><input id="fUrb" type="number" value="55">
<div class="hint">Share of people living in urban areas. Big metros are usually 80% or more.</div>
<button onclick="forecast()">Predict daily waste</button>
<div class="result" id="rForecast">Your prediction will appear here, explained in plain words.</div></div>

<div class="card" id="cardClassify"><span class="toolnum">Tool 2 · Classification · by Gowri</span>
<h2>What type of waste is this?</h2>
<p class="why">For sorting at collection centres: describe the situation and the model names the most likely waste type — and which bin it belongs in.</p>
<span class="quality" id="qClassify">Gradient Boosting model · 87.4% correct on unseen test data · F1-macro 0.82 across 9 waste types</span>
<div class="presets"><span>Try:</span>
<button class="preset" onclick="presetClassify('metro')">Busy metro</button>
<button class="preset" onclick="presetClassify('town')">Small town</button></div>
<label>Season</label><select id="cSeason"><option>Winter</option><option selected>Summer</option><option>Monsoon</option></select>
<label>City size</label><select id="cCat"><option value="Metro">Metro — very large city</option><option value="Tier-1">Tier-1 — large city</option><option value="Tier-2" selected>Tier-2 — medium city</option><option value="Tier-3">Tier-3 — small town</option></select>
<label>People per square kilometre</label><input id="cDen" type="number" value="8000">
<div class="hint">How crowded the city is. A dense metro can be 15,000+; a small town may be under 3,000.</div>
<label>Waste generated per day (tons)</label><input id="cTons" type="number" step="0.1" value="120">
<div class="hint">Total daily waste in this situation. A typical record in our data is about 224 tons.</div>
<label>Recycling rate (%)</label><input id="cRec" type="number" step="0.1" value="45">
<div class="hint">Share of waste the city recycles. The average city manages about 37%.</div>
<label>City management score (1–10)</label><input id="cEff" type="number" step="0.1" min="1" max="10" value="6">
<div class="hint">How well the municipality runs waste services: 1 = very poor, 10 = excellent.</div>
<button onclick="classify()">Identify the waste type</button>
<div class="result" id="rClassify">The waste type and the right bin will appear here.</div></div>

<div class="card" id="cardCluster"><span class="toolnum">Tool 3 · Clustering · by Jeevan</span>
<h2>How well is this city managing waste?</h2>
<p class="why">For comparing cities fairly: the model groups cities into three kinds based on how much waste they make and how well they handle it — then tells you which kind yours is.</p>
<span class="quality" id="qCluster">KMeans model · 3 city groups found in the data · silhouette score 0.33</span>
<div class="presets"><span>Try:</span>
<button class="preset" onclick="presetCluster('big')">Huge city, low recycling</button>
<button class="preset" onclick="presetCluster('good')">Well-run city</button></div>
<label>Waste generated per day (tons)</label><input id="kTons" type="number" step="0.1" value="120">
<div class="hint">Total daily waste. A typical record is about 224 tons; the biggest generators reach thousands.</div>
<label>Recycling rate (%)</label><input id="kRec" type="number" step="0.1" value="45">
<div class="hint">Share of waste recycled. Average is about 37%; good cities pass 45%.</div>
<label>Segregation rate (%)</label><input id="kSeg" type="number" step="0.1" value="50">
<div class="hint">Share of waste separated at source (wet vs dry). Average is about 56%.</div>
<label>City management score (1–10)</label><input id="kEff" type="number" step="0.1" min="1" max="10" value="6">
<div class="hint">How well the municipality runs waste services: 1 = very poor, 10 = excellent.</div>
<button onclick="cluster()">Check this city</button>
<div class="result" id="rCluster">Your city's group and what it should do next will appear here.</div>
<div class="profiles">
<div class="profile" id="profile0"><h3>Group 0 · High-volume generators</h3><p>Average 2,820 tons/day, recycling only 31.7%. Priority: expand recycling capacity fast — volume is overwhelming the system.</p></div>
<div class="profile" id="profile1"><h3>Group 1 · Better performers</h3><p>Average 188 tons/day, recycling 46.2%, segregation 63.4%. Priority: sustain this and use these cities as the model for others.</p></div>
<div class="profile" id="profile2"><h3>Group 2 · Needs urgent support</h3><p>Average 92 tons/day, recycling 29.0%, segregation 49.2%, management score 4.52. Priority: improve segregation and municipal support first.</p></div>
</div></div>
</section>

<h2 class="sectiontitle">Recent report uploads</h2>
<p class="sectionsub" id="historySub">Saved automatically in the database every time a report is analysed.</p>
<section class="card" style="margin-top:16px"><div id="historyList">Loading history...</div></section>

<section id="adminSection" class="hidden">
<h2 class="sectiontitle">Admin · Users</h2>
<p class="sectionsub">Accounts that can log in to GreenSort. Passwords are stored only as secure hashes.</p>
<section class="card" style="margin-top:16px"><div id="usersList">Loading users...</div></section>
</section>
</main>
<footer>
Built by Team GreenSort — Inchara (forecasting) · Gowri (classification) · Jeevan (clustering) · Nagendra (app &amp; integration)<br>
Data: Waste Management and Recycling in Indian Cities (Kaggle) · 25,203 records · 130 cities · 2015–2026
</footer>
<script>
const $=id=>document.getElementById(id);
let avgDaily=223.7;
const chart=(id,type,d,color)=>{if(!window.Chart)return;new Chart($(id),{type,data:{labels:d.labels,datasets:[{data:d.values,backgroundColor:color,borderColor:color,fill:type==="line",tension:.35}]},options:{plugins:{legend:{display:false}},scales:{x:{ticks:{color:"#9db4a4"}},y:{ticks:{color:"#9db4a4"},grid:{color:"#223528"}}}}});};
function loadSummary(){fetch("/api/summary").then(r=>r.json()).then(s=>{
 $("records").textContent=s.records.toLocaleString()+" records · "+s.cities+" cities";
 avgDaily=s.avg_daily_tons;
 $("kpiTons").textContent=s.avg_daily_tons;$("kpiRec").textContent=s.avg_recycling+"%";
 $("kpiSeg").textContent=s.avg_segregation+"%";$("kCities").textContent=s.cities;
 chart("cType","bar",s.by_type,"#3ddc84");chart("cYear","line",s.by_year,"#b8e62e");chart("cCity","bar",s.by_city,"#ffb020");
 const names={forecast:"Forecast tool",classifier:"Classification tool",cluster:"City-group tool"};
 $("status").innerHTML=Object.entries(s.models_ready).map(([k,v])=>`<span class="pill ${v?"on":""}">${names[k]||k} ${v?"ready":"not loaded"}</span>`).join("");
 const m=s.metrics||{};
 if(m.forecast&&m.forecast.R2)$("qForecast").textContent=`Random Forest model · R² ${m.forecast.R2.toFixed(2)} — explains about ${Math.round(m.forecast.R2*100)}% of the variation · typical error ±${Math.round(m.forecast.MAE)} tons/day`;
 if(m.classifier&&m.classifier.Accuracy)$("qClassify").textContent=`Gradient Boosting model · ${(m.classifier.Accuracy*100).toFixed(1)}% correct on unseen test data · F1-macro ${m.classifier.F1_macro.toFixed(2)} across 9 waste types`;
 if(m.cluster&&m.cluster.Silhouette)$("qCluster").textContent=`KMeans model · ${m.cluster.Best_k} city groups found in the data · silhouette score ${m.cluster.Silhouette.toFixed(2)}`;
}).catch(()=>{if($("records").textContent==="Loading data...")$("records").textContent="Data summary unavailable";});}
let currentRole="", lastResults=null, lastColumns=[];
const esc=v=>String(v??"").replace(/[&<>"']/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
async function init(){
 try{
  const r=await fetch("/api/me");
  if(!r.ok){window.location="/login";return;}
  const me=await r.json(); currentRole=me.role;
  $("userChip").innerHTML=`Logged in as <b>${esc(me.name)}</b> · ${esc(me.role)}`;
  applyRole(me.role);
  if(me.role!=="staff")loadSummary(); else $("records").textContent="Collection staff dashboard";
  loadHistory();
  if(me.role==="admin")loadUsers();
 }catch(e){window.location="/login";}
}
function applyRole(role){
 const hide=id=>{const el=$(id);if(el)el.classList.add("hidden");};
 if(role==="staff"){
  ["overviewKpis","status","chartsTitle","chartsSub","chartsGrid","cardForecast","cardCluster"].forEach(hide);
  $("cardClassify").classList.add("bigtool");
  $("toolsTitle").textContent="Sort a waste load";
  $("toolsSub").textContent="One load at a time: describe it, tap the green button, follow the bin guidance. For a full day's loads, upload the report above.";
 }
 if(role==="planner"){hide("cardClassify");}
 if(role==="admin"){$("adminSection").classList.remove("hidden");}
}
async function loadHistory(){
 try{
  const r=await fetch("/api/history"); const d=await r.json();
  if(!d.batches||!d.batches.length){$("historyList").innerHTML='<span style="color:var(--muted)">No reports uploaded yet. Try the sample report above.</span>';return;}
  $("historyList").innerHTML=d.batches.map(b=>{
   const s=b.summary||{}; const bits=[`${b.rows} rows`];
   if(s.forecast_avg_tons_per_day!==undefined)bits.push(`avg forecast ${s.forecast_avg_tons_per_day} tons/day`);
   if(s.dangerous_count!==undefined)bits.push(`${s.dangerous_count} dangerous loads`);
   if(s.needs_urgent_support_count!==undefined)bits.push(`${s.needs_urgent_support_count} need urgent support`);
   return `<div class="historyitem"><b>${esc(b.filename)}</b> <span>· ${esc(b.user_name)} (${esc(b.user_role)}) · ${esc((b.created_at||"").replace("T"," ").slice(0,16))} UTC<br>${bits.join(" · ")}</span></div>`;
  }).join("");
 }catch(e){$("historyList").textContent="History unavailable right now.";}
}
async function loadUsers(){
 try{
  const r=await fetch("/api/users"); const d=await r.json();
  $("usersList").innerHTML=(d.users||[]).map(u=>`<div class="historyitem"><b>${esc(u.name)}</b> <span>· ${esc(u.email)} · role: ${esc(u.role)}</span></div>`).join("")||"No users found.";
 }catch(e){$("usersList").textContent="User list unavailable right now.";}
}
function summaryCards(s){
 const cards=[];
 const add=(label,value,note)=>cards.push({label,value,note});
 const forecast=()=>{if(s.forecast_avg_tons_per_day!==undefined)add("Average forecast",s.forecast_avg_tons_per_day+" tons/day",`Total across report: ${s.forecast_total_tons_per_day} tons/day. Plan trucks and capacity around this.`);};
 const classify=()=>{
  if(s.category_counts){const top=Object.entries(s.category_counts).slice(0,3).map(([k,v])=>`${k}: ${v}`).join(" · ");
   add("Waste types found",Object.keys(s.category_counts).length,top);}
  if(s.dangerous_count!==undefined)add("Dangerous loads",s.dangerous_count,"Biomedical, hazardous or e-waste. These need authorised pickup, never normal bins.");};
 const cluster=()=>{if(s.needs_urgent_support_count!==undefined)add("Need urgent support",s.needs_urgent_support_count,"Records in the weakest city group. Improve segregation and municipal support first.");};
 add("Rows processed",s.rows_processed,s.rows_with_missing_values?`${s.rows_with_missing_values} rows had missing values and were skipped where needed.`:"Every row was complete.");
 if(currentRole==="staff"){classify();forecast();cluster();}else{forecast();classify();cluster();}
 return cards.map(c=>`<div class="sumcard"><small>${esc(c.label)}</small><b>${esc(c.value)}</b><p>${esc(c.note)}</p></div>`).join("");
}
function renderUpload(d){
 lastResults=d.rows||[]; lastColumns=d.columns||[];
 $("uploadStatus").innerHTML=`<span class="plain">Analysed <b>${esc(d.filename)}</b> — ${d.summary.rows_processed} rows. Summary below, full results in the table and downloadable CSV.</span>`;
 $("uploadSummary").innerHTML=summaryCards(d.summary);
 $("uploadSkipped").innerHTML=(d.skipped&&d.skipped.length)?"Skipped: "+d.skipped.map(x=>`${esc(x.model)} (${esc(x.reason)})`).join("; ")+".":"";
 const preferred=["City","Year","Month","Waste_Type","Daily_Waste_Generation_Tons","Predicted_Tons_Per_Day","Predicted_Waste_Type","Guidance","City_Group","Group_Name"];
 const cols=preferred.filter(c=>lastColumns.includes(c));
 const show=lastResults.slice(0,50);
 $("resultsTable").innerHTML="<tr>"+cols.map(c=>`<th>${esc(c.replaceAll("_"," "))}</th>`).join("")+"</tr>"+
  show.map(row=>"<tr>"+cols.map(c=>`<td>${esc(row[c]??"")}</td>`).join("")+"</tr>").join("");
 $("resultsWrap").classList.remove("hidden");
 $("downloadResultsBtn").classList.remove("hidden");
 const note=$("resultsNote"); note.classList.remove("hidden");
 note.textContent=lastResults.length>50?`Showing first 50 of ${lastResults.length} rows. Download the CSV for all rows.`:`Showing all ${lastResults.length} rows.`;
 loadHistory();
}
async function handleUploadResponse(r){
 const d=await r.json().catch(()=>({error:"Something went wrong. Please try again."}));
 if(!r.ok||d.error){$("uploadStatus").textContent=d.error||"Upload failed. Please try again.";return;}
 renderUpload(d);
}
async function uploadReport(){
 const input=$("reportFile");
 if(!input.files.length){$("uploadStatus").textContent="Please choose a report file first — or tap Try sample report.";return;}
 $("uploadStatus").textContent="Reading your report and running the models...";
 const fd=new FormData(); fd.append("report",input.files[0]);
 try{await handleUploadResponse(await fetch("/api/upload",{method:"POST",body:fd}));}
 catch(e){$("uploadStatus").textContent="Something went wrong — is the app still running?";}
}
async function trySample(){
 $("uploadStatus").textContent="Running the sample report...";
 try{await handleUploadResponse(await fetch("/api/sample",{method:"POST"}));}
 catch(e){$("uploadStatus").textContent="Something went wrong — is the app still running?";}
}
function downloadResults(){
 if(!lastResults||!lastResults.length)return;
 const q=v=>`"${String(v??"").replaceAll('"','""')}"`;
 const csv=[lastColumns.map(q).join(",")].concat(lastResults.map(row=>lastColumns.map(c=>q(row[c])).join(","))).join("\n");
 const a=document.createElement("a");
 a.href=URL.createObjectURL(new Blob([csv],{type:"text/csv"}));
 a.download="greensort_results.csv"; a.click(); URL.revokeObjectURL(a.href);
}
init();
async function post(url,body,el,fmt){el.textContent="Working on it...";
 try{const r=await fetch(url,{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(body)});
 const d=await r.json();el.innerHTML=d.error?d.error:fmt(d);}catch(e){el.textContent="Something went wrong — is the app still running?";}}
function forecast(){post("/api/forecast",{Year:+$("fYear").value,Month:+$("fMonth").value,Season:$("fSeason").value,City_Category:$("fCat").value,Waste_Type:$("fType").value,Population_Density:+$("fDen").value,Urbanization_Rate:+$("fUrb").value},$("rForecast"),d=>{
 const v=d.prediction_tons_per_day,pct=Math.round(Math.abs(v-avgDaily)/avgDaily*100),rel=v>=avgDaily?`${pct}% above`:`${pct}% below`;
 return `<b>${v} tons/day</b><br><span class="plain">Expected daily ${$("fType").value.toLowerCase()} waste for these conditions — ${rel} the typical record of ${avgDaily} tons/day. Plan trucks and processing capacity around this number.</span>`;});}
function classify(){post("/api/classify",{Season:$("cSeason").value,City_Category:$("cCat").value,Population_Density:+$("cDen").value,Daily_Waste_Generation_Tons:+$("cTons").value,Recycling_Rate:+$("cRec").value,Municipal_Efficiency_Score:+$("cEff").value},$("rClassify"),d=>`<b>${d.category} waste</b><br><span class="plain">${d.guidance}</span><br>Putting waste in the right bin is what keeps recyclable material out of landfills.`);}
const PROFILES={
 0:{name:"High-volume generators",text:"This city generates a very large amount of waste and recycles a low share of it. The priority is expanding recycling capacity before volume overwhelms the system."},
 1:{name:"Better performers",text:"This city recycles and segregates better than most. The priority is to sustain this performance and use cities like this as the model for others."},
 2:{name:"Needs urgent support",text:"This city segregates and recycles poorly and its waste services score low. The priority is better segregation at source and stronger municipal support."}};
function cluster(){post("/api/cluster",{Daily_Waste_Generation_Tons:+$("kTons").value,Recycling_Rate:+$("kRec").value,Waste_Segregation_Rate:+$("kSeg").value,Municipal_Efficiency_Score:+$("kEff").value},$("rCluster"),d=>{
 [0,1,2].forEach(i=>$("profile"+i).classList.toggle("hit",i===d.cluster));
 const p=PROFILES[d.cluster]||{name:"Group "+d.cluster,text:""};
 return `<b>${p.name}</b><br><span class="plain">Group ${d.cluster} of 3. ${p.text}</span>`;});}
function setFields(map){Object.entries(map).forEach(([id,v])=>{$(id).value=v;});}
function presetForecast(kind){
 if(kind==="metro")setFields({fYear:2026,fMonth:6,fSeason:"Summer",fCat:"Metro",fType:"Organic",fDen:15000,fUrb:85});
 else setFields({fYear:2026,fMonth:6,fSeason:"Summer",fCat:"Tier-3",fType:"Organic",fDen:2500,fUrb:30});
 forecast();}
function presetClassify(kind){
 if(kind==="metro")setFields({cSeason:"Summer",cCat:"Metro",cDen:15000,cTons:400,cRec:30,cEff:7});
 else setFields({cSeason:"Summer",cCat:"Tier-3",cDen:2500,cTons:40,cRec:50,cEff:5});
 classify();}
function presetCluster(kind){
 if(kind==="big")setFields({kTons:2500,kRec:30,kSeg:60,kEff:7.5});
 else setFields({kTons:150,kRec:55,kSeg:70,kEff:8});
 cluster();}
</script></body></html>"""


@app.route("/")
@login_required
def index():
    user = current_user()
    return render_template_string(PAGE, user_name=user["name"],
                                  user_role=user["role"])


if __name__ == "__main__":
    app.run(debug=False, use_reloader=False, port=5000)
