"""
Project GreenSort - Intelligent Waste Management and Recycling
Member 4: App, dashboard and integration (Nagendra)
Flask + HTML/CSS/JS + Chart.js

INTEGRATION (12:00 model freeze) - drop files in, restart, done:
    models/forecast_model.joblib     Inchara (Member 1)
    models/classifier_model.joblib   Gowri   (Member 2)
    models/cluster_model.joblib      Jeevan  (Member 3)
    metrics/forecast_metrics.json    {"MAE":..,"RMSE":..,"R2":..}
    metrics/classifier_metrics.json  {"Accuracy":..,"F1_macro":..}
    metrics/cluster_metrics.json     {"Best_k":..,"Silhouette":..}

Teammates must save the FULL pipeline (preprocessing + model) with joblib,
trained on a DataFrame with exactly the input columns below.
Data: cleaned_data.csv next to this file (25,203 records).
Run:  pip install flask pandas scikit-learn joblib
      python app.py   ->  http://127.0.0.1:5000
"""
import json
import os

import pandas as pd
from flask import Flask, jsonify, render_template_string, request

BASE = os.path.dirname(os.path.abspath(__file__))
app = Flask(__name__)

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
def forecast():
    pred, err = predict("forecast_model.joblib", FORECAST_INPUTS, request.get_json(force=True))
    if err:
        return jsonify({"error": err}), 400
    return jsonify({"prediction_tons_per_day": round(float(pred), 2)})


@app.route("/api/classify", methods=["POST"])
def classify():
    pred, err = predict("classifier_model.joblib", CLASSIFIER_INPUTS, request.get_json(force=True))
    if err:
        return jsonify({"error": err}), 400
    label = str(pred)
    return jsonify({"category": label, "guidance": GUIDE.get(label.lower(), "Segregate at source.")})


@app.route("/api/cluster", methods=["POST"])
def cluster():
    pred, err = predict("cluster_model.joblib", CLUSTER_INPUTS, request.get_json(force=True))
    if err:
        return jsonify({"error": err}), 400
    return jsonify({"cluster": int(pred)})


PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>GreenSort - Intelligent Waste Management</title>
<script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.1/dist/chart.umd.min.js"></script>
<style>
:root{--bg:#0a120d;--panel:#111c14;--panel2:#16241a;--line:#223528;--text:#e8f2ea;--muted:#93a89a;--green:#3ddc84;--lime:#b8e62e;--amber:#ffb020}
*{box-sizing:border-box}body{margin:0;font-family:Segoe UI,system-ui,sans-serif;background:radial-gradient(1000px 500px at 80% -10%,#1d3a24,var(--bg));color:var(--text)}
header{padding:28px 36px 8px;display:flex;justify-content:space-between;align-items:end;flex-wrap:wrap;gap:12px}
h1{margin:0;font-size:40px;letter-spacing:-1px}h1 span{color:var(--green)}
.sub{color:var(--muted);margin-top:6px}
.badge{border:1px solid var(--line);background:var(--panel);padding:8px 14px;border-radius:999px;color:var(--muted);font-size:13px}
main{padding:20px 36px 40px;max-width:1280px;margin:auto}
.kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));gap:16px}
.card{background:linear-gradient(160deg,var(--panel2),var(--panel));border:1px solid var(--line);border-radius:18px;padding:20px}
.kpi b{font-size:32px;display:block}.kpi small{color:var(--muted);text-transform:uppercase;letter-spacing:1px;font-size:11px}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(340px,1fr));gap:16px;margin-top:16px}
h2{margin:0 0 14px;font-size:18px}canvas{max-height:280px}
label{display:block;color:var(--muted);font-size:13px;margin:12px 0 5px}
input,select{width:100%;padding:11px 12px;border-radius:10px;border:1px solid var(--line);background:#0c1710;color:var(--text)}
button{margin-top:18px;width:100%;padding:13px;border:0;border-radius:12px;background:linear-gradient(90deg,var(--green),var(--lime));color:#07130b;font-weight:700;cursor:pointer;font-size:15px}
.result{margin-top:16px;padding:14px;border-radius:12px;background:#0c1710;border:1px dashed var(--line);min-height:52px;color:var(--muted)}
.result b{color:var(--green);font-size:20px}
.status{display:flex;gap:10px;flex-wrap:wrap;margin-top:16px}
.pill{padding:7px 12px;border-radius:999px;border:1px solid var(--line);font-size:13px;color:var(--muted)}
.pill.on{color:#07130b;background:var(--green);border-color:var(--green);font-weight:700}
footer{color:var(--muted);text-align:center;padding:0 20px 28px;font-size:13px}
</style></head><body>
<header><div><h1>Green<span>Sort</span></h1>
<div class="sub">Intelligent Waste Management and Recycling - classify, forecast, cluster</div></div>
<div class="badge" id="records">Loading data...</div></header>
<main>
<section class="kpis">
<div class="card kpi"><small>Avg waste / record</small><b id="kpiTons">-</b><span>tons per day</span></div>
<div class="card kpi"><small>Avg recycling rate</small><b id="kpiRec">-</b><span>percent</span></div>
<div class="card kpi"><small>Avg segregation rate</small><b id="kpiSeg">-</b><span>percent</span></div>
<div class="card kpi"><small>Cities covered</small><b id="kCities">-</b><span>across India</span></div>
</section>
<div class="status" id="status"></div>
<section class="grid">
<div class="card"><h2>Average daily waste by type (tons)</h2><canvas id="cType"></canvas></div>
<div class="card"><h2>Waste generation trend by year</h2><canvas id="cYear"></canvas></div>
<div class="card"><h2>Top cities by average daily waste</h2><canvas id="cCity"></canvas></div>
</section>
<section class="grid">
<div class="card"><h2>Forecast waste generation</h2>
<label>Year</label><input id="fYear" type="number" value="2026">
<label>Month</label><input id="fMonth" type="number" min="1" max="12" value="6">
<label>Season</label><select id="fSeason"><option>Winter</option><option selected>Summer</option><option>Monsoon</option></select>
<label>City category</label><select id="fCat"><option>Metro</option><option>Tier-1</option><option selected>Tier-2</option><option>Tier-3</option></select>
<label>Waste type</label><select id="fType"><option>Organic</option><option>Construction</option><option>Plastic</option><option>Paper</option><option>Metal</option><option>Glass</option><option>Biomedical</option><option>E-Waste</option><option>Hazardous</option></select>
<label>Population density</label><input id="fDen" type="number" value="8000">
<label>Urbanization rate (%)</label><input id="fUrb" type="number" value="55">
<button onclick="forecast()">Predict tons / day</button><div class="result" id="rForecast">Forecast model result appears here.</div></div>

<div class="card"><h2>Classify waste category</h2>
<label>Season</label><select id="cSeason"><option>Winter</option><option selected>Summer</option><option>Monsoon</option></select>
<label>City category</label><select id="cCat"><option>Metro</option><option>Tier-1</option><option selected>Tier-2</option><option>Tier-3</option></select>
<label>Population density</label><input id="cDen" type="number" value="8000">
<label>Daily waste generation (tons)</label><input id="cTons" type="number" step="0.1" value="120">
<label>Recycling rate (%)</label><input id="cRec" type="number" step="0.1" value="45">
<label>Municipal efficiency score (1-10)</label><input id="cEff" type="number" step="0.1" value="6">
<button onclick="classify()">Predict category</button><div class="result" id="rClassify">Predicted category and segregation guidance appear here.</div></div>

<div class="card"><h2>Waste-stream cluster</h2>
<label>Daily waste generation (tons)</label><input id="kTons" type="number" step="0.1" value="120">
<label>Recycling rate (%)</label><input id="kRec" type="number" step="0.1" value="45">
<label>Segregation rate (%)</label><input id="kSeg" type="number" step="0.1" value="50">
<label>Municipal efficiency score (1-10)</label><input id="kEff" type="number" step="0.1" value="6">
<button onclick="cluster()">Find cluster</button><div class="result" id="rCluster">Cluster assignment appears here. Interpret it with the cluster profile table.</div></div>
</section>
</main>
<footer>Project GreenSort - structured-data ML prototype - dataset: Waste Management and Recycling in Indian Cities (Kaggle)</footer>
<script>
const $=id=>document.getElementById(id);
const chart=(id,type,d,color)=>new Chart($(id),{type,data:{labels:d.labels,datasets:[{data:d.values,backgroundColor:color,borderColor:color,fill:type==="line",tension:.35}]},options:{plugins:{legend:{display:false}},scales:{x:{ticks:{color:"#93a89a"}},y:{ticks:{color:"#93a89a"},grid:{color:"#223528"}}}}});
fetch("/api/summary").then(r=>r.json()).then(s=>{
 $("records").textContent=s.records.toLocaleString()+" records - "+s.cities+" cities";
 $("kpiTons").textContent=s.avg_daily_tons;$("kpiRec").textContent=s.avg_recycling+"%";
 $("kpiSeg").textContent=s.avg_segregation+"%";$("kCities").textContent=s.cities;
 chart("cType","bar",s.by_type,"#3ddc84");chart("cYear","line",s.by_year,"#b8e62e");chart("cCity","bar",s.by_city,"#ffb020");
 $("status").innerHTML=Object.entries(s.models_ready).map(([k,v])=>`<span class="pill ${v?"on":""}">${k} model ${v?"ready":"pending"}</span>`).join("");
});
async function post(url,body,el,fmt){el.textContent="Predicting...";
 try{const r=await fetch(url,{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(body)});
 const d=await r.json();el.innerHTML=d.error?d.error:fmt(d);}catch(e){el.textContent="Server error - is Flask running?";}}
function forecast(){post("/api/forecast",{Year:+$("fYear").value,Month:+$("fMonth").value,Season:$("fSeason").value,City_Category:$("fCat").value,Waste_Type:$("fType").value,Population_Density:+$("fDen").value,Urbanization_Rate:+$("fUrb").value},$("rForecast"),d=>`<b>${d.prediction_tons_per_day}</b> tons/day predicted`);}
function classify(){post("/api/classify",{Season:$("cSeason").value,City_Category:$("cCat").value,Population_Density:+$("cDen").value,Daily_Waste_Generation_Tons:+$("cTons").value,Recycling_Rate:+$("cRec").value,Municipal_Efficiency_Score:+$("cEff").value},$("rClassify"),d=>`<b>${d.category}</b><br>${d.guidance}`);}
function cluster(){post("/api/cluster",{Daily_Waste_Generation_Tons:+$("kTons").value,Recycling_Rate:+$("kRec").value,Waste_Segregation_Rate:+$("kSeg").value,Municipal_Efficiency_Score:+$("kEff").value},$("rCluster"),d=>`Assigned to <b>Cluster ${d.cluster}</b>`);}
</script></body></html>"""


@app.route("/")
def index():
    return render_template_string(PAGE)


if __name__ == "__main__":
    app.run(debug=False, use_reloader=False, port=5000)
