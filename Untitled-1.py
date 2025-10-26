# Retry the custom-weights run cleanly in a single cell.
# Weights: demand=0.7, risk=0.2, salary=0.1

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_squared_error
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import textwrap

from pathlib import Path

OUTPUT_DIR = Path(r"C:\Users\Gopi\OneDrive - The University of Memphis\Desktop\PROJECT\outputs")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

suffix = "_w070201"  # keep or change if you like

def force_windows_output_paths():
    global excel_path, bar_png, pie_png, pdf_path
    excel_path = OUTPUT_DIR / f"ML_Role_Strength_Weighted_Report{suffix}.xlsx"
    bar_png    = OUTPUT_DIR / f"weighted_strength_2035_bar{suffix}.png"
    pie_png    = OUTPUT_DIR / f"weighted_strength_2035_pie{suffix}.png"
    pdf_path   = OUTPUT_DIR / f"Role_Strategy_Report_2035{suffix}.pdf"

# Call this once right BEFORE saving Excel/images/PDF
force_windows_output_paths()
print("Excel:", excel_path)
print("Bar  :", bar_png)
print("Pie  :", pie_png)
print("PDF  :", pdf_path)

# Optional guard to fail fast if any leftover sneaks in:
for p in (excel_path, bar_png, pie_png, pdf_path):
    assert str(p).lower().startswith(str(OUTPUT_DIR).lower()), f"Bad path: {p}"




# ----- Build datasets -----
roles = ["AI Engineer","Machine Learning Engineer","Deep Learning Engineer","NLP Engineer",
         "Data Scientist","Data Engineer","Data Analyst","Business Analyst","BI Developer","Data Architect"]

career_templates = {
    "AI Engineer":{"focus":["Build small AI prototypes","Lead ML system deployment","Design enterprise AI strategy & architecture"],
                   "skills":["Python, TensorFlow, basic NLP, Git","Deep Learning, NLP, MLOps, Model Optimization","AI Strategy, LLMs, Prompt Engineering, MLOps leadership"],
                   "tools":["Keras, Hugging Face, REST APIs","PyTorch, LangChain, Docker, Kubernetes","Azure AI, OpenAI, Vertex AI, MLflow"],
                   "salary":[115000,150000,195000]},
    "Machine Learning Engineer":{"focus":["Implement models from specs","Own model training & serving","Own ML platforms & scalability"],
                   "skills":["Python, scikit-learn, feature engineering","TensorFlow/PyTorch, CI/CD for ML, monitoring","Distributed training, feature store, model governance"],
                   "tools":["scikit-learn, Pandas, Git","TensorFlow, PyTorch, FastAPI, Docker","Kubeflow, Feast, Airflow, Spark, MLflow"],
                   "salary":[108000,145000,185000]},
    "Deep Learning Engineer":{"focus":["Train CNN/RNN models for perception","Optimize DL models for latency & scale","Architect multi-modal DL systems"],
                   "skills":["PyTorch/TensorFlow, CNNs/RNNs, augmentation","Quantization, distillation, mixed precision, ONNX","Multi-modal fusion, retrieval-augmented methods, MLOps"],
                   "tools":["PyTorch, TensorFlow, Albumentations","TensorRT, ONNX Runtime, Torch-TensorRT","Ray/Triton Inference, MLflow, Kubernetes"],
                   "salary":[120000,155000,200000]},
    "NLP Engineer":{"focus":["Build and fine-tune NLP/LLM models","Productionize chat/search/ranking systems","Own enterprise NLP/LLM strategy"],
                   "skills":["Tokenization, embeddings, transformers, prompt design","RAG, evaluation, safety/guardrails, latency tuning","Domain adaptation, governance, observability of LLMs"],
                   "tools":["Hugging Face, spaCy, NLTK","LangChain/LlamaIndex, vector DBs (FAISS/PGVector)","OpenAI/Azure AI, Vertex AI, Guardrails"],
                   "salary":[118000,152000,198000]},
    "Data Scientist":{"focus":["EDA & basic modeling","Predictive modeling & experimentation","Own DS roadmap & causal inference"],
                   "skills":["Pandas, SQL, Visualization, Statistics","Experiment design, advanced ML, model validation","Causal inference, uplift modeling, comms & leadership"],
                   "tools":["Jupyter, Tableau/Power BI, scikit-learn","SageMaker/Vertex AI, MLflow, Git","Databricks, Snowflake, Experiment platforms"],
                   "salary":[100000,130000,165000]},
    "Data Engineer":{"focus":["Build ETL jobs","Design data pipelines","Architect data platforms"],
                   "skills":["SQL, Python, ETL basics","Spark, Kafka, orchestration, DevOps basics","Streaming, lakehouse, cost/perf optimization"],
                   "tools":["Airbyte, dbt, SQL","Airflow, Spark, Kafka, Terraform","Databricks, Snowflake/BigQuery, Delta Lake, Kubernetes"],
                   "salary":[100000,125000,155000]},
    "Data Analyst":{"focus":["Build dashboards & reports","Own department metrics & analyses","Analytics strategy & stakeholder enablement"],
                   "skills":["Excel, SQL, basic Python, data storytelling","A/B testing, cohort analysis, KPI design","Forecasting, stakeholder management, data quality"],
                   "tools":["Excel, Power BI/Tableau","Power BI/Tableau, SQL, Python","Looker/Power BI/Tableau, dbt, QA tools"],
                   "salary":[80000,95000,120000]},
    "Business Analyst":{"focus":["Gather requirements & map processes","Translate business to data/tech solutions","Own roadmap & KPI frameworks"],
                   "skills":["Process mapping, documentation, SQL basics","Stakeholder mgmt, storytelling, light analytics","Product thinking, ROI modeling, governance"],
                   "tools":["Excel, Confluence, Jira","Power BI/Tableau, SQL, BPM tools","ERP/CRM analytics, A/B testing platforms"],
                   "salary":[75000,90000,115000]},
    "BI Developer":{"focus":["Develop BI models & visuals","Optimize semantic layers & performance","Design enterprise BI architecture"],
                   "skills":["DAX/MDX, SQL, data modeling (star/snowflake)","Performance tuning, row-level security, CI/CD BI","Data governance, semantic modeling at scale"],
                   "tools":["Power BI, Tableau, SSRS","Power BI Premium, Tabular Editor, Git","Semantic Layer tools, LookML, Data Catalog"],
                   "salary":[90000,110000,135000]},
    "Data Architect":{"focus":["Document schemas & standards","Design data warehouses/lakes","Lead enterprise data strategy"],
                   "skills":["Data modeling, SQL, documentation","Distributed systems, security, lineage","Architecture governance, cost mgmt, scalability"],
                   "tools":["ER/Studio, Draw.io, SQL","Snowflake/BigQuery/Redshift, Spark, Kafka","Databricks, Terraform, Catalog/Lineage platforms"],
                   "salary":[120000,150000,195000]},
}

levels = ["I","II","III"]
level_names = {"I":"Entry / Junior","II":"Mid-Level","III":"Senior / Lead"}

career_rows = []
for role in roles:
    t = career_templates[role]
    for i,lvl in enumerate(levels):
        career_rows.append({"Role":role,"Production (Seniority)":lvl,"Level Name":level_names[lvl],
                            "Main Focus":t["focus"][i],"Key Skills":t["skills"][i],"Tools & Technologies":t["tools"][i],
                            "Avg Salary ($)":t["salary"][i]})
df_career = pd.DataFrame(career_rows)

base_salary_2025 = {"AI Engineer":135000,"Machine Learning Engineer":128000,"Deep Learning Engineer":132000,"NLP Engineer":130000,
                    "Data Scientist":120000,"Data Engineer":115000,"Data Analyst":90000,"Business Analyst":85000,
                    "BI Developer":105000,"Data Architect":145000}
base_demand_2025 = {"AI Engineer":91,"Machine Learning Engineer":86,"Deep Learning Engineer":88,"NLP Engineer":89,
                    "Data Scientist":80,"Data Engineer":78,"Data Analyst":65,"Business Analyst":60,"BI Developer":72,"Data Architect":83}
base_automation_2025 = {"AI Engineer":5,"Machine Learning Engineer":7,"Deep Learning Engineer":6,"NLP Engineer":6,
                        "Data Scientist":10,"Data Engineer":12,"Data Analyst":20,"Business Analyst":18,"BI Developer":15,"Data Architect":8}

years = [2025,2030,2035]
prod_by_year = {2025:"I",2030:"II",2035:"III"}

growth_rows = []
for role in roles:
    for yr in years:
        if yr==2025:
            sal = base_salary_2025[role]; demand = base_demand_2025[role]; risk = base_automation_2025[role]
        elif yr==2030:
            sal = round(base_salary_2025[role]*1.15); demand = min(100, base_demand_2025[role]+5); risk = max(1, base_automation_2025[role]-2)
        else:
            sal = round(base_salary_2025[role]*1.35); demand = min(100, base_demand_2025[role]+8); risk = max(1, base_automation_2025[role]-4)
        strength = "Outstanding" if demand-(risk/2)>=88 else "Excellent" if demand-(risk/2)>=80 else "Strong" if demand-(risk/2)>=70 else "Moderate"
        growth_rows.append({"Role":role,"Year":yr,"Production (Time)":prod_by_year[yr],
                            "Future Demand (%)":demand,"Automation Risk (%)":risk,"Avg Salary ($)":sal,"Strength":strength})
df_growth = pd.DataFrame(growth_rows)

def count_items(x):
    if pd.isna(x): return 0
    return len([s.strip() for s in str(x).split(",") if s.strip()])

df_career["SkillsCount"] = df_career["Key Skills"].apply(count_items)
df_career["ToolsCount"] = df_career["Tools & Technologies"].apply(count_items)

prod_map = {"I":1,"II":2,"III":3}
df_growth["StrengthScore"] = df_growth["Future Demand (%)"] - (df_growth["Automation Risk (%)"]/2.0)

df_ml = pd.merge(df_growth.rename(columns={"Production (Time)":"Production"}),
                 df_career.rename(columns={"Production (Seniority)":"Production"})[["Role","Production","SkillsCount","ToolsCount"]],
                 on=["Role","Production"], how="left")

df_ml["SkillsCount"] = df_ml["SkillsCount"].fillna(0).astype(int)
df_ml["ToolsCount"] = df_ml["ToolsCount"].fillna(0).astype(int)
df_ml["ProductionLevelInt"] = df_ml["Production"].map(prod_map).astype(int)

# ---- Custom weights ----
w_demand, w_risk, w_salary = 0.7, 0.2, 0.1
suffix = "_w070201"

df_ml["SalaryNorm"] = df_ml.groupby("Year")["Avg Salary ($)"].transform(lambda s: 100*(s - s.min())/(s.max()-s.min()))
df_ml["WeightedStrength"] = w_demand*df_ml["Future Demand (%)"] - w_risk*df_ml["Automation Risk (%)"] + w_salary*df_ml["SalaryNorm"]

def lab(score):
    if score>=88: return "Outstanding"
    if score>=80: return "Excellent"
    if score>=70: return "Strong"
    return "Moderate"
df_ml["WeightedStrengthLabel"] = df_ml["WeightedStrength"].apply(lab)

# ---- Train baseline model ----
feature_cols_num = ["ProductionLevelInt","Year","SkillsCount","ToolsCount","Avg Salary ($)","Future Demand (%)","Automation Risk (%)"]
feature_cols_cat = ["Role"]
target_col = "StrengthScore"

preprocess = ColumnTransformer([("cat", OneHotEncoder(handle_unknown="ignore"), feature_cols_cat),
                                ("num", "passthrough", feature_cols_num)])
pipe = Pipeline([("prep", preprocess), ("model", RandomForestRegressor(n_estimators=300, random_state=42))])

X = df_ml[feature_cols_cat + feature_cols_num]; y = df_ml[target_col]
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, random_state=42)
pipe.fit(Xtr, ytr)
yhat = pipe.predict(Xte)

df_ml["PredictedStrengthScore"] = pipe.predict(X)
df_ml["PredictedStrengthLabel"] = df_ml["PredictedStrengthScore"].apply(lab)

# ---- Save Excel ----
# ---------- WRITE EXCEL ----------
with pd.ExcelWriter(excel_path, engine="openpyxl") as writer:
    # ↓↓ ALL of these lines must be indented exactly like this ↓↓
    df_ml.to_excel(writer, sheet_name="All_Predictions", index=False)

    (df_ml[df_ml["Year"] == 2035]
        .sort_values("WeightedStrength", ascending=False)
        .to_excel(writer, sheet_name="Ranked_2035_Weighted", index=False))

    (df_ml[df_ml["Year"] == 2035]
        .sort_values("PredictedStrengthScore", ascending=False)
        .to_excel(writer, sheet_name="Ranked_2035_Predicted", index=False))
# ---------- end of with-block ----------

# You are now OUTSIDE the with-block, so do NOT indent below
df2035 = df_ml[df_ml["Year"] == 2035].copy()

df2035_w = df2035.sort_values("WeightedStrength", ascending=False)

# ---- Charts ----
df2035 = df_ml[df_ml["Year"]==2035].copy()
df2035_w = df2035.sort_values("WeightedStrength", ascending=False)

plt.figure(figsize=(11,6))
plt.bar(df2035_w["Role"], df2035_w["WeightedStrength"])
plt.title(f"Weighted Strength by Role (2035) — demand={w_demand}, risk={w_risk}, salary={w_salary}")
plt.ylabel("Weighted Strength (0–100)")
plt.xticks(rotation=45, ha="right")
plt.tight_layout()
plt.savefig(str(bar_png), dpi=200)
print("bar_png ->", bar_png, "| type:", type(bar_png))
assert bar_png.parent.exists() 
plt.show()

plt.figure(figsize=(8.5,8.5))
labels = [textwrap.fill(r,18) for r in df2035_w["Role"]]
plt.pie(df2035_w["WeightedStrength"], labels=labels, autopct="%1.1f%%", startangle=90)
plt.title("Share of Weighted Strength by Role (2035)")
plt.tight_layout()
plt.savefig(str(pie_png), dpi=200)
pie_png = OUTPUT_DIR / "test_pie.png"
print("Saving to:", pie_png, "| type:", type(pie_png))
assert not isinstance(pie_png, str)
assert pie_png.parent.exists()
plt.show()

# ---- PDF ----
with PdfPages(pdf_path) as pdf:
    fig = plt.figure(figsize=(11,8.5)); plt.axis("off")
    title = "Role Strategy Report (2035) — Custom Weights"
    subtitle = f"Weights: demand={w_demand}, risk={w_risk}, salary={w_salary}"
    plt.text(0.5,0.6,title,ha="center",va="center",fontsize=22)
    plt.text(0.5,0.45,subtitle,ha="center",va="center",fontsize=12)
    pdf.savefig(fig); plt.close(fig)

    fig = plt.figure(figsize=(11,6))
    plt.bar(df2035_w["Role"], df2035_w["WeightedStrength"])
    plt.title("Weighted Strength by Role (2035)")
    plt.ylabel("Weighted Strength (0–100)")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    pdf.savefig(fig); plt.close(fig)

    fig = plt.figure(figsize=(8.5,8.5))
    labels = [textwrap.fill(r,18) for r in df2035_w["Role"]]
    plt.pie(df2035_w["WeightedStrength"], labels=labels, autopct="%1.1f%%", startangle=90)
    plt.title("Share of Weighted Strength by Role (2035)")
    plt.tight_layout()
    pdf.savefig(fig); plt.close(fig)

    fig = plt.figure(figsize=(11,8.5)); plt.axis("off")
    top = (df2035_w[["Role","WeightedStrength","Future Demand (%)","Automation Risk (%)","Avg Salary ($)"]].round(2))
    table = plt.table(cellText=top.values, colLabels=top.columns, loc="center", cellLoc="center")
    table.auto_set_font_size(False); table.set_fontsize(9); table.scale(1,1.3)
    plt.title("2035 Ranking (Weighted)")
    pdf.savefig(fig); plt.close(fig)

    for _, row in df2035_w.iterrows():
        fig = plt.figure(figsize=(11,8.5)); plt.axis("off")
        lines = [
            f"Role: {row['Role']}",
            f"Weighted Strength: {row['WeightedStrength']:.2f}  |  Predicted Strength: {row['PredictedStrengthScore']:.2f}",
            f"Future Demand: {row['Future Demand (%)']}%   |   Automation Risk: {row['Automation Risk (%)']}%",
            f"Avg Salary (2035): ${row['Avg Salary ($)']:,}   |   Production Level: {row['Production']}",
            f"Skills Count: {int(row['SkillsCount'])}   |   Tools Count: {int(row['ToolsCount'])}",
        ]
        y = 0.8
        for L in lines:
            plt.text(0.1, y, L, fontsize=14, va="center"); y -= 0.08
        plt.title("2035 Role Snapshot", loc="left")
        pdf.savefig(fig); plt.close(fig)

(excel_path, bar_png, pie_png, pdf_path)
