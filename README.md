# AI-Based Manufacturing Efficiency Classification (Sensor, Production and 6G Network Data)

Classifies every machine reading as High / Medium / Low efficiency, with a confidence score and reasons.

## Run
```
pip install -r requirements.txt
python train.py Thales_Group_Manufacturing.csv   # optional: retrain, rebuild charts
python -m streamlit run app.py
```
## Method
- 100,000 readings, 50 machines, one reading per minute (1 Jan to 10 Mar 2025); sorted by Date + Timestamp.
- Features: raw metrics, energy efficiency (units per kW), error-to-output and defect-to-output ratios, network reliability score (0-100), sensor deviation index.
- Models: Logistic Regression, Decision Tree (depth 4), Random Forest, Gradient Boosting; class-weighted; chronological 80/20 split and 5-fold forward-in-time cross-validation.
- Explainability: permutation importance by feature group, readable tree rules, per-reading reason codes.
- Finding: efficiency is determined by production speed and error rate; sensor, network and quality readings carry no measurable signal in this dataset.
