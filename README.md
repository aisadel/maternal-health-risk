# Maternal Health Insights Dashboard

A Streamlit capstone starter for exploring maternal health records. The layout takes inspiration from the supplied university dashboard screenshot: a dark navy header/sidebar, orange accents, summary cards, filters, and grouped risk charts.

## Important: research scope and example data

The supplied title proposal and proposal-guidelines PDFs could not be read in this environment, so this starter is deliberately based on a general maternal-health risk-label dataset layout. It is not yet tailored to the exact title, objectives, location, population, or approved methods in those PDFs. Please align those details with your approved maternal research title and your adviser before presenting it as the project system.

The dashboard's built-in records are randomly generated synthetic examples. The included `sample_data.csv` has 1,000 data rows and 25 columns with no blank cells. They are not real people and the displayed patterns and model scores are not research findings. This is an educational prototype, not a diagnostic or clinical decision tool. Do not upload identifiable health information. Use only properly approved and de-identified research data, and have any care-related actions reviewed by qualified staff under local protocols.

## Included capstone modules

1. **Data Exploration** - dataset overview, summary statistics, numeric distributions, and missing-value counts.
2. **Data Mining Analysis** - Random Forest classifier, 75/25 held-out evaluation split, accuracy, confusion matrix, feature importance, and per-class metrics.
3. **Interactive Visualization** - risk and region filters, gestational-week slider, comparisons, scatter plot, and record drill-down.
4. **Interpretation and Insights** - plain-language descriptions of observed dataset patterns with group-size context.
5. **Decision Support** - research-review priority indicators and suggested follow-up for adviser/qualified staff review. No diagnosis or treatment recommendations.
6. **Reporting** - downloadable filtered CSV and HTML summary report.

## Run on Windows

1. Install Python 3.10 or newer.
2. Extract this ZIP to a folder.
3. Open PowerShell in the extracted `maternal_dashboard` folder.
4. Run:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
streamlit run app.py
```

If PowerShell blocks environment activation, use Command Prompt and run `.venv\Scripts\activate.bat`, then continue with the install and run commands.

## Use a dataset

Select a CSV in the sidebar. For the model demonstration, include these columns:

`Age`, `SystolicBP`, `DiastolicBP`, `BS`, `BodyTemp`, `HeartRate`, `RiskLevel`

The dashboard also uses `GestationalWeek` and `Region` for some charts and filters. Those two fields are optional. Column names are case-insensitive; spaces in the required names can be omitted.

Use the supplied `sample_data.csv` only to learn the interface. Its rows are synthetic. For your study, map fields and labels to the approved study protocol and document data cleaning, consent/ethics approval where applicable, and model limitations.

## Suggested project workflow

- Confirm the final maternal title, study objectives, target population, approved dataset, and target label with the adviser.
- Replace the synthetic example with the approved, de-identified study dataset.
- Document cleaning, missing-value handling, class balance, train/test method, and evaluation measures in the proposal and final paper.
- Review any proposed intervention or management action with qualified maternal-health staff. Treat the dashboard as research support only.
- Store source changes in GitHub. Deploy only to an institution-approved platform after reviewing privacy rules for the data.

## Technology

Python, Pandas, Scikit-learn, Streamlit, Plotly. No database is required for this CSV-based starter. If the approved system needs MySQL or PostgreSQL, add it only after the data and access rules are confirmed.
