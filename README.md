# Student Success Early-Warning

DS-311 Data Mining semester project (Fall 2026), NUST. Group G03. Project P10.

We build an advisor decision-support tool that identifies first-year students at risk of dropping out, early enough to help. It combines association rules, student profiles (clustering) and prediction models, and ends in an interactive dashboard.

**Live app:** `<[Streamlit link](https://student-success-early-warning-9weiqkrwf3mr67rsvnpzus.streamlit.app/) >`

## Team

- Areeba Zahra (Team Lead): classification and tuning (notebooks 06 and 07)
- Qudsia Batool: clustering (notebook 05)
- Madeeha Noor: association rules (notebook 04) and the dashboard (`app.py`)

## Data

UCI "Predict Students' Dropout and Academic Success" (id 697): 4,424 students, 36 features, three outcomes (Dropout, Enrolled, Graduate). CC BY 4.0.

Realinho, V., Machado, J., Baptista, L., Martins, M. V. (2022). Predicting Student Dropout and Academic Success. *Data*, 7(11), 146. https://doi.org/10.3390/data7110146

## Repository

| Path | What it holds |
|---|---|
| `notebooks/01_data_loading` to `03_transformations` | Loading, data quality, exploration and transformations |
| `notebooks/04_association_rules` | Apriori rules of the form IF ... THEN Dropout |
| `notebooks/05_clustering` | K-means student profiles, Ward comparison, ten-seed stability |
| `notebooks/06_classification` | Decision Tree, Naive Bayes, Random Forest and SVM with stratified cross-validation |
| `notebooks/07_model_tuning` | Cross-validated tuning and overfitting control, learning curves |
| `notebooks/08_precompute_dashboard_cache` | Helper: creates `results/cache/` on Colab so the dashboard opens instantly |
| `app.py` | The Streamlit dashboard (seven pages) |
| `results/` | Result tables written by the notebooks |
| `results/cache/` | Saved results of the slow dashboard computations, so the app opens fast |
| `proposal/` | Project proposal |
| `.streamlit/config.toml` | Dashboard settings |
| `CONTRIBUTIONS.md` | Who did what |
| `requirements.txt` | Python packages |

## Run the dashboard

```
pip install -r requirements.txt
streamlit run app.py
```

The data is downloaded from UCI on the first run (or read from `data/students.csv` if that file exists).

The pages: Overview, At-risk students (ranked list with downloadable CSV), What-if analysis, Cohort profiles (with Ward comparison and stability checks), Dropout rules, Model results (default against tuned models and learning curves) and About. The dashboard follows the computer's light or dark mode.

### Making the app open instantly

Some computations are slow the first time (tuning the models, scoring the students, checking the clusters). Run this once and commit the new `results/cache/` folder:

```
python app.py --precompute
```

Delete `results/cache/` and run it again after changing the data or the models, otherwise old numbers are shown. If `results/tuned_cv_results.csv` and `results/learning_curves_tuned.csv` from notebook 07 exist, the dashboard uses them in place of its own quick tuning.

## Method in short

- One stratified 80/20 split (seed 42). All settings are chosen by cross-validation on the training students only; the test set is used once at the end.
- Feature Set B (admission data plus first-semester results) is used for prediction, because second-semester results arrive too late for an early warning.
- Macro-F1 is the main score, because the classes are unbalanced and Enrolled is the hardest to separate. The baseline of always predicting the biggest class scores 0.222.

## Limits

- Risk scores support an advisor's judgment and are never an automatic decision.
- Rules and profiles show association, not cause.
- The dataset comes from one Portuguese institution and may not transfer to other universities.

## AI assistance

An AI assistant was used for project planning, code review and some code and layout templates. The analysis, modelling choices and the results are the team's.
