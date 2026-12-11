# Media Data Engineering and MLOps Pipeline

Local PySpark prototype using synthetic TV and OTT records. Generates up to one million records, validates and deduplicates data, aggregates with Spark SQL, trains linear regression with an 80/20 split, evaluates RMSE and writes temporary Parquet and model artifacts.

## Run locally
Install Java 17 and Python 3.11.
```sh
pip install -r requirements.txt
pytest -q
streamlit run app.py
```
Dashboard includes dataset size selection, platform summaries, RMSE, processing time and CSV export.

## Limitations
Local two-thread Spark, not a cloud cluster. Synthetic clean inputs do not exercise all validation failures. Artifacts are temporary; no persistent registry or drift monitoring. CI tests smaller datasets; million-row performance is not yet benchmarked. Hosting requires Java and sufficient memory.
