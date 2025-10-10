"""
End-to-end NPS Intelligence Pipeline.
Ingests raw NPS responses from BigQuery, scores them, extracts themes,
and writes results back to BigQuery + triggers Salesforce routing.
"""

from __future__ import annotations

import logging
from datetime import date
from pathlib import Path
from typing import Optional

import pandas as pd
import yaml

from src.data.preprocessor import NPSPreprocessor
from src.models.ensemble import DetectorEnsemble
from src.scoring.theme_extractor import extract_themes_batch

logger = logging.getLogger(__name__)


class NPSPipeline:

    def __init__(self, config_path: str | Path):
        with open(config_path) as f:
            self.cfg = yaml.safe_load(f)
        self.preprocessor = NPSPreprocessor(
            lemmatize=True,
            min_length=self.cfg["preprocessing"]["min_text_length"],
        )
        self.model: Optional[DetectorEnsemble] = None
        self._bq_client = None
        self._sf_client = None

    # ── BigQuery helpers ──────────────────────────────────────────────────────

    def _get_bq(self):
        if self._bq_client is None:
            from google.cloud import bigquery
            self._bq_client = bigquery.Client(project=self.cfg["bigquery"]["project_id"])
        return self._bq_client

    def load_raw(self, run_date: date) -> pd.DataFrame:
        bq = self._get_bq()
        dataset = self.cfg["bigquery"]["dataset"]
        table = self.cfg["bigquery"]["tables"]["raw_responses"]
        query = f"""
            SELECT
                response_id,
                customer_id,
                nps_score,
                verbatim,
                survey_channel,
                account_tenure_months,
                previous_contacts_30d,
                collected_at
            FROM `{dataset}.{table}`
            WHERE DATE(collected_at) = '{run_date}'
              AND verbatim IS NOT NULL
              AND LENGTH(TRIM(verbatim)) > {self.cfg['preprocessing']['min_text_length']}
        """
        logger.info("Loading raw NPS responses for %s …", run_date)
        df = bq.query(query).to_dataframe()
        logger.info("Loaded %d responses", len(df))
        return df

    def write_scored(self, df: pd.DataFrame) -> None:
        bq = self._get_bq()
        dataset = self.cfg["bigquery"]["dataset"]
        table = self.cfg["bigquery"]["tables"]["scored"]
        dest = f"{self.cfg['bigquery']['project_id']}.{dataset}.{table}"
        from google.cloud.bigquery import WriteDisposition, LoadJobConfig
        job_config = LoadJobConfig(write_disposition=WriteDisposition.WRITE_APPEND)
        bq.load_table_from_dataframe(df, dest, job_config=job_config).result()
        logger.info("Written %d scored rows to %s", len(df), dest)

    # ── Salesforce routing ───────────────────────────────────────────────────

    def _get_sf(self):
        if self._sf_client is None:
            from simple_salesforce import Salesforce
            import os
            self._sf_client = Salesforce(
                instance_url=os.environ["SF_INSTANCE_URL"],
                session_id=os.environ["SF_SESSION_ID"],
            )
        return self._sf_client

    def route_high_risk(self, df: pd.DataFrame) -> None:
        threshold = self.cfg["scoring"]["threshold_high_risk"]
        high_risk = df[df["detractor_proba"] >= threshold]
        if high_risk.empty:
            return
        sf = self._get_sf()
        queue_id = self.cfg["salesforce"]["routing"]["queue_id"]
        for _, row in high_risk.iterrows():
            sf.Case.create({
                "Subject": f"[NPS HIGH RISK] Customer {row['customer_id']}",
                "Description": row["verbatim"][:32000],
                "NPS_Score__c": row["nps_score"],
                "Primary_Theme__c": row.get("primary_theme", ""),
                "OwnerId": queue_id,
                "Priority": "High",
            })
        logger.info("Routed %d high-risk cases to Salesforce", len(high_risk))

    # ── Main run ─────────────────────────────────────────────────────────────

    def run(self, run_date: date, model_path: str | Path) -> pd.DataFrame:
        self.model = DetectorEnsemble.load(model_path)

        raw = self.load_raw(run_date)
        preprocessed = self.preprocessor.transform(raw)
        proba = self.model.predict_proba(preprocessed)[:, 1]
        threshold = self.cfg["scoring"]["threshold_detractor"]

        preprocessed["detractor_proba"] = proba
        preprocessed["is_detractor"] = (proba >= threshold).astype(int)
        preprocessed["scored_at"] = pd.Timestamp.utcnow()
        scored = extract_themes_batch(preprocessed)

        self.write_scored(scored)
        self.route_high_risk(scored)

        n_det = scored["is_detractor"].sum()
        logger.info(
            "Pipeline complete: %d/%d detectors flagged (%.1f%%)",
            n_det, len(scored), 100 * n_det / max(len(scored), 1),
        )
        return scored
