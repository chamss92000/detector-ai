-- NPS Intelligence Platform — BigQuery Schema
-- Dataset: nps_intelligence

CREATE TABLE IF NOT EXISTS nps_intelligence.nps_raw_responses (
    response_id           STRING    NOT NULL,
    customer_id           STRING    NOT NULL,
    nps_score             INT64,                    -- 0-10
    verbatim              STRING,
    survey_channel        STRING,                   -- email | sms | web | ivr
    account_tenure_months INT64,
    previous_contacts_30d INT64,
    collected_at          TIMESTAMP NOT NULL
)
PARTITION BY DATE(collected_at)
CLUSTER BY survey_channel, nps_score
OPTIONS (
    partition_expiration_days = 730,
    description = "Raw NPS survey responses, one row per submitted response"
);


CREATE TABLE IF NOT EXISTS nps_intelligence.nps_scored_v2 (
    response_id           STRING    NOT NULL,
    customer_id           STRING    NOT NULL,
    nps_score             INT64,
    verbatim              STRING,
    verbatim_clean        STRING,
    verbatim_length       INT64,
    word_count            INT64,
    detractor_proba       FLOAT64,
    is_detractor          INT64,                    -- 0 | 1
    primary_theme         STRING,
    n_themes_detected     INT64,
    theme_network         FLOAT64,
    theme_billing         FLOAT64,
    theme_support         FLOAT64,
    theme_digital         FLOAT64,
    theme_offer           FLOAT64,
    theme_delivery        FLOAT64,
    theme_loyalty         FLOAT64,
    theme_churn_signal    FLOAT64,
    scored_at             TIMESTAMP NOT NULL,
    model_version         STRING
)
PARTITION BY DATE(scored_at)
CLUSTER BY is_detractor, primary_theme
OPTIONS (
    description = "Scored and themed NPS responses — source for Power BI dashboard"
);


CREATE TABLE IF NOT EXISTS nps_intelligence.nps_kpi_daily (
    kpi_date              DATE      NOT NULL,
    total_responses       INT64,
    total_detractors      INT64,
    detractor_rate        FLOAT64,
    high_risk_count       INT64,
    avg_nps_score         FLOAT64,
    top_theme             STRING,
    theme_network_rate    FLOAT64,
    theme_billing_rate    FLOAT64,
    theme_support_rate    FLOAT64,
    theme_churn_rate      FLOAT64,
    model_version         STRING,
    computed_at           TIMESTAMP
)
PARTITION BY kpi_date
OPTIONS (
    description = "Daily KPI aggregates for Power BI DirectQuery"
);
