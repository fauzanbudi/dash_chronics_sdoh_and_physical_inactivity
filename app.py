from __future__ import annotations

import json
import os
import importlib
import subprocess
import sys
import warnings
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable


def ensure_runtime_dependencies() -> None:
    required_packages = {
        "dash": "dash",
        "dash_bootstrap_components": "dash-bootstrap-components",
        "statsmodels": "statsmodels",
        "sklearn": "scikit-learn",
        "plotly": "plotly",
        "db_dtypes": "db-dtypes",
        "google.genai": "google-genai",
        "xgboost": "xgboost",
        "google.cloud.bigquery": "google-cloud-bigquery",
        "google.cloud.bigquery_storage": "google-cloud-bigquery-storage",
    }

    missing_packages: list[str] = []
    for module_name, package_name in required_packages.items():
        try:
            importlib.import_module(module_name)
        except Exception:
            missing_packages.append(package_name)

    if missing_packages:
        subprocess.check_call(
            [
                sys.executable,
                "-m",
                "pip",
                "install",
                "--quiet",
                *missing_packages,
            ]
        )


ensure_runtime_dependencies()
from dotenv import load_dotenv


def _load_environment_files() -> None:
    project_env = Path(__file__).resolve().with_name(".env")
    load_dotenv(dotenv_path=project_env, override=False)


_load_environment_files()

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from dash import Dash, Input, Output, State, dcc, html
from dash.exceptions import PreventUpdate
import dash_bootstrap_components as dbc
import statsmodels.api as sm
import statsmodels.formula.api as smf
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.metrics import confusion_matrix, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from google.cloud import bigquery
from google.cloud.bigquery_storage import BigQueryReadClient

try:
    from xgboost import XGBClassifier
    XGBOOST_AVAILABLE = True
except Exception:
    XGBClassifier = None
    XGBOOST_AVAILABLE = False

try:
    from google import genai
    from google.genai import types as genai_types
    GEMINI_AVAILABLE = True
except Exception:
    genai = None
    genai_types = None
    GEMINI_AVAILABLE = False


SEED = 42
ANALYTICAL_THRESHOLD = 100
TEST_SIZE = 0.20
DEFAULT_ROWS = 2400
BRFSS_REFUSAL_CODES = {7, 9, 77, 99, 777, 999, 7777, 9999}

CHRONIC_DISEASE_MAP = {
    "Diabetes": {"brfss": "DIABETE4", "alias": "has_diabetes", "clean": "has_diabetes"},
    "Heart Disease": {"brfss": "CVDCRHD4", "alias": "has_heart_disease", "clean": "has_heart_disease"},
    "Kidney Disease": {"brfss": "CHCKDNY2", "alias": "has_kidney_disease", "clean": "has_kidney_disease"},
}

DIEASE_LIST = list(CHRONIC_DISEASE_MAP.keys())
SEX_MAP = {1: "Male", 2: "Female"}
INCOME_MAP = {
    1: "< $15k",
    2: "$15k-$25k",
    3: "$25k-$35k",
    4: "$35k-$50k",
    5: ">= $50k",
}
BMI_MAP = {
    1: "Underweight",
    2: "Normal",
    3: "Overweight",
    4: "Obese",
}

BIAS_ATTRIBUTE_OPTIONS = {
    "sex": {"label": "Sex", "groups": list(SEX_MAP.values())},
    "income_group": {"label": "Income Group", "groups": list(INCOME_MAP.values())},
    "bmi_group": {"label": "BMI Classification", "groups": list(BMI_MAP.values())},
}

SDOH_VARIABLES = {
    "is_lonely": {"label": "Loneliness (is_lonely)"},
    "is_life_disatisfied": {"label": "Life dissatisfaction (is_life_disatisfied)"},
    "is_emotional_unsupported": {"label": "Emotional support lacking (is_emotional_unsupported)"},
    "is_foodstamp": {"label": "Food stamp receipt (is_foodstamp)"},
    "is_food_insecure": {"label": "Food insecurity (is_food_insecure)"},
    "is_bills_insecure": {"label": "Bills insecurity (is_bills_insecure)"},
    "is_util_threatened": {"label": "Utilities threatened (is_util_threatened)"},
    "is_neighborhood_unsafe": {"label": "Neighborhood unsafe (is_neighborhood_unsafe)"},
    "is_transportation_insecured": {"label": "Transportation insecure (is_transportation_insecured)"},
    "is_employment_insecure": {"label": "Employment insecure (is_employment_insecure)"},
}


def sigmoid(value: np.ndarray | float) -> np.ndarray | float:
    return 1.0 / (1.0 + np.exp(-value))


def coerce_refusal(series: pd.Series) -> pd.Series:
    return series.where(~series.isin(BRFSS_REFUSAL_CODES), np.nan)


def clean_binary_indicator(series: pd.Series) -> pd.Series:
    cleaned = coerce_refusal(series.astype("float"))
    cleaned = cleaned.replace({1.0: 1, 2.0: 0})
    return cleaned.astype("float")


# Data source: Google BigQuery (with lazy loading and credential handling).


BIGQUERY_TABLE = os.getenv("BIGQUERY_TABLE", "physionet-data-486705.fauzan_staging.LLCP2024")
BIGQUERY_QUERY = os.getenv(
    "BIGQUERY_QUERY",
    "SELECT "
    "SEXVAR, _INCOMG1, _BMI5CAT, _TOTINDA, "
    "DIABETE4, CVDCRHD4, CHCKDNY2, "
    "SDLONELY, LSATISFY, EMTSUPRT, "
    "FOODSTMP, SDHFOOD1, SDHBILLS, SDHUTILS, HOWSAFE1, SDHTRNSP, SDHEMPLY "
    f"FROM `{BIGQUERY_TABLE}`",
)
BIGQUERY_USE_STORAGE_API = os.getenv("BIGQUERY_USE_STORAGE_API", "").strip().lower() in {"1", "true", "yes", "on"}

_MASTER_DATA: pd.DataFrame | None = None
_MASTER_DATA_ERROR: str | None = None


def _bigquery_auth_hint() -> str:
    return (
        "BigQuery authentication is not configured. Set one of the following before launching the app:\n\n"
        "1. GOOGLE_APPLICATION_CREDENTIALS=/path/to/service-account.json\n"
        "2. BIGQUERY_CREDENTIALS_FILE=/path/to/service-account.json\n"
        "3. BIGQUERY_CREDENTIALS_JSON with the full service-account JSON contents\n\n"
        "If you are using a Google Cloud user account instead of a service account, run:\n"
        "gcloud auth application-default login\n\n"
        "Because load_dotenv() runs at startup, these variables can live in a local .env file."
    )


def _resolve_bigquery_credentials() -> tuple[Any | None, str | None, str | None]:
    def _default_credentials(scopes: list[str]) -> tuple[Any | None, str | None, str | None]:
        try:
            import google.auth

            credentials, project_id = google.auth.default(scopes=scopes)
            return credentials, project_id, None
        except Exception as exc:
            return None, None, str(exc)

    credential_file = os.getenv("BIGQUERY_CREDENTIALS_FILE") or os.getenv("GOOGLE_APPLICATION_CREDENTIALS")
    credential_json = os.getenv("BIGQUERY_CREDENTIALS_JSON")
    default_scopes = ["https://www.googleapis.com/auth/cloud-platform"]

    if credential_json:
        try:
            service_account_info = json.loads(credential_json)
            from google.oauth2 import service_account

            credentials = service_account.Credentials.from_service_account_info(
                service_account_info,
                scopes=default_scopes,
            )
            return credentials, service_account_info.get("project_id"), None
        except Exception as exc:
            return None, None, f"Failed to parse BIGQUERY_CREDENTIALS_JSON: {exc}"

    if credential_file:
        credential_path = Path(credential_file).expanduser()
        try:
            from google.oauth2 import service_account

            credentials = service_account.Credentials.from_service_account_file(
                credential_path,
                scopes=default_scopes,
            )
            return credentials, None, None
        except Exception as exc:
            file_error = f"Failed to read BigQuery credential file '{credential_file}': {exc}"
            credentials, project_id, adc_error = _default_credentials(default_scopes)
            if credentials is not None:
                return credentials, project_id, None
            return None, None, f"{file_error}. Also failed default credentials lookup: {adc_error}"

    return _default_credentials(default_scopes)


def _recode_dataframe(raw: pd.DataFrame) -> pd.DataFrame:
    """Apply the recoding pipeline to a raw BRFSS DataFrame."""
    df = raw.copy()

    # Normalize variable names so downstream recoding matches expectations
    rename_map: dict[str, str] = {}
    if "_TOTINDA" in df.columns:
        rename_map["_TOTINDA"] = "PHYSINACT"
    if "SEXVAR" in df.columns:
        rename_map["SEXVAR"] = "SEX"
    if "_INCOMG1" in df.columns:
        rename_map["_INCOMG1"] = "INCOME2"
    if "_BMI5CAT" in df.columns:
        rename_map["_BMI5CAT"] = "BMI5CAT"
    if rename_map:
        df = df.rename(columns=rename_map)

    # Align column names and recoding with code.R pipeline (use .get to tolerate missing vars)
    df["sex"] = df.get("SEX", pd.Series([np.nan] * len(df))).map(SEX_MAP)
    df["income_group"] = df.get("INCOME2", pd.Series([np.nan] * len(df))).map(INCOME_MAP)
    df["bmi_group"] = df.get("BMI5CAT", pd.Series([np.nan] * len(df))).map(BMI_MAP)

    # Chronic disease flags (use .get to avoid KeyError when a variable is absent)
    for display_name, meta in CHRONIC_DISEASE_MAP.items():
        brfss_col = meta.get("brfss")
        df[meta["clean"]] = clean_binary_indicator(df.get(brfss_col, pd.Series([np.nan] * len(df))))

    # Physical inactivity: mirror code.R mapping (1 -> Inactive, 2 -> Active)
    df["is_physical_inactive"] = clean_binary_indicator(df["PHYSINACT"])

    # Map SDOH and security variables to the final names used in code.R
    df["is_lonely"] = clean_binary_indicator(df.get("SDLONELY", pd.Series([np.nan] * len(df))))
    df["is_life_disatisfied"] = clean_binary_indicator(df.get("LSATISFY", pd.Series([np.nan] * len(df))))
    df["is_emotional_unsupported"] = clean_binary_indicator(df.get("EMTSUPRT", pd.Series([np.nan] * len(df))))
    df["is_foodstamp"] = clean_binary_indicator(df.get("FOODSTMP", pd.Series([np.nan] * len(df))))
    df["is_food_insecure"] = clean_binary_indicator(df.get("SDHFOOD1", pd.Series([np.nan] * len(df))))
    df["is_bills_insecure"] = clean_binary_indicator(df.get("SDHBILLS", pd.Series([np.nan] * len(df))))
    df["is_util_threatened"] = clean_binary_indicator(df.get("SDHUTILS", pd.Series([np.nan] * len(df))))
    df["is_neighborhood_unsafe"] = clean_binary_indicator(df.get("HOWSAFE1", pd.Series([np.nan] * len(df))))
    df["is_transportation_insecured"] = clean_binary_indicator(df.get("SDHTRNSP", pd.Series([np.nan] * len(df))))
    df["is_employment_insecure"] = clean_binary_indicator(df.get("SDHEMPLY", pd.Series([np.nan] * len(df))))

    return df


def load_master_data() -> tuple[pd.DataFrame, str | None]:
    """Lazy-load the master dataset from BigQuery, returning (dataframe, error_message)."""
    global _MASTER_DATA, _MASTER_DATA_ERROR
    if _MASTER_DATA is not None:
        return _MASTER_DATA, _MASTER_DATA_ERROR
    if _MASTER_DATA_ERROR is not None:
        return _MASTER_DATA, _MASTER_DATA_ERROR

    try:
        credentials, project_id, auth_error = _resolve_bigquery_credentials()
        if credentials is None:
            raise RuntimeError(auth_error or _bigquery_auth_hint())

        client_kwargs: dict[str, Any] = {"credentials": credentials}
        if project_id:
            client_kwargs["project"] = project_id

        client = bigquery.Client(**client_kwargs)
        query_job = client.query(BIGQUERY_QUERY)
        query_result = query_job.result()
        if BIGQUERY_USE_STORAGE_API:
            raw = query_result.to_dataframe(create_bqstorage_client=True)
        else:
            raw = query_result.to_dataframe()
        _MASTER_DATA = _recode_dataframe(raw)
        _MASTER_DATA_ERROR = None
    except Exception as exc:
        msg = str(exc)
        if "DefaultCredentialsError" in msg or "Could not automatically determine credentials" in msg or "No credentials" in msg or "BigQuery authentication is not configured" in msg:
            _MASTER_DATA_ERROR = _bigquery_auth_hint()
        else:
            _MASTER_DATA_ERROR = f"Failed to load data from BigQuery query '{BIGQUERY_QUERY}': {msg}"

        _MASTER_DATA = pd.DataFrame()
        return _MASTER_DATA, _MASTER_DATA_ERROR

    return _MASTER_DATA, _MASTER_DATA_ERROR


MASTER_DATA: pd.DataFrame = pd.DataFrame()
MASTER_DATA_ERROR: str | None = None


def make_one_hot_encoder() -> OneHotEncoder:
    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:
        return OneHotEncoder(handle_unknown="ignore", sparse=False)


def selected_text(values: Iterable[str] | None) -> str:
    values = list(values or [])
    return ", ".join(values) if values else "All"


def html_table_from_frame(df: pd.DataFrame, striped: bool = True, bordered: bool = True, hover: bool = True) -> dbc.Table:
    if df.empty:
        df = pd.DataFrame({"Status": ["No rows available"]})
    return dbc.Table.from_dataframe(
        df,
        striped=striped,
        bordered=bordered,
        hover=hover,
        size="sm",
        responsive=True,
        className="align-middle mb-0",
    )


def resolve_chronic_column(disease_name: str) -> str:
    meta = CHRONIC_DISEASE_MAP[disease_name]
    return meta["clean"]


def reactive_cohort_slice(
    data: pd.DataFrame,
    disease_name: str,
    sex_values: list[str] | None,
    income_values: list[str] | None,
    bmi_values: list[str] | None,
) -> tuple[pd.DataFrame, str | None]:
    work = data.copy()
    disease_column = resolve_chronic_column(disease_name)
    work = work.loc[work[disease_column] == 1].copy()

    if sex_values:
        work = work.loc[work["sex"].isin(sex_values)].copy()
    if income_values:
        work = work.loc[work["income_group"].isin(income_values)].copy()
    if bmi_values:
        work = work.loc[work["bmi_group"].isin(bmi_values)].copy()

    work = work.dropna(subset=["is_physical_inactive"])

    warning = None
    if len(work) < ANALYTICAL_THRESHOLD:
        warning = (
            f"Cohort size is {len(work)} after filtering for {disease_name}. "
            f"This is below the analytical threshold of {ANALYTICAL_THRESHOLD}, so inference may be unstable."
        )
    return work, warning


def build_modeling_frame(
    cohort: pd.DataFrame,
    selected_sdoh: list[str],
) -> tuple[pd.DataFrame, list[str], str]:
    predictors = list(dict.fromkeys(selected_sdoh))

    for demographic in ["sex", "income_group", "bmi_group"]:
        if cohort[demographic].nunique(dropna=True) > 1:
            predictors.append(demographic)

    predictors = [column for column in predictors if column in cohort.columns]
    predictors = [column for column in predictors if cohort[column].nunique(dropna=True) > 1]

    if not predictors:
        raise ValueError("Select at least one SDOH variable that varies in the active cohort.")

    model_df = cohort[predictors + ["is_physical_inactive"]].copy()
    model_df = model_df.dropna(subset=predictors + ["is_physical_inactive"])
    model_df["is_physical_inactive"] = model_df["is_physical_inactive"].astype(int)

    if model_df["is_physical_inactive"].nunique() < 2:
        raise ValueError("The cleaned outcome has only one class in the active cohort.")

    formula_terms = []
    for column in predictors:
        if pd.api.types.is_numeric_dtype(model_df[column]) and model_df[column].nunique(dropna=True) <= 2:
            formula_terms.append(column)
        else:
            formula_terms.append(f"C({column})")

    formula = "is_physical_inactive ~ " + " + ".join(formula_terms)
    return model_df, predictors, formula


def train_test_split_frame(model_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    return train_test_split(
        model_df,
        test_size=TEST_SIZE,
        random_state=SEED,
        stratify=model_df["is_physical_inactive"],
    )


def compute_metrics(y_true: np.ndarray, y_score: np.ndarray) -> dict[str, float]:
    y_pred = (y_score >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    sensitivity = tp / (tp + fn) if (tp + fn) else np.nan
    specificity = tn / (tn + fp) if (tn + fp) else np.nan
    try:
        roc_auc = roc_auc_score(y_true, y_score)
    except Exception:
        roc_auc = np.nan
    return {
        "roc_auc": float(roc_auc),
        "sensitivity": float(sensitivity),
        "specificity": float(specificity),
    }


def aggregate_feature_importance(feature_names: list[str], importances: np.ndarray) -> pd.DataFrame:
    grouped = defaultdict(float)
    for name, importance in zip(feature_names, importances):
        cleaned = name.split("__", 1)[-1]
        base_name = cleaned
        if "_" in cleaned:
            prefix = cleaned.split("_", 1)[0]
            if prefix in SDOH_VARIABLES or prefix in {"sex", "income_group", "bmi_group"}:
                base_name = prefix
        grouped[base_name] += float(importance)

    result = pd.DataFrame(
        {"feature": list(grouped.keys()), "importance": list(grouped.values())}
    ).sort_values("importance", ascending=False)
    return result


def logistic_model(cohort: pd.DataFrame, formula: str) -> dict[str, Any]:
    train_df, test_df = train_test_split_frame(cohort)
    model = smf.logit(formula=formula, data=train_df).fit(disp=False, maxiter=250)
    y_score = model.predict(test_df)
    metrics = compute_metrics(test_df["is_physical_inactive"].to_numpy(), y_score.to_numpy())

    params = model.params.drop(labels=["Intercept"], errors="ignore")
    conf = model.conf_int().drop(index=["Intercept"], errors="ignore")
    or_df = pd.DataFrame(
        {
            "term": params.index,
            "odds_ratio": np.exp(params.values),
            "ci_low": np.exp(conf[0].values),
            "ci_high": np.exp(conf[1].values),
        }
    ).sort_values("odds_ratio", ascending=False)

    return {
        "model_name": "Logistic Regression",
        "estimator": model,
        "metrics": metrics,
        "feature_table": or_df,
        "train_n": int(len(train_df)),
        "test_n": int(len(test_df)),
        "test_df": test_df.reset_index(drop=True),
        "y_score": y_score.to_numpy(),
    }


def tree_model(cohort: pd.DataFrame, selected_features: list[str], model_name: str) -> dict[str, Any]:
    train_df, test_df = train_test_split_frame(cohort)
    X_train = train_df[selected_features].copy()
    X_test = test_df[selected_features].copy()
    y_train = train_df["is_physical_inactive"].to_numpy()
    y_test = test_df["is_physical_inactive"].to_numpy()

    numeric_features = [column for column in selected_features if pd.api.types.is_numeric_dtype(cohort[column])]
    categorical_features = [column for column in selected_features if column not in numeric_features]

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]), numeric_features),
            ("cat", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")), ("encoder", make_one_hot_encoder())]), categorical_features),
        ],
        remainder="drop",
        verbose_feature_names_out=True,
    )

    if model_name == "Random Forest":
        estimator = RandomForestClassifier(
            n_estimators=300,
            random_state=SEED,
            n_jobs=-1,
            min_samples_leaf=3,
        )
    elif model_name == "XGBoost" and XGBOOST_AVAILABLE:
        estimator = XGBClassifier(
            objective="binary:logistic",
            eval_metric="logloss",
            n_estimators=250,
            learning_rate=0.05,
            max_depth=4,
            subsample=0.9,
            colsample_bytree=0.9,
            random_state=SEED,
            n_jobs=1,
        )
    else:
        # Lightweight fallback keeps the dashboard runnable even when xgboost is unavailable.
        estimator = GradientBoostingClassifier(random_state=SEED)

    pipeline = Pipeline([("preprocess", preprocessor), ("model", estimator)])
    pipeline.fit(X_train, y_train)
    y_score = pipeline.predict_proba(X_test)[:, 1]
    metrics = compute_metrics(y_test, y_score)

    fitted_preprocessor = pipeline.named_steps["preprocess"]
    fitted_model = pipeline.named_steps["model"]
    feature_names = list(fitted_preprocessor.get_feature_names_out())
    importances = getattr(fitted_model, "feature_importances_", None)
    if importances is None:
        importances = np.zeros(len(feature_names), dtype=float)
    importance_df = aggregate_feature_importance(feature_names, np.asarray(importances, dtype=float))

    return {
        "model_name": model_name,
        "estimator": pipeline,
        "metrics": metrics,
        "feature_table": importance_df,
        "train_n": int(len(train_df)),
        "test_n": int(len(test_df)),
        "used_fallback": model_name == "XGBoost" and not XGBOOST_AVAILABLE,
        "test_df": test_df.reset_index(drop=True),
        "y_score": np.asarray(y_score, dtype=float),
    }


def neural_network_model(cohort: pd.DataFrame, selected_features: list[str]) -> dict[str, Any]:
    train_df, test_df = train_test_split_frame(cohort)
    X_train = train_df[selected_features].copy()
    X_test = test_df[selected_features].copy()
    y_train = train_df["is_physical_inactive"].to_numpy()
    y_test = test_df["is_physical_inactive"].to_numpy()

    numeric_features = [column for column in selected_features if pd.api.types.is_numeric_dtype(cohort[column])]
    categorical_features = [column for column in selected_features if column not in numeric_features]

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]), numeric_features),
            ("cat", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")), ("encoder", make_one_hot_encoder())]), categorical_features),
        ],
        remainder="drop",
        verbose_feature_names_out=True,
    )

    pipeline = Pipeline(
        [
            ("preprocess", preprocessor),
            (
                "model",
                MLPClassifier(
                    hidden_layer_sizes=(64, 32),
                    activation="relu",
                    solver="adam",
                    alpha=0.001,
                    max_iter=500,
                    random_state=SEED,
                    early_stopping=False,
                ),
            ),
        ]
    )

    pipeline.fit(X_train, y_train)
    y_score = pipeline.predict_proba(X_test)[:, 1]
    metrics = compute_metrics(y_test, y_score)

    perm = permutation_importance(
        pipeline,
        X_test,
        y_test,
        n_repeats=20,
        random_state=SEED,
        scoring="roc_auc",
    )
    importance_df = pd.DataFrame(
        {
            "feature": selected_features,
            "importance": perm.importances_mean,
        }
    ).sort_values("importance", ascending=False)

    return {
        "model_name": "Neural Network",
        "estimator": pipeline,
        "metrics": metrics,
        "feature_table": importance_df,
        "train_n": int(len(train_df)),
        "test_n": int(len(test_df)),
        "test_df": test_df.reset_index(drop=True),
        "y_score": np.asarray(y_score, dtype=float),
    }


def feature_plot_from_table(feature_table: pd.DataFrame, model_name: str) -> go.Figure:
    plot_df = feature_table.head(10).iloc[::-1].copy()
    fig = go.Figure()
    if model_name == "Logistic Regression":
        fig.add_trace(
            go.Scatter(
                x=plot_df["odds_ratio"],
                y=plot_df["term"],
                mode="markers",
                marker=dict(size=11, color="#1f6feb"),
                error_x=dict(
                    type="data",
                    symmetric=False,
                    array=plot_df["ci_high"] - plot_df["odds_ratio"],
                    arrayminus=plot_df["odds_ratio"] - plot_df["ci_low"],
                    thickness=1.4,
                    width=0,
                    color="#334155",
                ),
                hovertemplate="%{y}<br>OR=%{x:.2f}<extra></extra>",
            )
        )
        fig.add_vline(x=1.0, line_dash="dash", line_color="#64748b")
        fig.update_xaxes(type="log", title="Odds Ratio")
        fig.update_layout(
            title="Forest Plot of Odds Ratios",
            yaxis_title="Predictor",
        )
    else:
        fig.add_trace(
            go.Bar(
                x=plot_df["importance"],
                y=plot_df["feature"],
                orientation="h",
                marker_color="#0f766e",
                hovertemplate="%{y}<br>Importance=%{x:.4f}<extra></extra>",
            )
        )
        title = (
            "Global Gini Feature Importance"
            if model_name in {"Random Forest", "XGBoost"}
            else "Permutation Feature Importance"
        )
        fig.update_layout(title=title, xaxis_title="Importance", yaxis_title="Feature")

    fig.update_layout(
        template="plotly_white",
        margin=dict(l=10, r=10, t=60, b=10),
        height=460,
        font=dict(size=14, family='"Aptos", "Segoe UI", sans-serif'),
    )
    return fig


def leaderboard_frame(results: dict[str, dict[str, Any]]) -> pd.DataFrame:
    rows = []
    for model_name in ["Logistic Regression", "Random Forest", "XGBoost", "Neural Network"]:
        result = results.get(model_name)
        if result is None:
            rows.append(
                {
                    "Model": model_name,
                    "ROC-AUC": np.nan,
                    "Sensitivity": np.nan,
                    "Specificity": np.nan,
                    "Sample Size": np.nan,
                    "Status": "Not run",
                }
            )
            continue
        metrics = result["metrics"]
        status = "Fallback" if result.get("used_fallback") else "Active"
        rows.append(
            {
                "Model": model_name,
                "ROC-AUC": metrics["roc_auc"],
                "Sensitivity": metrics["sensitivity"],
                "Specificity": metrics["specificity"],
                "Sample Size": result["train_n"] + result["test_n"],
                "Status": status,
            }
        )
    frame = pd.DataFrame(rows)
    frame["ROC-AUC"] = frame["ROC-AUC"].round(3)
    frame["Sensitivity"] = frame["Sensitivity"].round(3)
    frame["Specificity"] = frame["Specificity"].round(3)
    return frame


def build_fairness_audit(
    test_df: pd.DataFrame,
    y_score: np.ndarray,
    attribute: str,
) -> tuple[html.Div, go.Figure, html.Div, pd.DataFrame, float, float]:
    attribute_meta = BIAS_ATTRIBUTE_OPTIONS.get(attribute)
    if attribute_meta is None:
        blank_fig = go.Figure().update_layout(
            template="plotly_white",
            height=380,
            annotations=[
                dict(
                    text="Fairness audit unavailable for the selected attribute.",
                    showarrow=False,
                    font=dict(size=16),
                )
            ],
        )
        return html.Div(), blank_fig, html.Div(dbc.Alert("Fairness audit could not be computed.", color="warning", dismissable=False)), pd.DataFrame(), np.nan, np.nan

    if test_df.empty or y_score.size == 0:
        blank_fig = go.Figure().update_layout(
            template="plotly_white",
            height=380,
            annotations=[
                dict(
                    text="Fairness audit unavailable because the active model has no held-out predictions.",
                    showarrow=False,
                    font=dict(size=16),
                )
            ],
        )
        return html.Div(), blank_fig, html.Div(dbc.Alert("Fairness audit could not be computed for the current model output.", color="warning", dismissable=False)), pd.DataFrame(), np.nan, np.nan

    if attribute not in test_df.columns:
        blank_fig = go.Figure().update_layout(
            template="plotly_white",
            height=380,
            annotations=[
                dict(
                    text=f"{attribute_meta['label']} is not available in the held-out test frame.",
                    showarrow=False,
                    font=dict(size=16),
                )
            ],
        )
        return html.Div(), blank_fig, html.Div(dbc.Alert(f"{attribute_meta['label']} is not available for fairness testing in this cohort.", color="warning", dismissable=False)), pd.DataFrame(), np.nan, np.nan

    audit_df = test_df[[attribute, "is_physical_inactive"]].copy()
    audit_df["y_score"] = np.asarray(y_score, dtype=float).ravel()
    audit_df["y_pred"] = (audit_df["y_score"] >= 0.5).astype(int)

    summary_rows: list[dict[str, Any]] = []
    for subgroup in attribute_meta["groups"]:
        subgroup_df = audit_df.loc[audit_df[attribute] == subgroup].copy()
        subgroup_n = int(len(subgroup_df))
        subgroup_y_true = subgroup_df["is_physical_inactive"].astype(int).to_numpy()
        subgroup_y_pred = subgroup_df["y_pred"].to_numpy()
        subgroup_y_score = subgroup_df["y_score"].to_numpy()

        selection_rate = float(np.mean(subgroup_y_pred)) if subgroup_n else np.nan
        sensitivity = np.nan
        specificity = np.nan
        precision = np.nan
        roc_auc = np.nan
        note_parts: list[str] = []

        if subgroup_n == 0:
            note_parts.append("No test observations")
        else:
            tn, fp, fn, tp = confusion_matrix(subgroup_y_true, subgroup_y_pred, labels=[0, 1]).ravel()
            sensitivity = tp / (tp + fn) if (tp + fn) else np.nan
            specificity = tn / (tn + fp) if (tn + fp) else np.nan
            precision = tp / (tp + fp) if (tp + fp) else np.nan
            try:
                roc_auc = roc_auc_score(subgroup_y_true, subgroup_y_score)
            except Exception:
                roc_auc = np.nan
            if subgroup_n < 10:
                note_parts.append("Small subgroup (N < 10)")
            if np.unique(subgroup_y_true).size < 2:
                note_parts.append("Single-class target")

        summary_rows.append(
            {
                "Subgroup": subgroup,
                "N": subgroup_n,
                "Selection Rate": selection_rate,
                "Sensitivity": sensitivity,
                "Specificity": specificity,
                "Precision": precision,
                "ROC-AUC": roc_auc,
                "Note": "; ".join(note_parts),
            }
        )

    summary_df = pd.DataFrame(summary_rows)
    valid_selection = summary_df["Selection Rate"].replace([np.inf, -np.inf], np.nan).dropna()
    valid_sensitivity = summary_df["Sensitivity"].replace([np.inf, -np.inf], np.nan).dropna()

    if valid_selection.empty or float(valid_selection.max()) <= 0:
        disparate_impact = np.nan
    else:
        disparate_impact = float(valid_selection.min() / valid_selection.max())

    sensitivity_gap = float(valid_sensitivity.max() - valid_sensitivity.min()) if not valid_sensitivity.empty else np.nan

    metric_pills = html.Div(
        [
            html.Span(
                f"Disparate Impact Ratio: {disparate_impact:.3f}" if pd.notna(disparate_impact) else "Disparate Impact Ratio: N/A",
                className="metric-pill",
            ),
            html.Span(
                f"Sensitivity Gap: {sensitivity_gap:.3f}" if pd.notna(sensitivity_gap) else "Sensitivity Gap: N/A",
                className="metric-pill",
            ),
        ],
        className="mb-2",
    )

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=summary_df["Subgroup"],
            y=summary_df["Sensitivity"],
            name="Sensitivity (TPR)",
            marker_color="#0f766e",
            hovertemplate="%{x}<br>Sensitivity=%{y:.3f}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Bar(
            x=summary_df["Subgroup"],
            y=summary_df["Selection Rate"],
            name="Selection Rate",
            marker_color="#1f6feb",
            hovertemplate="%{x}<br>Selection Rate=%{y:.3f}<extra></extra>",
        )
    )
    fig.update_layout(
        template="plotly_white",
        barmode="group",
        height=380,
        margin=dict(l=10, r=10, t=50, b=10),
        title=f"Selection Rate vs Sensitivity by {attribute_meta['label']}",
        xaxis_title=attribute_meta["label"],
        yaxis_title="Rate",
        font=dict(size=14, family='"Aptos", "Segoe UI", sans-serif'),
        legend_title_text="Metric",
    )

    table_df = summary_df.copy()
    for column in ["Selection Rate", "Sensitivity", "Specificity", "Precision", "ROC-AUC"]:
        table_df[column] = table_df[column].round(3)
    table_df["N"] = table_df["N"].astype(int)

    table_container = html.Div(
        [
            html.Div(html_table_from_frame(table_df), className="overflow-auto"),
            html.Div(
                "Rows marked as N < 10 or single-class targets may produce unstable or undefined metrics.",
                className="small text-muted mt-2",
            ),
        ]
    )

    return metric_pills, fig, table_container, summary_df, disparate_impact, sensitivity_gap


def top_signal_bullets(result: dict[str, Any]) -> list[str]:
    table = result["feature_table"].head(5)
    if result["model_name"] == "Logistic Regression":
        return [
            f"{row.term}: OR {row.odds_ratio:.2f} (95% CI {row.ci_low:.2f} to {row.ci_high:.2f})"
            for row in table.itertuples(index=False)
        ]
    return [f"{row.feature}: importance {row.importance:.4f}" for row in table.itertuples(index=False)]


def build_fairness_insight_prompt(
    previous_gemini_text: str,
    fairness_summary: pd.DataFrame,
    attribute_label: str,
    disparate_impact: float,
    sensitivity_gap: float,
    active_model: str,
) -> str:
    def format_metric(value: Any) -> str:
        return f"{float(value):.3f}" if pd.notna(value) else "N/A"

    summary_lines = []
    for row in fairness_summary.to_dict(orient="records"):
        summary_lines.append(
            "- "
            f"{row['Subgroup']}: N={int(row['N'])}, Selection Rate={format_metric(row['Selection Rate'])}, "
            f"Sensitivity={format_metric(row['Sensitivity'])}, Specificity={format_metric(row['Specificity'])}, "
            f"Precision={format_metric(row['Precision'])}, ROC-AUC={format_metric(row['ROC-AUC'])}, "
            f"Note={row['Note'] or 'None'}"
        )

    summary_text = "\n".join(summary_lines)

    prompt = f"""
You are writing a concise interpretation of a model bias and fairness audit for a BRFSS-style epidemiology dashboard.

Use the previous Gemini insight below as a style and tone reference:
{previous_gemini_text}

Audit context:
- Active model: {active_model}
- Fairness attribute: {attribute_label}
- Disparate Impact Ratio: {format_metric(disparate_impact)}
- Sensitivity Gap: {format_metric(sensitivity_gap)}

Subgroup results:
{summary_text}

Write exactly one paragraph that interprets the subgroup patterns and identifies any fairness concerns, citing selection rate, sensitivity, specificity, precision, and ROC-AUC where relevant.
Keep the tone academic, readable, and aligned with the previous Gemini insight.
Do not mention p-values or formulas. Do not use bullet points.
""".strip()
    return prompt


def build_gemini_prompt(
    disease_name: str,
    cohort_size: int,
    selected_sex: list[str],
    selected_income: list[str],
    selected_bmi: list[str],
    selected_sdoh: list[str],
    active_model: str,
    active_result: dict[str, Any],
) -> str:
    metrics = active_result["metrics"]
    signals = "\n".join(f"- {item}" for item in top_signal_bullets(active_result))
    selected_sdoh_labels = [SDOH_VARIABLES[name]["label"] for name in selected_sdoh]

    prompt = f"""
You are writing a concise epidemiologic public health summary for a BRFSS-style cohort study.

Study frame:
- Outcome: physical inactivity (coded in the app as is_physical inactive)
    - Target chronic condition cohort: {disease_name}
- Cohort sample size after cleaning: {cohort_size}
- Sex slicer: {selected_text(selected_sex)}
- Income slicer: {selected_text(selected_income)}
- BMI slicer: {selected_text(selected_bmi)}
- SDOH predictors included: {selected_text(selected_sdoh_labels)}
- Active model: {active_model}
- ROC-AUC: {metrics['roc_auc']:.3f}
- Sensitivity: {metrics['sensitivity']:.3f}
- Specificity: {metrics['specificity']:.3f}

Model signals:
{signals}

Write exactly two paragraphs.
Paragraph 1 should translate the model's mathematical output into plain-English risk language, linking the social risk factors to the outcome physical inactivity in this specific chronic illness group. If the active model is Neural Network, emphasize that it is mapping multi-variable interaction landscapes rather than a single linear effect.
Paragraph 2 should propose actionable public health policy adjustments and regional intervention strategies aimed at the environmental, economic, or psychosocial barriers highlighted by the model.
Do not mention p-values, coefficients, or statistical notation. Keep the tone academic, epidemiologic, and readable for a public health audience.
""".strip()
    return prompt


def generate_gemini_summary(prompt: str) -> str:
    if not GEMINI_AVAILABLE:
        return (
            "Gemini is unavailable in this environment, so the live narrative cannot be generated. "
            "The dashboard still reports the trained model outputs and feature signals locally."
        )

    try:
        api_key = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
        vertex_project = os.getenv("GOOGLE_CLOUD_PROJECT") or os.getenv("GCP_PROJECT")
        vertex_location = os.getenv("GOOGLE_CLOUD_LOCATION", "us-central1")
        use_vertex_ai = os.getenv("GEMINI_USE_VERTEX_AI", "").strip().lower() in {"1", "true", "yes", "on"}

        client_factories: list[tuple[str, Any]] = []
        if api_key:
            client_factories.append(("api_key", lambda: genai.Client(api_key=api_key)))
        if use_vertex_ai and vertex_project:
            # Works well in Docker/Cloud Run when GOOGLE_APPLICATION_CREDENTIALS or ADC is configured.
            client_factories.append(
                (
                    "vertexai",
                    lambda: genai.Client(
                        vertexai=True,
                        project=vertex_project,
                        location=vertex_location,
                    ),
                )
            )
        client_factories.append(("default", lambda: genai.Client()))

        errors: list[str] = []
        for label, factory in client_factories:
            try:
                client = factory()
                response = client.models.generate_content(
                    model="gemini-2.5-flash",
                    contents=prompt,
                    config=genai_types.GenerateContentConfig(temperature=0.2),
                )
                text = (response.text or "").strip()
                if text:
                    return text
                errors.append(f"{label}: Gemini returned an empty response")
            except Exception as exc:
                errors.append(f"{label}: {exc}")

        msg = " | ".join(errors) if errors else "unknown Gemini client error"
        raise RuntimeError(msg)
    except Exception as exc:
        # Surface a helpful, non-sensitive error message
        msg = str(exc)
        if "No API key" in msg or "No API key was provided" in msg:
            return (
                "Gemini narrative generation failed: No API key was provided. "
                "Set GOOGLE_API_KEY, or configure Vertex AI credentials in Docker/Cloud Run with "
                "GOOGLE_CLOUD_PROJECT (and optional GOOGLE_CLOUD_LOCATION), then restart the app."
            )
        if (
            "API key not valid" in msg
            or "API_KEY_INVALID" in msg
            or "INVALID_ARGUMENT" in msg
            or "api key is invalid" in msg.lower()
        ):
            return (
                "Gemini narrative generation failed: the configured API key is not valid. "
                "Check GOOGLE_API_KEY in your .env file or environment, replace it with a valid Gemini API key, "
                "and restart the app."
            )
        return f"Gemini narrative generation failed: {msg}"


app = Dash(
    __name__,
    external_stylesheets=[dbc.themes.FLATLY],
    title="Chronic Disease Inactivity Explorer",
    suppress_callback_exceptions=True,
)
server = app.server

app.index_string = """
<!DOCTYPE html>
<html>
    <head>
        {%metas%}
        <title>{%title%}</title>
        {%favicon%}
        {%css%}
        <style>
            :root {
                --ink: #0f172a;
                --muted: #475569;
                --panel: rgba(255, 255, 255, 0.88);
                --panel-border: rgba(15, 23, 42, 0.10);
                --accent: #0f766e;
                --accent-2: #1f6feb;
                --warm: #b45309;
                --shadow: 0 18px 45px rgba(2, 6, 23, 0.10);
                --radius: 20px;
            }
            body {
                background:
                    radial-gradient(circle at top left, rgba(31, 111, 235, 0.14), transparent 30%),
                    radial-gradient(circle at top right, rgba(15, 118, 110, 0.12), transparent 26%),
                    linear-gradient(180deg, #f8fafc 0%, #eef2ff 100%);
                color: var(--ink);
                font-family: "Aptos", "Segoe UI", "Helvetica Neue", sans-serif;
            }
            .app-shell {
                min-height: 100vh;
            }
            .hero-bar {
                display: flex;
                flex-direction: column;
                gap: 0.75rem;
                margin-bottom: 1rem;
            }
            .hero-card {
                border-radius: 24px;
                box-shadow: var(--shadow);
                padding: 1.15rem 1.35rem;
                border: 1px solid rgba(255, 255, 255, 0.10);
            }
            .hero-card-primary {
                background: linear-gradient(135deg, #0f172a 0%, #123c69 55%, #0f766e 100%);
                color: #f8fafc;
            }
            .hero-card-secondary {
                background: linear-gradient(135deg, #1b2a41 0%, #243b55 55%, #2a5d67 100%);
                color: #f8fafc;
                border-color: rgba(255, 255, 255, 0.08);
            }
            .hero-title {
                font-size: 2rem;
                font-weight: 800;
                letter-spacing: -0.03em;
                margin-bottom: 0.25rem;
            }
            .hero-subtitle {
                opacity: 0.95;
                max-width: 900px;
                line-height: 1.35;
                font-size: 1.02rem;
            }
            .glass-card {
                background: var(--panel);
                backdrop-filter: blur(14px);
                border: 1px solid var(--panel-border);
                box-shadow: var(--shadow);
                border-radius: var(--radius);
            }
            .sidebar-card {
                position: sticky;
                top: 1rem;
            }
            .control-label {
                font-size: 0.82rem;
                text-transform: uppercase;
                letter-spacing: 0.08em;
                color: var(--muted);
                margin-bottom: 0.35rem;
                font-weight: 700;
            }
            .section-title {
                font-size: 1.05rem;
                font-weight: 800;
                margin-bottom: 0.75rem;
                color: var(--ink);
            }
            .metric-pill {
                border-radius: 999px;
                padding: 0.45rem 0.8rem;
                background: rgba(15, 118, 110, 0.10);
                color: #0f766e;
                font-weight: 700;
                display: inline-block;
                margin-right: 0.35rem;
                margin-bottom: 0.35rem;
            }
            .insight-panel {
                min-height: 220px;
                background: linear-gradient(180deg, rgba(15, 118, 110, 0.08), rgba(31, 111, 235, 0.05));
                border-radius: 18px;
                padding: 1rem 1.1rem;
                border: 1px solid rgba(15, 23, 42, 0.10);
            }
            .dash-table-container table {
                border-collapse: collapse !important;
            }
            .dash-table-container th {
                background: #0f172a;
                color: #fff;
                font-weight: 700;
            }
            .dash-table-container td, .dash-table-container th {
                padding: 0.45rem 0.5rem !important;
                border-color: rgba(15, 23, 42, 0.10) !important;
            }
            .footer-note {
                color: #ffffff;
                font-size: 0.9rem;
            }
        </style>
    </head>
    <body>
        {%app_entry%}
        <footer>
            {%config%}
            {%scripts%}
            {%renderer%}
        </footer>
    </body>
</html>
"""

side_controls = dbc.Card(
    dbc.CardBody(
        [
            html.Div("Cohort Builder", className="section-title"),
            html.Div("Target chronic condition", className="control-label"),
            dcc.Dropdown(
                id="disease-dropdown",
                options=[{"label": name, "value": name} for name in CHRONIC_DISEASE_MAP],
                value="Diabetes",
                clearable=False,
                searchable=False,
            ),
            html.Hr(className="my-3"),
            html.Div("Sex group", className="control-label"),
            dcc.Checklist(
                id="sex-checklist",
                options=[{"label": label, "value": label} for label in ["Female", "Male"]],
                value=["Female", "Male"],
                inline=True,
            ),
            html.Div("Income group", className="control-label mt-3"),
            dcc.Checklist(
                id="income-checklist",
                options=[{"label": label, "value": label} for label in INCOME_MAP.values()],
                value=list(INCOME_MAP.values()),
            ),
            html.Div("BMI classification", className="control-label mt-3"),
            dcc.Checklist(
                id="bmi-checklist",
                options=[{"label": label, "value": label} for label in BMI_MAP.values()],
                value=list(BMI_MAP.values()),
            ),
            html.Div("Protected Attribute for Bias Test", className="control-label mt-3"),
            dcc.Dropdown(
                id="bias-attribute-dropdown",
                options=[
                    {"label": "Sex", "value": "sex"},
                    {"label": "Income Group", "value": "income_group"},
                    {"label": "BMI Classification", "value": "bmi_group"},
                ],
                value="sex",
                clearable=False,
                searchable=False,
            ),
            html.Hr(className="my-3"),
            html.Div("Independent SDOH variables", className="control-label"),
            dcc.Checklist(
                id="sdoh-checklist",
                options=[
                    {"label": meta["label"], "value": key}
                    for key, meta in SDOH_VARIABLES.items()
                ],
                value=list(SDOH_VARIABLES.keys()),
            ),
            html.Hr(className="my-3"),
            html.Div("Predictive model", className="control-label"),
            dcc.RadioItems(
                id="model-radio",
                options=[
                    {"label": "Logistic Regression", "value": "Logistic Regression"},
                    {"label": "Random Forest", "value": "Random Forest"},
                    {"label": "XGBoost", "value": "XGBoost"},
                    {"label": "Neural Network", "value": "Neural Network"},
                ],
                value="Logistic Regression",
                inline=False,
            ),
            dcc.Checklist(
                id="comparison-toggle",
                options=[{"label": "Show model comparison matrix (slower)", "value": "show"}],
                value=[],
                className="mt-2",
            ),
            dbc.Button(
                "Train Model & Generate AI Insights",
                id="train-button",
                color="primary",
                className="w-100 mt-3",
                n_clicks=0,
            ),
        ]
    ),
    className="glass-card sidebar-card",
)

main_panel = dbc.Card(
    dbc.CardBody(
        [
            dcc.Loading(
                id="loading-main",
                type="dot",
                children=[
                    html.Div(id="warning-container"),
                    dbc.Row(
                        [
                            dbc.Col(dcc.Graph(id="model-graph", config={"displayModeBar": False}), width=12),
                        ],
                        className="g-3",
                    ),
                    html.Div(id="metrics-container", className="mt-3"),
                    html.Div(
                        [
                            html.Div("Public Health Insight (Generated by Gemini LLM AI)", className="section-title mb-2"),
                            html.Div(id="gemini-output", className="insight-panel"),
                        ],
                        className="mt-4",
                    ),
                    dbc.Card(
                        dbc.CardBody(
                            [
                                html.Div("Model Bias and Fairness Audit", className="section-title mb-2"),
                                html.Div(id="fairness-metric-pills", className="mb-2"),
                                dbc.Row(
                                    [
                                        dbc.Col(dcc.Graph(id="fairness-graph", config={"displayModeBar": False}), lg=6),
                                        dbc.Col(html.Div(id="fairness-table-container"), lg=6),
                                    ],
                                    className="g-3",
                                ),
                            ]
                        ),
                        className="glass-card mt-4",
                    ),
                    html.Div(
                        [
                            html.Div("Bias and Fairness Insights (Generated by Gemini LLM AI)", className="section-title mb-2"),
                            html.Div(id="fairness-gemini-output", className="insight-panel"),
                        ],
                        className="mt-4",
                    ),
                ],
            )
        ]
    ),
    className="glass-card",
)

app.layout = dbc.Container(
    [
        html.Div(
            [
                html.Div(
                    [
                        html.Div("Chronic Disease and Physical Inactivity Epidemiology Model Explorer", className="hero-title"),
                        html.Div(
                            "How Social determinant of health (SDOH) play a role to physical inactivity within US population with chronical condition?",
                            className="hero-subtitle",
                        ),
                    ],
                    className="hero-card hero-card-primary",
                ),
                html.Div(
                    [
                        html.Div(
                            [
                                html.Span("This Dash application utilizes CDC BRFSS 2024 dataset. Link: "),
                                html.A(
                                    "https://www.cdc.gov/brfss/annual_data/annual_2024.html",
                                    href="https://www.cdc.gov/brfss/annual_data/annual_2024.html",
                                    target="_blank",
                                    rel="noreferrer noopener",
                                    style={"color": "#93c5fd", "textDecoration": "underline"},
                                ),
                                html.Span(". Insight is generated by utilizing Gemini AI. How to use: Select chonic condition and other group to filter the cohort, select potential predictors, select prediction model, then click train model button. Please wait until the result and insight is shown. "),
                                html.Span("Github: "),
                                html.A(
                                    "https://github.com/fauzanbudi/dash_chronics_sdoh_and_physical_inactivity",
                                    href="https://github.com/fauzanbudi/dash_chronics_sdoh_and_physical_inactivity",
                                    target="_blank",
                                    rel="noreferrer noopener",
                                    style={"color": "#93c5fd", "textDecoration": "underline"},
                                ),
                                html.Span(". Contact "),
                                html.A(
                                    "fauzan.prasetya@ucla.edu",
                                    href="mailto:fauzan.prasetya@ucla.edu",
                                    style={"color": "#93c5fd", "textDecoration": "underline"},
                                ),
                            ],
                            className="footer-note",
                            style={"whiteSpace": "pre-wrap", "lineHeight": "1.4"},
                        ),
                    ],
                    className="hero-card hero-card-secondary",
                ),
            ],
            className="hero-bar",
        ),
        dbc.Row(
            [
                dbc.Col(side_controls, style={"flex": "0 0 30%", "maxWidth": "30%"}),
                dbc.Col(main_panel, style={"flex": "0 0 70%", "maxWidth": "70%"}),
            ],
            className="g-3",
            align="start",
        ),
    ],
    fluid=True,
    className="app-shell px-3 py-3",
)


@app.callback(
    Output("warning-container", "children"),
    Output("model-graph", "figure"),
    Output("metrics-container", "children"),
    Output("gemini-output", "children"),
    Output("fairness-metric-pills", "children"),
    Output("fairness-graph", "figure"),
    Output("fairness-table-container", "children"),
    Output("fairness-gemini-output", "children"),
    Input("train-button", "n_clicks"),
    State("disease-dropdown", "value"),
    State("sex-checklist", "value"),
    State("income-checklist", "value"),
    State("bmi-checklist", "value"),
    State("bias-attribute-dropdown", "value"),
    State("sdoh-checklist", "value"),
    State("model-radio", "value"),
    State("comparison-toggle", "value"),
    prevent_initial_call=True,
)
def run_analysis(
    _n_clicks: int,
    disease_name: str,
    sex_values: list[str],
    income_values: list[str],
    bmi_values: list[str],
    bias_attribute: str,
    sdoh_values: list[str],
    active_model_name: str,
    comparison_toggle: list[str],
):
    # Load master data lazily (handles BigQuery auth gracefully)
    master_data, master_error = load_master_data()

    if master_error:
        error_alert = dbc.Alert(
            [
                html.H5("BigQuery Credentials Not Configured", className="alert-heading"),
                html.Hr(),
                html.Pre(master_error, style={"white-space": "pre-wrap", "margin-bottom": "0"}),
            ],
            color="danger",
            dismissable=False,
        )
        blank_fig = go.Figure().update_layout(
            template="plotly_white",
            height=460,
            annotations=[
                dict(
                    text="Data loading failed - see error above.",
                    showarrow=False,
                    font=dict(size=18),
                )
            ],
        )
        return error_alert, blank_fig, html.Div(), "", html.Div(), blank_fig, html.Div()

    cohort, warning_text = reactive_cohort_slice(
        master_data,
        disease_name=disease_name,
        sex_values=sex_values,
        income_values=income_values,
        bmi_values=bmi_values,
    )

    if cohort.empty:
        warning_alert = dbc.Alert(
            "No rows remain after the current cohort filters. Relax the demographic slicers or choose a different chronic disease.",
            color="danger",
            dismissable=False,
        )
        blank_fig = go.Figure().update_layout(
            template="plotly_white",
            height=460,
            annotations=[
                dict(
                    text="No cohort available for modeling.",
                    showarrow=False,
                    font=dict(size=18),
                )
            ],
        )
        empty_metrics = html.Div(
            dbc.Alert("Modeling could not run because the filtered cohort is empty.", color="danger"),
            className="mt-3",
        )
        return warning_alert, blank_fig, empty_metrics, "", html.Div(), blank_fig, html.Div()

    try:
        model_df, selected_features, formula = build_modeling_frame(cohort, sdoh_values)
    except Exception as exc:
        warning_children = dbc.Alert(str(exc), color="warning", dismissable=False)
        blank_fig = go.Figure().update_layout(
            template="plotly_white",
            height=460,
            annotations=[dict(text="Feature selection blocked modeling.", showarrow=False, font=dict(size=18))],
        )
        empty_metrics = html.Div(dbc.Alert(str(exc), color="warning"), className="mt-3")
        return warning_children, blank_fig, empty_metrics, "", html.Div(), blank_fig, html.Div()

    def run_model(model_name: str) -> dict[str, Any]:
        if model_name == "Logistic Regression":
            try:
                return logistic_model(model_df, formula)
            except Exception as exc:
                return {
                    "model_name": "Logistic Regression",
                    "metrics": {"roc_auc": np.nan, "sensitivity": np.nan, "specificity": np.nan},
                    "feature_table": pd.DataFrame({"term": [f"Logit fit failed: {exc}"], "odds_ratio": [np.nan], "ci_low": [np.nan], "ci_high": [np.nan]}),
                    "train_n": 0,
                    "test_n": 0,
                }

        if model_name == "Random Forest":
            try:
                return tree_model(model_df, selected_features, "Random Forest")
            except Exception as exc:
                return {
                    "model_name": "Random Forest",
                    "metrics": {"roc_auc": np.nan, "sensitivity": np.nan, "specificity": np.nan},
                    "feature_table": pd.DataFrame({"feature": [f"RF fit failed: {exc}"], "importance": [np.nan]}),
                    "train_n": 0,
                    "test_n": 0,
                }

        if model_name == "XGBoost":
            try:
                return tree_model(model_df, selected_features, "XGBoost")
            except Exception as exc:
                return {
                    "model_name": "XGBoost",
                    "metrics": {"roc_auc": np.nan, "sensitivity": np.nan, "specificity": np.nan},
                    "feature_table": pd.DataFrame({"feature": [f"XGB fit failed: {exc}"], "importance": [np.nan]}),
                    "train_n": 0,
                    "test_n": 0,
                }

        try:
            return neural_network_model(model_df, selected_features)
        except Exception as exc:
            return {
                "model_name": "Neural Network",
                "metrics": {"roc_auc": np.nan, "sensitivity": np.nan, "specificity": np.nan},
                "feature_table": pd.DataFrame({"feature": [f"NN fit failed: {exc}"], "importance": [np.nan]}),
                "train_n": 0,
                "test_n": 0,
            }

    comparison_enabled = bool(comparison_toggle)
    model_order = ["Logistic Regression", "Random Forest", "XGBoost", "Neural Network"]
    models_to_run = model_order if comparison_enabled else [active_model_name]

    results: dict[str, dict[str, Any]] = {}
    for model_name in models_to_run:
        results[model_name] = run_model(model_name)

    # Always render the currently selected model. If it was not precomputed,
    # compute it now instead of silently falling back to logistic output.
    if active_model_name not in results:
        results[active_model_name] = run_model(active_model_name)
    active_result = results[active_model_name]

    warning_components = []
    if warning_text:
        warning_components.append(dbc.Alert(warning_text, color="warning", dismissable=False, className="mb-3"))
    xgb_result = results.get("XGBoost")
    if xgb_result and xgb_result.get("used_fallback"):
        warning_components.append(
            dbc.Alert(
                "XGBoost is not installed in the current Python environment, so the XGBoost slot uses a scikit-learn gradient boosting fallback.",
                color="info",
                dismissable=False,
                className="mb-3",
            )
        )
    warning_children = html.Div(warning_components) if warning_components else html.Div()

    fig = feature_plot_from_table(active_result["feature_table"], active_result["model_name"])

    metrics_df = pd.DataFrame(
        [
            {
                "Model": active_result["model_name"],
                "ROC-AUC": round(active_result["metrics"]["roc_auc"], 3),
                "Sensitivity": round(active_result["metrics"]["sensitivity"], 3),
                "Specificity": round(active_result["metrics"]["specificity"], 3),
                "Sample Size": len(model_df),
            }
        ]
    )
    active_metrics_card = dbc.Card(
        dbc.CardBody(
            [
                html.Div("Active Model Summary", className="section-title"),
                html.Div(
                    [
                        html.Span(f"Cohort N: {len(model_df)}", className="metric-pill"),
                        html.Span(f"Train N: {active_result['train_n']}", className="metric-pill"),
                        html.Span(f"Test N: {active_result['test_n']}", className="metric-pill"),
                    ],
                    className="mb-2",
                ),
                html.Div(html_table_from_frame(metrics_df)),
            ]
        ),
        className="glass-card",
    )

    if comparison_enabled:
        leaderboard = leaderboard_frame(results)
        leaderboard_table = dbc.Card(
            dbc.CardBody(
                [
                    html.Div("Model Comparison Grid", className="section-title"),
                    html.Div(html_table_from_frame(leaderboard)),
                ]
            ),
            className="glass-card",
        )
        metrics_container = dbc.Row(
            [
                dbc.Col(active_metrics_card, md=4),
                dbc.Col(leaderboard_table, md=8),
            ],
            className="g-3",
        )
    else:
        metrics_container = dbc.Row([dbc.Col(active_metrics_card, md=12)], className="g-3")

    narrative_prompt = build_gemini_prompt(
        disease_name=disease_name,
        cohort_size=len(model_df),
        selected_sex=sex_values,
        selected_income=income_values,
        selected_bmi=bmi_values,
        selected_sdoh=sdoh_values,
        active_model=active_result["model_name"],
        active_result=active_result,
    )
    gemini_text = generate_gemini_summary(narrative_prompt)

    fairness_metric_pills, fairness_fig, fairness_table_container, fairness_summary_df, disparate_impact, sensitivity_gap = build_fairness_audit(
        active_result.get("test_df", pd.DataFrame()),
        np.asarray(active_result.get("y_score", np.array([])), dtype=float),
        bias_attribute,
    )

    fairness_prompt = build_fairness_insight_prompt(
        previous_gemini_text=gemini_text,
        fairness_summary=fairness_summary_df,
        attribute_label=BIAS_ATTRIBUTE_OPTIONS[bias_attribute]["label"],
        disparate_impact=disparate_impact,
        sensitivity_gap=sensitivity_gap,
        active_model=active_result["model_name"],
    )
    fairness_gemini_text = generate_gemini_summary(fairness_prompt)

    return (
        warning_children,
        fig,
        metrics_container,
        dcc.Markdown(gemini_text),
        fairness_metric_pills,
        fairness_fig,
        fairness_table_container,
        dcc.Markdown(fairness_gemini_text),
    )


if __name__ == "__main__":
    warnings.filterwarnings("ignore", category=UserWarning)
    warnings.filterwarnings("ignore", category=FutureWarning)
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    app.run(debug=True, host="0.0.0.0", port=int(os.environ.get("PORT", 8050)))
