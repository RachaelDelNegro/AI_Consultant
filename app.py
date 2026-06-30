"""InsightFlow data intake and dataset health dashboard."""

from __future__ import annotations

import io
import hashlib
from pathlib import Path

import pandas as pd
import streamlit as st

from src.insightflow.data_cleaning import clean_dataset, is_numeric_like, normalize_columns
from src.insightflow.drift import calculate_drift
from src.insightflow.preprocessing import build_preprocessor
from src.insightflow.schema import SchemaMapping
from src.insightflow.validation import ValidationIssue, validate_dataset


st.set_page_config(page_title="InsightFlow", page_icon="◈", layout="wide")

ROLE_OPTIONS = [
    "Ignore",
    "Target",
    "ID",
    "Protected attribute",
    "Numeric feature",
    "Categorical feature",
]
PROTECTED_NAMES = {"age", "gender", "sex", "race", "ethnicity", "disability"}


@st.cache_data(show_spinner=False)
def read_csv_bytes(contents: bytes) -> pd.DataFrame:
    return pd.read_csv(io.BytesIO(contents), low_memory=False)


@st.cache_data(show_spinner=False)
def read_csv_path(path: str) -> pd.DataFrame:
    return pd.read_csv(path, low_memory=False)


def infer_role(column: str, series: pd.Series) -> str:
    if column in {"churn", "target", "label", "outcome"}:
        return "Target"
    if column in {"customer_id", "customerid", "id", "account_id"}:
        return "ID"
    if column in PROTECTED_NAMES:
        return "Protected attribute"
    if is_numeric_like(series):
        return "Numeric feature"
    return "Categorical feature"


def schema_editor(frame: pd.DataFrame) -> pd.DataFrame:
    rows = [
        {
            "Column": column,
            "Detected type": str(frame[column].dtype),
            "Role": infer_role(column, frame[column]),
        }
        for column in frame.columns
    ]
    schema_key = hashlib.sha1("|".join(frame.columns).encode()).hexdigest()[:12]
    return st.data_editor(
        pd.DataFrame(rows),
        hide_index=True,
        width="stretch",
        disabled=["Column", "Detected type"],
        column_config={
            "Role": st.column_config.SelectboxColumn("Role", options=ROLE_OPTIONS, required=True)
        },
        key=f"schema_mapping_v2_{schema_key}",
    )


def columns_for_role(editor: pd.DataFrame, role: str) -> list[str]:
    return editor.loc[editor["Role"] == role, "Column"].tolist()


def display_issue(issue: ValidationIssue) -> None:
    label = issue.message
    if issue.severity == "error":
        st.error(label, icon="🚫")
    elif issue.severity == "warning":
        st.warning(label, icon="⚠️")
    else:
        st.info(label, icon="ℹ️")


def positive_mask(series: pd.Series, positive_value: object) -> pd.Series:
    return series.astype(str) == str(positive_value)


st.title("InsightFlow")
st.caption("Responsible AI Consultant for Customer Churn Strategy · Data Foundation")
st.info(
    "This page validates data readiness. Use the Model Performance page after approving the schema."
)

with st.sidebar:
    st.header("1 · Data source")
    source = st.radio("Choose a source", ["Upload CSVs", "Bundled project data"])
    train_upload = test_upload = None
    if source == "Upload CSVs":
        train_upload = st.file_uploader("Training CSV · required", type="csv")
        test_upload = st.file_uploader("Test CSV · optional", type="csv")
        if train_upload is None:
            st.caption("Upload a training CSV to begin schema mapping.")
            st.stop()

if source == "Bundled project data":
    train_raw = read_csv_path(str(Path("data/train.csv")))
    test_raw = read_csv_path(str(Path("data/test.csv"))) if Path("data/test.csv").exists() else None
else:
    try:
        train_raw = read_csv_bytes(train_upload.getvalue())
        test_raw = read_csv_bytes(test_upload.getvalue()) if test_upload else None
    except Exception as exc:
        st.error(f"CSV parsing failed: {exc}")
        st.stop()

try:
    train_normalized, header_mapping = normalize_columns(train_raw)
    test_normalized = normalize_columns(test_raw)[0] if test_raw is not None else None
except ValueError as exc:
    st.error(str(exc))
    st.stop()

st.header("2 · Map the schema")
st.write(
    "Assign one exclusive role to each normalized column. Protected attributes are retained for "
    "future auditing and excluded from model preprocessing by default."
)
with st.expander("Column normalization", expanded=False):
    st.dataframe(
        pd.DataFrame(
            {"Source header": list(header_mapping), "Normalized header": list(header_mapping.values())}
        ),
        hide_index=True,
        width="stretch",
    )

mapping_table = schema_editor(train_normalized)
targets = columns_for_role(mapping_table, "Target")
ids = columns_for_role(mapping_table, "ID")
if len(targets) != 1:
    st.error("Assign exactly one target column before continuing.")
    st.stop()
if len(ids) > 1:
    st.error("Assign at most one ID column before continuing.")
    st.stop()

target = targets[0]
target_preview = train_normalized[target]
if pd.api.types.is_object_dtype(target_preview) or isinstance(target_preview.dtype, pd.StringDtype):
    target_preview = target_preview.astype("string").str.strip()
target_values = [value for value in pd.unique(target_preview.dropna())]
positive_target = st.selectbox(
    "Positive target class (the value meaning churn)",
    target_values,
    index=target_values.index(1) if 1 in target_values else 0,
)

schema = SchemaMapping(
    target=target,
    id_column=ids[0] if ids else None,
    protected_attributes=tuple(columns_for_role(mapping_table, "Protected attribute")),
    numeric_features=tuple(columns_for_role(mapping_table, "Numeric feature")),
    categorical_features=tuple(columns_for_role(mapping_table, "Categorical feature")),
    positive_target=positive_target,
)

schema_errors = schema.role_errors(train_normalized.columns)
if schema_errors:
    for error in schema_errors:
        st.error(error)
    st.stop()

try:
    train_result = clean_dataset(train_normalized, schema, columns_already_normalized=True)
    train_report = validate_dataset(train_result, schema)
    test_result = None
    test_report = None
    if test_normalized is not None:
        test_has_target = schema.target in test_normalized.columns
        test_result = clean_dataset(
            test_normalized,
            schema,
            columns_already_normalized=True,
            require_target=test_has_target,
        )
        test_report = validate_dataset(test_result, schema, require_target=test_has_target)
except ValueError as exc:
    st.error(str(exc))
    st.stop()

train = train_result.data
test = test_result.data if test_result else None
st.session_state["insightflow_data_context"] = {
    "train": train,
    "test": test,
    "schema": schema,
    "train_report": train_report,
    "test_report": test_report,
}

st.header("3 · Dataset health")
metric_columns = st.columns(5)
metric_columns[0].metric("Training rows", f"{len(train):,}")
metric_columns[1].metric("Columns", f"{train.shape[1]:,}")
metric_columns[2].metric("Model features", f"{len(schema.features):,}")
labeled_target = train[schema.target].dropna()
churn_rate = positive_mask(labeled_target, schema.positive_target).mean() if len(labeled_target) else float("nan")
metric_columns[3].metric("Churn rate", f"{churn_rate:.1%}")
metric_columns[4].metric("Blank rows removed", f"{train_result.blank_rows_removed:,}")

overview_tab, quality_tab, balance_tab, drift_tab, preview_tab = st.tabs(
    ["Overview", "Data quality", "Class balance", "Train/test drift", "Preview"]
)

with overview_tab:
    st.subheader("Feature inventory")
    inventory = []
    for column in train.columns:
        roles = mapping_table.loc[mapping_table["Column"] == column, "Role"]
        inventory.append(
            {
                "Feature": column,
                "Role": roles.iloc[0] if len(roles) else "Unmapped",
                "Cleaned type": str(train[column].dtype),
                "Missing": int(train[column].isna().sum()),
                "Unique": int(train[column].nunique(dropna=True)),
            }
        )
    st.dataframe(pd.DataFrame(inventory), hide_index=True, width="stretch")
    st.caption(
        "The reporting ID and protected attributes are preserved in the cleaned data but excluded "
        "from the sklearn transformer."
    )

with quality_tab:
    status = "Ready for preprocessing" if train_report.is_valid else "Action required"
    st.subheader(status)
    for issue in train_report.issues:
        display_issue(issue)
    if test_report:
        st.subheader("Test dataset")
        for issue in test_report.issues:
            display_issue(issue)

    st.subheader("Missingness")
    missing = train.isna().sum().rename("Missing values").to_frame()
    missing["Missing rate"] = missing["Missing values"] / max(len(train), 1)
    st.dataframe(missing.reset_index(names="Column"), hide_index=True, width="stretch")

with balance_tab:
    balance = train[schema.target].fillna("<missing>").astype(str).value_counts().rename("Rows")
    st.bar_chart(balance)
    st.dataframe(
        pd.DataFrame(
            {
                "Class": balance.index,
                "Rows": balance.values,
                "Share": balance.values / balance.values.sum(),
            }
        ),
        hide_index=True,
        width="stretch",
    )

with drift_tab:
    if test is None:
        st.info("Upload an optional test CSV to calculate train/test drift.")
    else:
        drift = calculate_drift(train, test, schema)
        warning_count = sum(item.warning for item in drift)
        if warning_count:
            st.warning(
                f"{warning_count} of {len(drift)} drift checks exceed the configured threshold."
            )
        else:
            st.success("No modeled feature exceeds the configured drift threshold.")
        drift_frame = pd.DataFrame(
            [
                {
                    "Feature": item.feature,
                    "Type": item.feature_type,
                    "Drift score": item.score,
                    "Warning threshold": item.threshold,
                    "Status": "Warning" if item.warning else "Within threshold",
                }
                for item in drift
            ]
        )
        st.dataframe(drift_frame, hide_index=True, width="stretch")
        st.caption(
            "Numeric drift uses absolute standardized mean difference (warning ≥ 0.25). "
            "Categorical drift uses total-variation distance (warning ≥ 0.10). "
            "Target drift uses absolute positive-class rate difference (warning ≥ 0.05)."
        )

with preview_tab:
    st.dataframe(train.head(100), hide_index=True, width="stretch")

st.header("4 · Preprocessing contract")
preprocessor = build_preprocessor(schema)
st.success("Reusable sklearn preprocessing pipeline configured successfully.")
st.code(
    "Numeric: median imputation → standard scaling\n"
    "Categorical: most-frequent imputation → one-hot encoding\n"
    "Unknown categories: ignored safely\n"
    "ID and protected attributes: excluded",
    language="text",
)
st.caption(
    "The transformer is fitted independently inside each validation fold on the Model Performance "
    "page to prevent validation leakage."
)
