import io
import os
import tempfile
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.base import clone
from sklearn.metrics import (
    accuracy_score,
    auc,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_recall_curve,
    precision_score,
    r2_score,
    recall_score,
    roc_curve,
)
from sklearn.model_selection import KFold, StratifiedKFold, learning_curve
from sklearn.preprocessing import label_binarize


APP_TITLE = "MVP Validador de Modelo IA"
PREDICTOR_KEYS = (
    "model",
    "modelo",
    "estimator",
    "pipeline",
    "classifier",
    "classificador",
    "clf",
    "regressor",
    "best_estimator",
    "best_estimator_",
    "modelo_treinado",
    "trained_model",
)
FEATURE_KEYS = (
    "feature_names",
    "feature_names_in_",
    "features",
    "columns",
    "colunas",
    "input_columns",
    "variaveis",
    "variaveis_modelo",
    "selected_features",
)


@dataclass
class PredictionBundle:
    predictions: np.ndarray
    X_used: pd.DataFrame
    feature_mode_used: str
    probabilities: Optional[np.ndarray]
    decision_scores: Optional[np.ndarray]
    errors: List[str]


def configure_page() -> None:
    st.set_page_config(
        page_title=APP_TITLE,
        page_icon=None,
        layout="wide",
        initial_sidebar_state="expanded",
    )
    st.markdown(
        """
        <style>
        :root {
            --app-bg: #f6f7f9;
            --ink: #17202a;
            --muted: #5f6b7a;
            --line: #d9dee7;
            --teal: #087f8c;
            --blue: #2457c5;
            --amber: #b46800;
        }
        .stApp {
            background: var(--app-bg);
            color: var(--ink);
        }
        .block-container {
            max-width: 1280px;
            padding-top: 1.4rem;
            padding-bottom: 2rem;
        }
        h1, h2, h3 {
            letter-spacing: 0;
        }
        .app-header {
            border-bottom: 1px solid var(--line);
            padding-bottom: .85rem;
            margin-bottom: 1rem;
        }
        .app-subtitle {
            color: var(--muted);
            font-size: 1rem;
            max-width: 900px;
        }
        .panel {
            background: #ffffff;
            border: 1px solid var(--line);
            border-radius: 8px;
            padding: 1rem;
        }
        .small-muted {
            color: var(--muted);
            font-size: .9rem;
        }
        .status-chip {
            display: inline-flex;
            align-items: center;
            gap: .4rem;
            border: 1px solid var(--line);
            border-radius: 8px;
            padding: .45rem .65rem;
            background: #fff;
            color: var(--ink);
            font-size: .92rem;
        }
        .chart-note {
            background: #ffffff;
            border-left: 4px solid var(--teal);
            border-radius: 6px;
            padding: .65rem .8rem;
            margin: .2rem 0 .8rem 0;
            color: var(--muted);
            font-size: .92rem;
            line-height: 1.45;
        }
        .chart-note strong {
            color: var(--ink);
        }
        div[data-testid="stMetric"] {
            background: #ffffff;
            border: 1px solid var(--line);
            border-radius: 8px;
            padding: .8rem;
        }
        div[data-testid="stMetricLabel"] {
            color: var(--muted);
        }
        .stButton > button {
            width: 100%;
            border-radius: 8px;
            min-height: 2.8rem;
            font-weight: 700;
        }
        div[data-testid="stDownloadButton"] > button {
            width: 100%;
            border-radius: 8px;
        }
        section[data-testid="stSidebar"] {
            border-right: 1px solid var(--line);
        }
        @media (max-width: 900px) {
            .block-container {
                padding-left: .8rem;
                padding-right: .8rem;
            }
            .app-subtitle {
                font-size: .95rem;
            }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def header() -> None:
    st.markdown(
        f"""
        <div class="app-header">
            <h1>{APP_TITLE}</h1>
            <div class="app-subtitle">
                Carregue um modelo treinado, envie um dataset, separe uma amostra aleatoria
                para teste e acompanhe metricas e graficos de avaliacao em uma unica tela.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


@st.cache_resource(show_spinner=False)
def load_model_from_bytes(file_bytes: bytes, filename: str) -> Any:
    suffix = os.path.splitext(filename)[1] or ".joblib"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(file_bytes)
        tmp_path = tmp.name
    try:
        return joblib.load(tmp_path)
    finally:
        try:
            os.remove(tmp_path)
        except OSError:
            pass


@st.cache_resource(show_spinner=False)
def load_model_from_path(path: str) -> Any:
    return joblib.load(path)


def friendly_model_error(exc: Exception) -> str:
    if isinstance(exc, ModuleNotFoundError):
        missing_name = getattr(exc, "name", "") or str(exc).replace("No module named", "").strip(" '\"")
        package_hints = {
            "imblearn": "imbalanced-learn",
            "sklearn": "scikit-learn",
            "xgboost": "xgboost",
            "lightgbm": "lightgbm",
            "catboost": "catboost",
        }
        package_name = package_hints.get(missing_name, missing_name)
        return (
            f"O modelo foi treinado usando o pacote `{missing_name}`, mas ele nao esta instalado "
            f"neste ambiente. Instale com: `pip install {package_name}`. "
            "Depois reinicie o Streamlit e carregue o modelo novamente."
        )
    return str(exc)


@st.cache_data(show_spinner=False)
def load_dataset(file_bytes: bytes, filename: str) -> pd.DataFrame:
    lower_name = filename.lower()
    buffer = io.BytesIO(file_bytes)

    if lower_name.endswith(".csv"):
        last_error = None
        for encoding in ("utf-8", "utf-8-sig", "latin1"):
            try:
                buffer.seek(0)
                return pd.read_csv(buffer, sep=None, engine="python", encoding=encoding)
            except Exception as exc:
                last_error = exc
        raise ValueError(f"Nao foi possivel ler o CSV. Ultimo erro: {last_error}")

    if lower_name.endswith((".xlsx", ".xls")):
        return pd.read_excel(buffer)

    if lower_name.endswith(".parquet"):
        return pd.read_parquet(buffer)

    raise ValueError("Formato nao suportado. Use CSV, XLSX, XLS ou Parquet.")


def find_predictor(model: Any, visited: Optional[set] = None) -> Optional[Any]:
    if visited is None:
        visited = set()

    object_id = id(model)
    if object_id in visited:
        return None
    visited.add(object_id)

    if hasattr(model, "predict"):
        return model

    if isinstance(model, dict):
        for key in PREDICTOR_KEYS:
            if key in model:
                predictor = find_predictor(model[key], visited)
                if predictor is not None:
                    return predictor
        for value in model.values():
            predictor = find_predictor(value, visited)
            if predictor is not None:
                return predictor

    if isinstance(model, (list, tuple)):
        for value in model:
            predictor = find_predictor(value, visited)
            if predictor is not None:
                return predictor

    return None


def require_predictor(model: Any) -> Any:
    predictor = find_predictor(model)
    if predictor is not None:
        return predictor

    if isinstance(model, dict):
        keys = ", ".join(str(key) for key in model.keys())
        raise AttributeError(
            "O arquivo carregado e um dicionario, mas nao encontrei dentro dele um objeto com predict(). "
            f"Chaves encontradas: {keys}. "
            "Salve o estimador treinado diretamente ou coloque-o em uma chave como 'modelo', 'model' ou 'pipeline'."
        )

    raise AttributeError(
        f"O objeto carregado e do tipo {type(model).__name__}, mas nao possui metodo predict()."
    )


def get_saved_feature_names(model: Any) -> List[str]:
    if not isinstance(model, dict):
        return []

    for key in FEATURE_KEYS:
        if key not in model:
            continue
        value = model[key]
        if isinstance(value, (list, tuple, np.ndarray, pd.Index)):
            return [str(col) for col in value]

    return []


def get_final_estimator(model: Any) -> Any:
    predictor = find_predictor(model)
    if predictor is not None and predictor is not model:
        return get_final_estimator(predictor)
    if hasattr(model, "best_estimator_"):
        return get_final_estimator(model.best_estimator_)
    if hasattr(model, "named_steps") and model.named_steps:
        return list(model.named_steps.values())[-1]
    if hasattr(model, "steps") and model.steps:
        return model.steps[-1][1]
    return model


def get_model_features(model: Any) -> List[str]:
    saved_features = get_saved_feature_names(model)
    if saved_features:
        return saved_features

    predictor = find_predictor(model)
    candidates = [predictor, getattr(predictor, "best_estimator_", None), get_final_estimator(predictor)]
    for candidate in candidates:
        if candidate is None:
            continue
        if hasattr(candidate, "feature_names_in_"):
            return [str(col) for col in candidate.feature_names_in_]
    return []


def get_model_classes(model: Any) -> List[Any]:
    predictor = find_predictor(model)
    candidates = [predictor, getattr(predictor, "best_estimator_", None), get_final_estimator(predictor)]
    for candidate in candidates:
        if candidate is None:
            continue
        if hasattr(candidate, "classes_"):
            return list(candidate.classes_)
    return []


def guess_target_column(columns: List[str]) -> int:
    preferred = (
        "target",
        "label",
        "classe",
        "class",
        "resultado",
        "resposta",
        "y",
        "status",
        "licenca",
        "licenca_aprovada",
        "licenca_concedida",
    )
    normalized = {str(col).lower().strip(): idx for idx, col in enumerate(columns)}
    for name in preferred:
        if name in normalized:
            return normalized[name]
    return max(len(columns) - 1, 0)


def safe_unique(values: pd.Series, max_values: int = 200) -> List[Any]:
    unique_values = values.dropna().unique().tolist()
    unique_values = sorted(unique_values, key=lambda item: str(item))
    return unique_values[:max_values]


def infer_problem_type(y_true: Optional[pd.Series], model: Any, selected: str) -> str:
    if selected == "Classificacao":
        return "classification"
    if selected == "Regressao":
        return "regression"
    if get_model_classes(model):
        return "classification"
    if y_true is None:
        return "prediction"
    unique_count = y_true.nunique(dropna=True)
    if not pd.api.types.is_numeric_dtype(y_true):
        return "classification"
    if unique_count <= max(20, int(len(y_true) * 0.05)):
        return "classification"
    return "regression"


def sample_dataframe(df: pd.DataFrame, percentage: float, seed: int) -> pd.DataFrame:
    if df.empty:
        return df.copy()
    n_rows = max(1, int(round(len(df) * (percentage / 100))))
    n_rows = min(n_rows, len(df))
    return df.sample(n=n_rows, random_state=seed).reset_index(drop=True)


def coerce_datetime_columns(df: pd.DataFrame) -> pd.DataFrame:
    converted = df.copy()
    for column in converted.columns:
        if pd.api.types.is_datetime64_any_dtype(converted[column]):
            converted[column] = converted[column].astype("int64") // 10**9
    return converted


def prepare_features_auto(X_raw: pd.DataFrame, expected_features: Optional[List[str]]) -> pd.DataFrame:
    X = coerce_datetime_columns(X_raw)
    X = X.copy()

    bool_columns = X.select_dtypes(include=["bool"]).columns
    for column in bool_columns:
        X[column] = X[column].astype(int)

    numeric_columns = X.select_dtypes(include=[np.number]).columns.tolist()
    categorical_columns = [col for col in X.columns if col not in numeric_columns]

    for column in numeric_columns:
        median_value = X[column].median()
        if pd.isna(median_value):
            median_value = 0
        X[column] = X[column].fillna(median_value)

    for column in categorical_columns:
        X[column] = X[column].astype("string").fillna("desconhecido")

    if categorical_columns:
        X = pd.get_dummies(X, columns=categorical_columns, dtype=float)

    if expected_features:
        X = X.reindex(columns=expected_features, fill_value=0)

    return X


def try_model_scores(model: Any, X_used: pd.DataFrame) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    probabilities = None
    decision_scores = None
    if hasattr(model, "predict_proba"):
        try:
            probabilities = np.asarray(model.predict_proba(X_used))
        except Exception:
            probabilities = None
    if hasattr(model, "decision_function"):
        try:
            decision_scores = np.asarray(model.decision_function(X_used))
        except Exception:
            decision_scores = None
    return probabilities, decision_scores


def predict_with_fallback(model: Any, X_raw: pd.DataFrame, mode: str) -> PredictionBundle:
    predictor = require_predictor(model)
    expected_features = get_model_features(model)
    attempts = []
    errors = []

    if mode == "Automatico":
        attempts = ["Original", "Preparado automaticamente"]
    elif mode == "Original":
        attempts = ["Original"]
    else:
        attempts = ["Preparado automaticamente"]

    for attempt in attempts:
        try:
            if attempt == "Original":
                X_used = X_raw.copy()
            else:
                X_used = prepare_features_auto(X_raw, expected_features)
            predictions = np.asarray(predictor.predict(X_used))
            probabilities, decision_scores = try_model_scores(predictor, X_used)
            return PredictionBundle(
                predictions=predictions,
                X_used=X_used,
                feature_mode_used=attempt,
                probabilities=probabilities,
                decision_scores=decision_scores,
                errors=errors,
            )
        except Exception as exc:
            errors.append(f"{attempt}: {exc}")

    joined_errors = "\n".join(errors)
    raise RuntimeError(
        "O modelo nao conseguiu gerar previsoes com as colunas selecionadas.\n"
        f"Detalhes:\n{joined_errors}"
    )


def metric_value(value: float, suffix: str = "") -> str:
    if value is None or pd.isna(value):
        return "-"
    return f"{value:.4f}{suffix}"


def render_chart_note(indicated_for: str, how_to_read: str, caution: Optional[str] = None) -> None:
    caution_text = f"<br><strong>Atencao:</strong> {caution}" if caution else ""
    st.markdown(
        f"""
        <div class="chart-note">
            <strong>Indicado para:</strong> {indicated_for}<br>
            <strong>Como ler:</strong> {how_to_read}
            {caution_text}
        </div>
        """,
        unsafe_allow_html=True,
    )


def normalize_label_value(value: Any) -> str:
    try:
        if pd.isna(value):
            return "valor_ausente"
    except (TypeError, ValueError):
        pass

    if isinstance(value, bytes):
        value = value.decode("utf-8", errors="replace")

    if isinstance(value, (int, np.integer)):
        return str(int(value))

    if isinstance(value, (float, np.floating)):
        numeric_value = float(value)
        if np.isfinite(numeric_value) and numeric_value.is_integer():
            return str(int(numeric_value))
        return f"{numeric_value:.12g}"

    text_value = str(value).strip()
    if not text_value:
        return "valor_vazio"

    numeric_text = text_value.replace(",", ".")
    try:
        numeric_value = float(numeric_text)
        if np.isfinite(numeric_value):
            if numeric_value.is_integer():
                return str(int(numeric_value))
            return f"{numeric_value:.12g}"
    except ValueError:
        pass

    return text_value


def normalize_classification_series(values: Any) -> pd.Series:
    return pd.Series(values).map(normalize_label_value).reset_index(drop=True)


def normalize_classification_labels(y_true: Any, y_pred: Any) -> Tuple[pd.Series, pd.Series]:
    return normalize_classification_series(y_true), normalize_classification_series(y_pred)


def regression_values_frame(y_true: Any, y_pred: Any) -> pd.DataFrame:
    frame = pd.DataFrame(
        {
            "Real": pd.to_numeric(pd.Series(y_true), errors="coerce"),
            "Predito": pd.to_numeric(pd.Series(y_pred), errors="coerce"),
        }
    ).dropna().reset_index(drop=True)
    if frame.empty:
        raise ValueError("Os valores reais e preditos nao puderam ser convertidos para numeros.")
    return frame


def classification_metrics(y_true: pd.Series, y_pred: np.ndarray) -> Dict[str, float]:
    y_true_labels, y_pred_labels = normalize_classification_labels(y_true, y_pred)
    return {
        "Acuracia": accuracy_score(y_true_labels, y_pred_labels),
        "Acuracia balanceada": balanced_accuracy_score(y_true_labels, y_pred_labels),
        "Precisao macro": precision_score(y_true_labels, y_pred_labels, average="macro", zero_division=0),
        "Recall macro": recall_score(y_true_labels, y_pred_labels, average="macro", zero_division=0),
        "F1 macro": f1_score(y_true_labels, y_pred_labels, average="macro", zero_division=0),
    }


def regression_metrics(y_true: pd.Series, y_pred: np.ndarray) -> Dict[str, float]:
    values = regression_values_frame(y_true, y_pred)
    mse = mean_squared_error(values["Real"], values["Predito"])
    return {
        "MAE": mean_absolute_error(values["Real"], values["Predito"]),
        "RMSE": float(np.sqrt(mse)),
        "R2": r2_score(values["Real"], values["Predito"]),
    }


def build_confusion_matrix(y_true: pd.Series, y_pred: np.ndarray) -> go.Figure:
    y_true_labels, y_pred_labels = normalize_classification_labels(y_true, y_pred)
    labels = sorted(pd.unique(pd.concat([y_true_labels, y_pred_labels])), key=lambda item: str(item))
    label_text = [str(label) for label in labels]
    cm = confusion_matrix(y_true_labels, y_pred_labels, labels=labels)
    text = [[str(value) for value in row] for row in cm]
    fig = go.Figure(
        data=go.Heatmap(
            z=cm,
            x=label_text,
            y=label_text,
            colorscale="Blues",
            text=text,
            texttemplate="%{text}",
            hovertemplate="Real: %{y}<br>Predito: %{x}<br>Total: %{z}<extra></extra>",
        )
    )
    fig.update_layout(
        title="Matriz de confusao",
        xaxis_title="Classe predita",
        yaxis_title="Classe real",
        xaxis=dict(type="category", categoryorder="array", categoryarray=label_text),
        yaxis=dict(
            type="category",
            categoryorder="array",
            categoryarray=label_text,
            autorange="reversed",
        ),
        annotations=[
            dict(
                text="Diagonal principal = acertos",
                xref="paper",
                yref="paper",
                x=0,
                y=1.08,
                showarrow=False,
                align="left",
                font=dict(size=12, color="#5f6b7a"),
            )
        ],
        height=460,
        margin=dict(l=30, r=20, t=60, b=30),
    )
    return fig


def build_classification_bar(y_true: pd.Series, y_pred: np.ndarray) -> go.Figure:
    y_true_labels, y_pred_labels = normalize_classification_labels(y_true, y_pred)
    real_counts = y_true_labels.rename("Classe").value_counts().rename("Real")
    pred_counts = y_pred_labels.rename("Classe").value_counts().rename("Predito")
    counts = pd.concat([real_counts, pred_counts], axis=1).fillna(0).reset_index()
    counts = counts.rename(columns={"index": "Classe"})
    long_counts = counts.melt(id_vars="Classe", var_name="Tipo", value_name="Total")
    fig = px.bar(
        long_counts,
        x="Classe",
        y="Total",
        color="Tipo",
        barmode="group",
        title="Distribuicao real x predita",
        color_discrete_map={"Real": "#087f8c", "Predito": "#b46800"},
    )
    fig.update_layout(height=420, margin=dict(l=30, r=20, t=60, b=30))
    return fig


def build_classification_line(y_true: pd.Series, y_pred: np.ndarray) -> go.Figure:
    y_true_labels, y_pred_labels = normalize_classification_labels(y_true, y_pred)
    hits = (y_true_labels.values == y_pred_labels.values).astype(float)
    window = max(5, min(50, len(hits)))
    line_df = pd.DataFrame(
        {
            "Registro": np.arange(1, len(hits) + 1),
            "Acuracia acumulada": pd.Series(hits).expanding().mean(),
            f"Acuracia movel ({window})": pd.Series(hits).rolling(window=window, min_periods=1).mean(),
        }
    ).head(250)
    fig = px.line(
        line_df,
        x="Registro",
        y=["Acuracia acumulada", f"Acuracia movel ({window})"],
        title="Evolucao da acuracia na amostra",
        color_discrete_map={"Acuracia acumulada": "#087f8c", f"Acuracia movel ({window})": "#2457c5"},
    )
    fig.update_yaxes(range=[0, 1], tickformat=".0%")
    fig.update_layout(height=420, margin=dict(l=30, r=20, t=60, b=30), legend_title_text="")
    return fig


def build_scatter_plot(
    X_raw: pd.DataFrame,
    y_true: Optional[pd.Series],
    y_pred: np.ndarray,
    problem_type: str,
) -> Optional[go.Figure]:
    numeric_columns = X_raw.select_dtypes(include=[np.number]).columns.tolist()

    if problem_type == "regression" and y_true is not None:
        scatter_df = regression_values_frame(y_true, y_pred)
        fig = px.scatter(
            scatter_df,
            x="Real",
            y="Predito",
            trendline="ols",
            title="Dispersao: valor real x valor predito",
            color_discrete_sequence=["#087f8c"],
        )
        fig.add_shape(
            type="line",
            x0=scatter_df["Real"].min(),
            y0=scatter_df["Real"].min(),
            x1=scatter_df["Real"].max(),
            y1=scatter_df["Real"].max(),
            line=dict(color="#b46800", dash="dash"),
        )
        fig.update_layout(height=460, margin=dict(l=30, r=20, t=60, b=30))
        return fig

    if len(numeric_columns) >= 2:
        scatter_df = X_raw[[numeric_columns[0], numeric_columns[1]]].copy()
        scatter_df["Predito"] = pd.Series(y_pred).astype(str)
        if y_true is not None:
            scatter_df["Real"] = pd.Series(y_true).astype(str).values
            symbol = "Real"
        else:
            symbol = None
        fig = px.scatter(
            scatter_df,
            x=numeric_columns[0],
            y=numeric_columns[1],
            color="Predito",
            symbol=symbol,
            title=f"Dispersao: {numeric_columns[0]} x {numeric_columns[1]}",
        )
        fig.update_layout(height=460, margin=dict(l=30, r=20, t=60, b=30))
        return fig

    return None


def extract_binary_scores(
    probabilities: Optional[np.ndarray],
    decision_scores: Optional[np.ndarray],
    classes: List[Any],
    positive_label: Any,
) -> Optional[np.ndarray]:
    normalized_classes = [normalize_label_value(class_value) for class_value in classes]
    normalized_positive = normalize_label_value(positive_label)

    if probabilities is not None:
        probabilities = np.asarray(probabilities)
        if probabilities.ndim == 1:
            return probabilities
        if probabilities.shape[1] == 1:
            return probabilities[:, 0]
        if normalized_classes and normalized_positive in normalized_classes:
            return probabilities[:, normalized_classes.index(normalized_positive)]
        return probabilities[:, 1]

    if decision_scores is not None:
        decision_scores = np.asarray(decision_scores)
        if decision_scores.ndim == 1:
            return decision_scores
        if decision_scores.shape[1] == 1:
            return decision_scores[:, 0]
        if normalized_classes and normalized_positive in normalized_classes:
            return decision_scores[:, normalized_classes.index(normalized_positive)]
        return decision_scores[:, 1]

    return None


def build_binary_roc_pr(
    y_true: pd.Series,
    probabilities: Optional[np.ndarray],
    decision_scores: Optional[np.ndarray],
    classes: List[Any],
    positive_label: Any,
) -> Tuple[Optional[go.Figure], Optional[go.Figure], str]:
    scores = extract_binary_scores(probabilities, decision_scores, classes, positive_label)
    if scores is None:
        return None, None, "O modelo nao retornou probabilidades nem pontuacoes de decisao."

    y_true_labels = normalize_classification_series(y_true)
    normalized_positive = normalize_label_value(positive_label)
    y_binary = (y_true_labels.values == normalized_positive).astype(int)
    if len(np.unique(y_binary)) < 2:
        return None, None, "A amostra precisa conter exemplos positivos e negativos para gerar ROC e Precision-Recall."

    fpr, tpr, _ = roc_curve(y_binary, scores)
    roc_auc = auc(fpr, tpr)
    precision, recall, _ = precision_recall_curve(y_binary, scores)
    avg_precision = average_precision_score(y_binary, scores)

    roc_fig = go.Figure()
    roc_fig.add_trace(go.Scatter(x=fpr, y=tpr, mode="lines", name=f"AUC = {roc_auc:.3f}"))
    roc_fig.add_trace(
        go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Referencia", line=dict(dash="dash"))
    )
    roc_fig.update_layout(
        title="ROC curve",
        xaxis_title="Falso positivo",
        yaxis_title="Verdadeiro positivo",
        height=420,
        margin=dict(l=30, r=20, t=60, b=30),
    )

    pr_fig = go.Figure()
    pr_fig.add_trace(
        go.Scatter(x=recall, y=precision, mode="lines", name=f"AP = {avg_precision:.3f}")
    )
    pr_fig.update_layout(
        title="Precision-Recall curve",
        xaxis_title="Recall",
        yaxis_title="Precisao",
        height=420,
        margin=dict(l=30, r=20, t=60, b=30),
    )

    return roc_fig, pr_fig, ""


def build_multiclass_roc_pr(
    y_true: pd.Series,
    probabilities: Optional[np.ndarray],
    model_classes: List[Any],
) -> Tuple[Optional[go.Figure], Optional[go.Figure], str]:
    if probabilities is None:
        return None, None, "Para varias classes, ROC e Precision-Recall precisam de predict_proba."

    probabilities = np.asarray(probabilities)
    if probabilities.ndim != 2 or probabilities.shape[1] < 2:
        return None, None, "As probabilidades retornadas nao possuem colunas suficientes."

    y_true_labels = normalize_classification_series(y_true)
    classes = (
        [normalize_label_value(class_value) for class_value in model_classes]
        if model_classes and len(model_classes) == probabilities.shape[1]
        else safe_unique(y_true_labels)
    )
    if len(classes) != probabilities.shape[1]:
        return None, None, "Nao foi possivel alinhar as classes do alvo com as probabilidades do modelo."

    y_bin = label_binarize(y_true_labels, classes=classes)
    if y_bin.shape[1] < 2:
        return None, None, "A amostra precisa conter pelo menos duas classes."

    max_classes_to_plot = min(6, len(classes))
    roc_fig = go.Figure()
    pr_fig = go.Figure()

    for idx, class_label in enumerate(classes[:max_classes_to_plot]):
        if len(np.unique(y_bin[:, idx])) < 2:
            continue
        fpr, tpr, _ = roc_curve(y_bin[:, idx], probabilities[:, idx])
        roc_fig.add_trace(
            go.Scatter(x=fpr, y=tpr, mode="lines", name=f"{class_label} AUC {auc(fpr, tpr):.3f}")
        )
        precision, recall, _ = precision_recall_curve(y_bin[:, idx], probabilities[:, idx])
        pr_fig.add_trace(
            go.Scatter(
                x=recall,
                y=precision,
                mode="lines",
                name=f"{class_label} AP {average_precision_score(y_bin[:, idx], probabilities[:, idx]):.3f}",
            )
        )

    roc_fig.add_trace(
        go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Referencia", line=dict(dash="dash"))
    )
    roc_fig.update_layout(
        title="ROC curve por classe",
        xaxis_title="Falso positivo",
        yaxis_title="Verdadeiro positivo",
        height=420,
        margin=dict(l=30, r=20, t=60, b=30),
    )
    pr_fig.update_layout(
        title="Precision-Recall curve por classe",
        xaxis_title="Recall",
        yaxis_title="Precisao",
        height=420,
        margin=dict(l=30, r=20, t=60, b=30),
    )
    return roc_fig, pr_fig, ""


def build_regression_line(y_true: pd.Series, y_pred: np.ndarray) -> go.Figure:
    line_df = regression_values_frame(y_true, y_pred)
    line_df.insert(0, "Registro", np.arange(1, len(line_df) + 1))
    line_df = line_df.head(250)
    fig = px.line(
        line_df,
        x="Registro",
        y=["Real", "Predito"],
        title="Linha de acompanhamento: real x predito",
        color_discrete_map={"Real": "#087f8c", "Predito": "#2457c5"},
    )
    fig.update_layout(height=420, margin=dict(l=30, r=20, t=60, b=30), legend_title_text="")
    return fig


def build_regression_bar(y_true: pd.Series, y_pred: np.ndarray) -> go.Figure:
    values = regression_values_frame(y_true, y_pred)
    residuals = values["Real"].values - values["Predito"].values
    residual_df = pd.DataFrame({"Erro": residuals})
    fig = px.histogram(
        residual_df,
        x="Erro",
        nbins=30,
        title="Distribuicao dos erros",
        color_discrete_sequence=["#b46800"],
    )
    fig.update_layout(height=420, margin=dict(l=30, r=20, t=60, b=30))
    return fig


def build_learning_curve(
    model: Any,
    X_used: pd.DataFrame,
    y_true: pd.Series,
    problem_type: str,
    seed: int,
) -> Tuple[Optional[go.Figure], str]:
    predictor = find_predictor(model)
    if predictor is None or not hasattr(predictor, "fit"):
        return None, "O modelo carregado nao possui metodo fit para recalcular curva de aprendizado."
    if len(X_used) < 20:
        return None, "Use pelo menos 20 registros para uma curva de aprendizado mais estavel."

    try:
        estimator = clone(predictor)
    except Exception:
        estimator = predictor

    try:
        if problem_type == "classification":
            class_counts = pd.Series(y_true).value_counts()
            min_class_count = int(class_counts.min()) if not class_counts.empty else 0
            n_splits = min(5, min_class_count)
            if n_splits < 2:
                return None, "Cada classe precisa aparecer pelo menos 2 vezes na amostra."
            cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
            scoring = "accuracy"
            score_label = "Acuracia"
        else:
            n_splits = min(5, len(X_used))
            if n_splits < 2:
                return None, "A amostra precisa ter pelo menos 2 registros."
            cv = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
            scoring = "r2"
            score_label = "R2"

        train_sizes, train_scores, validation_scores = learning_curve(
            estimator,
            X_used,
            y_true,
            train_sizes=np.linspace(0.2, 1.0, 5),
            cv=cv,
            scoring=scoring,
            n_jobs=None,
            error_score="raise",
        )
        curve_df = pd.DataFrame(
            {
                "Tamanho do treino": train_sizes,
                "Treino": np.mean(train_scores, axis=1),
                "Validacao": np.mean(validation_scores, axis=1),
            }
        )
        fig = px.line(
            curve_df,
            x="Tamanho do treino",
            y=["Treino", "Validacao"],
            markers=True,
            title=f"Curva de aprendizado ({score_label})",
            color_discrete_map={"Treino": "#087f8c", "Validacao": "#2457c5"},
        )
        fig.update_layout(height=420, margin=dict(l=30, r=20, t=60, b=30), legend_title_text="")
        return fig, ""
    except Exception as exc:
        return None, f"Nao foi possivel calcular a curva de aprendizado: {exc}"


def dataframe_to_csv_bytes(df: pd.DataFrame) -> bytes:
    return df.to_csv(index=False).encode("utf-8-sig")


def render_model_summary(model: Any, model_name: str) -> None:
    predictor = find_predictor(model)
    final_estimator = get_final_estimator(predictor or model)
    model_features = get_model_features(model)
    model_classes = get_model_classes(model)
    st.markdown('<div class="panel">', unsafe_allow_html=True)
    st.subheader("Modelo carregado")
    st.write(f"Arquivo: `{model_name}`")
    if isinstance(model, dict):
        st.write("Formato salvo: `dicionario com metadados`")
        with st.expander("Ver chaves encontradas no arquivo"):
            st.write([str(key) for key in model.keys()])
    st.write(f"Modelo detectado: `{type(final_estimator).__name__}`")
    if model_features:
        st.write(f"Variaveis esperadas: `{len(model_features)}`")
        with st.expander("Ver variaveis esperadas pelo modelo"):
            st.write(model_features)
    if model_classes:
        st.write(f"Classes conhecidas: `{len(model_classes)}`")
        st.write([str(item) for item in model_classes])
    st.markdown("</div>", unsafe_allow_html=True)


def render_dataset_summary(df: pd.DataFrame, dataset_name: str) -> None:
    st.markdown('<div class="panel">', unsafe_allow_html=True)
    st.subheader("Dataset carregado")
    c1, c2, c3 = st.columns(3)
    c1.metric("Registros", f"{len(df):,}".replace(",", "."))
    c2.metric("Colunas", str(len(df.columns)))
    c3.metric("Valores ausentes", f"{int(df.isna().sum().sum()):,}".replace(",", "."))
    st.write(f"Arquivo: `{dataset_name}`")
    with st.expander("Previa do dataset"):
        st.dataframe(df.head(50), use_container_width=True)
    st.markdown("</div>", unsafe_allow_html=True)


def render_input_panel() -> Tuple[Optional[Any], Optional[str], Optional[pd.DataFrame], Optional[str]]:
    model = None
    model_name = None
    df = None
    dataset_name = None

    with st.sidebar:
        st.header("Arquivos")
        model_source = st.radio(
            "Como deseja escolher o modelo?",
            ["Upload do arquivo", "Caminho local"],
            horizontal=False,
        )

        if model_source == "Upload do arquivo":
            uploaded_model = st.file_uploader(
                "Modelo treinado",
                type=["joblib", "pkl", "pickle"],
                help="Envie o arquivo do modelo treinado, por exemplo modelo_preventivo_licencas.joblib.",
            )
            if uploaded_model is not None:
                try:
                    model = load_model_from_bytes(uploaded_model.getvalue(), uploaded_model.name)
                    model_name = uploaded_model.name
                except Exception as exc:
                    st.error(f"Nao foi possivel carregar o modelo: {friendly_model_error(exc)}")
        else:
            model_path = st.text_input(
                "Caminho do modelo no computador",
                placeholder=r"C:\Users\...\modelo_preventivo_licencas.joblib",
            )
            if model_path:
                if os.path.exists(model_path):
                    try:
                        model = load_model_from_path(model_path)
                        model_name = os.path.basename(model_path)
                    except Exception as exc:
                        st.error(f"Nao foi possivel carregar o modelo: {friendly_model_error(exc)}")
                else:
                    st.warning("Caminho nao encontrado neste computador.")

        uploaded_dataset = st.file_uploader(
            "Dataset para teste",
            type=["csv", "xlsx", "xls", "parquet"],
            help="O dataset precisa conter as colunas usadas pelo modelo e, idealmente, a coluna alvo.",
        )
        if uploaded_dataset is not None:
            try:
                df = load_dataset(uploaded_dataset.getvalue(), uploaded_dataset.name)
                dataset_name = uploaded_dataset.name
            except Exception as exc:
                st.error(f"Nao foi possivel carregar o dataset: {exc}")

    return model, model_name, df, dataset_name


def render_setup(
    model: Any,
    df: pd.DataFrame,
) -> Dict[str, Any]:
    st.subheader("Configuracao do teste")
    columns = [str(col) for col in df.columns]
    target_options = ["Sem coluna alvo: apenas gerar previsoes"] + columns
    guessed_index = guess_target_column(columns) + 1
    target_choice = st.selectbox("Coluna alvo/resultado real", target_options, index=guessed_index)

    target_column = None if target_choice.startswith("Sem coluna alvo") else target_choice
    feature_candidates = [col for col in columns if col != target_column]
    expected_features = get_model_features(model)
    expected_available = [col for col in expected_features if col in feature_candidates]
    default_features = expected_available if expected_available else feature_candidates

    selected_features = st.multiselect(
        "Colunas usadas como entrada do modelo",
        feature_candidates,
        default=default_features,
        help="Use as mesmas variaveis que o modelo recebeu no treinamento.",
    )

    c1, c2, c3 = st.columns(3)
    with c1:
        reserve_percentage = st.slider(
            "Reserva aleatoria do dataset (%)",
            min_value=1,
            max_value=100,
            value=15,
            step=1,
            help="Exemplo: 15% de 10.000 registros cria uma reserva de 1.500 registros sorteados.",
        )
    with c2:
        execution_percentage = st.slider(
            "Fatia da reserva usada agora (%)",
            min_value=1,
            max_value=100,
            value=100,
            step=1,
            help="Depois da reserva criada, escolha quanto dela entra na verificacao atual.",
        )
    with c3:
        seed = st.number_input(
            "Semente do sorteio",
            min_value=0,
            max_value=999999,
            value=42,
            step=1,
            help="Mantem o sorteio reproduzivel sem usar registros sequenciais.",
        )

    c4, c5, c6 = st.columns(3)
    with c4:
        problem_choice = st.selectbox(
            "Tipo de avaliacao",
            ["Automatico", "Classificacao", "Regressao"],
            help="Use classificacao para matriz de confusao, ROC e Precision-Recall.",
        )
    with c5:
        feature_mode = st.selectbox(
            "Preparo das variaveis",
            ["Automatico", "Original", "Preparado automaticamente"],
            help="Automatico tenta primeiro as colunas originais. Se falhar, preenche ausentes e codifica categorias simples.",
        )
    with c6:
        calculate_learning = st.checkbox(
            "Calcular curva de aprendizado",
            value=True,
            help="Pode levar mais tempo porque reavalia o modelo em partes da amostra.",
        )

    y_reference = df[target_column] if target_column else None
    problem_type = infer_problem_type(y_reference, model, problem_choice)

    positive_label = None
    if target_column and problem_type == "classification":
        unique_labels = safe_unique(df[target_column])
        if len(unique_labels) == 2:
            positive_label = st.selectbox(
                "Classe positiva para ROC e Precision-Recall",
                unique_labels,
                index=1,
                format_func=lambda item: str(item),
            )

    reserve = sample_dataframe(df, reserve_percentage, int(seed))
    execution = sample_dataframe(reserve, execution_percentage, int(seed) + 17)
    discarded_rows = len(df) - len(reserve)

    st.markdown(
        f"""
        <div class="status-chip">
            Reserva: <strong>{len(reserve):,}</strong> registros
            &nbsp;|&nbsp; Execucao: <strong>{len(execution):,}</strong>
            &nbsp;|&nbsp; Descartados: <strong>{discarded_rows:,}</strong>
        </div>
        """.replace(",", "."),
        unsafe_allow_html=True,
    )

    with st.expander("Ver amostra que sera usada"):
        st.dataframe(execution.head(100), use_container_width=True)
        st.download_button(
            "Baixar amostra selecionada",
            data=dataframe_to_csv_bytes(execution),
            file_name="amostra_teste_selecionada.csv",
            mime="text/csv",
        )

    return {
        "target_column": target_column,
        "selected_features": selected_features,
        "reserve_percentage": reserve_percentage,
        "execution_percentage": execution_percentage,
        "seed": int(seed),
        "problem_choice": problem_choice,
        "problem_type": problem_type,
        "feature_mode": feature_mode,
        "positive_label": positive_label,
        "calculate_learning": calculate_learning,
        "reserve_df": reserve,
        "execution_df": execution,
    }


def run_test(model: Any, config: Dict[str, Any]) -> Dict[str, Any]:
    test_df = config["execution_df"].copy()
    selected_features = config["selected_features"]
    target_column = config["target_column"]
    problem_type = config["problem_type"]

    if not selected_features:
        raise ValueError("Selecione pelo menos uma coluna de entrada para o modelo.")
    if test_df.empty:
        raise ValueError("A amostra selecionada esta vazia.")

    X_raw = test_df[selected_features].copy()
    y_true = test_df[target_column].copy() if target_column else None

    if y_true is not None:
        valid_mask = y_true.notna()
        X_raw = X_raw.loc[valid_mask].reset_index(drop=True)
        y_true = y_true.loc[valid_mask].reset_index(drop=True)
        test_df = test_df.loc[valid_mask].reset_index(drop=True)

    bundle = predict_with_fallback(model, X_raw, config["feature_mode"])
    result_df = test_df.copy()
    result_df["valor_predito_modelo"] = bundle.predictions

    if y_true is not None:
        result_df["valor_real"] = y_true
        if problem_type == "classification":
            y_true_labels, y_pred_labels = normalize_classification_labels(y_true, bundle.predictions)
            result_df["acertou"] = y_true_labels.values == y_pred_labels.values
        else:
            result_df["acertou"] = y_true.astype(str).values == pd.Series(bundle.predictions).astype(str).values

    if bundle.probabilities is not None and bundle.probabilities.ndim == 2:
        result_df["confianca_modelo"] = bundle.probabilities.max(axis=1)

    return {
        "result_df": result_df,
        "X_raw": X_raw,
        "X_used": bundle.X_used,
        "y_true": y_true,
        "y_pred": bundle.predictions,
        "y_true_labels": normalize_classification_series(y_true) if y_true is not None and problem_type == "classification" else None,
        "y_pred_labels": normalize_classification_series(bundle.predictions) if problem_type == "classification" else None,
        "probabilities": bundle.probabilities,
        "decision_scores": bundle.decision_scores,
        "feature_mode_used": bundle.feature_mode_used,
        "errors": bundle.errors,
        "problem_type": problem_type,
        "positive_label": config["positive_label"],
        "calculate_learning": config["calculate_learning"],
        "seed": config["seed"],
    }


def render_metrics(result: Dict[str, Any]) -> None:
    y_true = result["y_true"]
    y_pred = result["y_pred"]
    problem_type = result["problem_type"]

    if y_true is None:
        st.info("Sem coluna alvo, o MVP gerou previsoes, mas nao calcula metricas de qualidade.")
        return

    metrics = (
        classification_metrics(y_true, y_pred)
        if problem_type == "classification"
        else regression_metrics(y_true, y_pred)
    )
    metric_columns = st.columns(len(metrics))
    for col, (name, value) in zip(metric_columns, metrics.items()):
        col.metric(name, metric_value(float(value)))


def render_charts(model: Any, result: Dict[str, Any]) -> None:
    y_true = result["y_true"]
    y_pred = result["y_pred"]
    X_raw = result["X_raw"]
    problem_type = result["problem_type"]
    probabilities = result["probabilities"]
    decision_scores = result["decision_scores"]

    if y_true is None:
        scatter_fig = build_scatter_plot(X_raw, None, y_pred, "prediction")
        bar_df = pd.Series(y_pred).astype(str).value_counts().rename_axis("Predicao").reset_index(name="Total")
        bar_fig = px.bar(
            bar_df,
            x="Predicao",
            y="Total",
            title="Distribuicao das previsoes",
            color_discrete_sequence=["#087f8c"],
        )
        c1, c2 = st.columns(2)
        with c1:
            render_chart_note(
                "predicao sem coluna alvo real",
                "mostra quais classes ou valores o modelo mais esta prevendo.",
                "nao mede qualidade, porque nao existe valor real para comparar.",
            )
        c1.plotly_chart(bar_fig, use_container_width=True)
        if scatter_fig is not None:
            with c2:
                render_chart_note(
                    "exploracao visual quando existem pelo menos duas variaveis numericas",
                    "mostra como as previsoes se distribuem em duas variaveis de entrada.",
                    "nao substitui metricas de validacao.",
                )
            c2.plotly_chart(scatter_fig, use_container_width=True)
        else:
            c2.info("Scatter plot precisa de pelo menos duas colunas numericas.")
        return

    if problem_type == "classification":
        y_true_chart = result.get("y_true_labels")
        y_pred_chart = result.get("y_pred_labels")
        if y_true_chart is None:
            y_true_chart = normalize_classification_series(y_true)
        if y_pred_chart is None:
            y_pred_chart = normalize_classification_series(y_pred)

        tabs = st.tabs(
            [
                "Matriz",
                "Dispersao",
                "Barras",
                "Linha",
                "ROC",
                "Precision-Recall",
                "Aprendizado",
            ]
        )
        with tabs[0]:
            render_chart_note(
                "modelos de classificacao com coluna alvo real",
                "a diagonal principal mostra acertos; fora da diagonal ficam os erros.",
                "em bases desbalanceadas, olhe tambem F1 macro e Precision-Recall.",
            )
            st.plotly_chart(build_confusion_matrix(y_true_chart, y_pred_chart), use_container_width=True)
        with tabs[1]:
            render_chart_note(
                "classificacao com variaveis numericas interpretaveis",
                "cada ponto e um registro; cor e a classe predita e o simbolo e a classe real.",
                "se as primeiras variaveis numericas forem codificacoes ou IDs, este grafico pode parecer ruim mesmo quando o modelo nao e.",
            )
            scatter_fig = build_scatter_plot(X_raw, y_true_chart, y_pred_chart, problem_type)
            if scatter_fig is not None:
                st.plotly_chart(scatter_fig, use_container_width=True)
            else:
                st.info("Scatter plot precisa de pelo menos duas colunas numericas.")
        with tabs[2]:
            render_chart_note(
                "classificacao, principalmente para verificar desbalanceamento e vies de predicao",
                "compara quantas classes existem no real e quantas o modelo previu.",
                "este grafico mostra distribuicao; ele nao mede acerto registro a registro.",
            )
            st.plotly_chart(build_classification_bar(y_true_chart, y_pred_chart), use_container_width=True)
        with tabs[3]:
            render_chart_note(
                "classificacao com amostra aleatoria ou registros ordenados",
                "mostra se a acuracia se estabiliza conforme mais registros entram na validacao.",
                "como a amostra pode ser aleatoria, a ordem dos registros nao deve ser lida como linha do tempo.",
            )
            st.plotly_chart(build_classification_line(y_true_chart, y_pred_chart), use_container_width=True)
        labels = sorted(pd.unique(y_true_chart), key=lambda item: str(item))
        model_classes = get_model_classes(model)
        if len(labels) == 2:
            positive = (
                normalize_label_value(result["positive_label"])
                if result["positive_label"] is not None
                else labels[-1]
            )
            roc_fig, pr_fig, message = build_binary_roc_pr(
                y_true_chart,
                probabilities,
                decision_scores,
                model_classes,
                positive,
            )
        else:
            roc_fig, pr_fig, message = build_multiclass_roc_pr(y_true_chart, probabilities, model_classes)

        with tabs[4]:
            render_chart_note(
                "classificacao binaria ou multiclasse com probabilidades ou pontuacao de decisao",
                "quanto mais a curva sobe para o canto superior esquerdo, melhor a separacao entre classes.",
                "em classes muito desbalanceadas, Precision-Recall costuma ser mais informativo.",
            )
            if roc_fig is not None:
                st.plotly_chart(roc_fig, use_container_width=True)
            else:
                st.info(message)
        with tabs[5]:
            render_chart_note(
                "classificacao com classe positiva importante, especialmente base desbalanceada",
                "mostra a troca entre precisao e recall para diferentes limites de decisao.",
                "se o modelo nao tiver predict_proba ou decision_function, este grafico pode nao estar disponivel.",
            )
            if pr_fig is not None:
                st.plotly_chart(pr_fig, use_container_width=True)
            else:
                st.info(message)
        with tabs[6]:
            render_chart_note(
                "classificacao quando o modelo pode ser reavaliado em partes da amostra",
                "compara desempenho em treino e validacao; distancia grande sugere overfitting.",
                "esta curva recalcula o modelo na amostra selecionada e pode demorar.",
            )
            if result["calculate_learning"]:
                curve_fig, message = build_learning_curve(
                    model,
                    result["X_used"],
                    y_true_chart,
                    problem_type,
                    result["seed"],
                )
                if curve_fig is not None:
                    st.plotly_chart(curve_fig, use_container_width=True)
                else:
                    st.info(message)
            else:
                st.info("Curva de aprendizado desativada nesta execucao.")

    else:
        tabs = st.tabs(["Dispersao", "Barras", "Linha", "Aprendizado"])
        with tabs[0]:
            render_chart_note(
                "modelos de regressao com valor real numerico",
                "pontos perto da diagonal indicam previsoes proximas do valor real.",
                "se o problema for classificacao, use matriz de confusao, ROC e Precision-Recall.",
            )
            scatter_fig = build_scatter_plot(X_raw, y_true, y_pred, problem_type)
            if scatter_fig is not None:
                st.plotly_chart(scatter_fig, use_container_width=True)
        with tabs[1]:
            render_chart_note(
                "regressao, para analisar erros/residuos",
                "erros perto de zero indicam previsoes mais proximas do valor real.",
                "nao e indicado para classificacao.",
            )
            st.plotly_chart(build_regression_bar(y_true, y_pred), use_container_width=True)
        with tabs[2]:
            render_chart_note(
                "regressao com registros em ordem natural ou temporal",
                "linhas proximas indicam que valor real e predito acompanham o mesmo movimento.",
                "se a amostra foi sorteada aleatoriamente, leia como comparacao visual, nao como tendencia no tempo.",
            )
            st.plotly_chart(build_regression_line(y_true, y_pred), use_container_width=True)
        with tabs[3]:
            render_chart_note(
                "regressao quando o modelo pode ser reavaliado em partes da amostra",
                "mostra se o desempenho melhora com mais dados e se ha diferenca entre treino e validacao.",
                "esta curva recalcula o modelo na amostra selecionada e pode demorar.",
            )
            if result["calculate_learning"]:
                curve_fig, message = build_learning_curve(
                    model,
                    result["X_used"],
                    y_true,
                    problem_type,
                    result["seed"],
                )
                if curve_fig is not None:
                    st.plotly_chart(curve_fig, use_container_width=True)
                else:
                    st.info(message)
            else:
                st.info("Curva de aprendizado desativada nesta execucao.")


def render_results(model: Any, result: Dict[str, Any]) -> None:
    st.subheader("Resultado da verificacao")
    st.caption(f"Variaveis usadas pelo modelo nesta execucao: {result['feature_mode_used']}")

    render_metrics(result)

    charts_tab, data_tab, notes_tab = st.tabs(["Graficos", "Dados", "Observacoes"])
    with charts_tab:
        render_charts(model, result)
    with data_tab:
        st.dataframe(result["result_df"], use_container_width=True)
        st.download_button(
            "Baixar resultado completo",
            data=dataframe_to_csv_bytes(result["result_df"]),
            file_name="resultado_validacao_modelo.csv",
            mime="text/csv",
        )
    with notes_tab:
        st.write("O sorteio e feito com amostragem aleatoria, nao sequencial.")
        st.write("A coluna `valor_predito_modelo` contem a resposta gerada pelo modelo.")
        if result["errors"]:
            with st.expander("Tentativas de preparo que falharam antes do acerto"):
                for error in result["errors"]:
                    st.code(error)


def main() -> None:
    configure_page()
    header()
    model, model_name, df, dataset_name = render_input_panel()

    if model is None or df is None:
        c1, c2 = st.columns(2)
        with c1:
            st.markdown('<div class="panel">', unsafe_allow_html=True)
            st.subheader("O que fazer")
            st.write("1. Escolha o modelo treinado em `.joblib` ou `.pkl`.")
            st.write("2. Envie o dataset de validacao.")
            st.write("3. Defina a porcentagem sorteada para teste.")
            st.write("4. Inicie a verificacao e analise os graficos.")
            st.markdown("</div>", unsafe_allow_html=True)
        with c2:
            st.markdown('<div class="panel">', unsafe_allow_html=True)
            st.subheader("Recomendacoes")
            st.write("Use um dataset com a mesma estrutura usada no treinamento.")
            st.write("Inclua a coluna alvo para calcular metricas reais de desempenho.")
            st.write("Mantenha a mesma semente quando quiser repetir o mesmo sorteio.")
            st.markdown("</div>", unsafe_allow_html=True)
        return

    left, right = st.columns([1, 1])
    with left:
        render_model_summary(model, model_name or "modelo")
    with right:
        render_dataset_summary(df, dataset_name or "dataset")

    st.divider()
    config = render_setup(model, df)

    status_placeholder = st.empty()
    run_disabled = not config["selected_features"]
    run_clicked = st.button("Iniciar verificacao do modelo", type="primary", disabled=run_disabled)

    if run_clicked:
        try:
            status_placeholder.info("Pensando nos dados selecionados...")
            time.sleep(0.4)
            status_placeholder.info("Definindo o melhor resultado com o modelo carregado...")
            time.sleep(0.4)
            status_placeholder.info("Entregando resultado e montando visualizacoes...")
            result = run_test(model, config)
            st.session_state["last_result"] = result
            status_placeholder.success("Verificacao concluida.")
        except Exception as exc:
            status_placeholder.error(f"Nao foi possivel concluir a verificacao: {exc}")

    if "last_result" in st.session_state:
        try:
            render_results(model, st.session_state["last_result"])
        except Exception as exc:
            st.error(f"Nao foi possivel montar os resultados na tela: {exc}")


if __name__ == "__main__":
    main()
