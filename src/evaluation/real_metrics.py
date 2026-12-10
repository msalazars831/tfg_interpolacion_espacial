import numpy as np
import pandas as pd

from scipy.stats import pearsonr


# ============================================================
# MÉTRICAS GENERALES
# ============================================================

def calculate_metrics(data):
    """
    Calcula las métricas de evaluación entre observaciones
    reales y predicciones.

    Error = predicción - observación
    """

    if data.empty:
        return {
            "n_observations": 0,
            "MAE": np.nan,
            "RMSE": np.nan,
            "Bias": np.nan,
            "Pearson_r": np.nan,
            "Pearson_pvalue": np.nan
        }

    observed = data["observed"].to_numpy(dtype=float)
    predicted = data["predicted"].to_numpy(dtype=float)

    valid = (
        np.isfinite(observed)
        & np.isfinite(predicted)
    )

    observed = observed[valid]
    predicted = predicted[valid]

    if len(observed) == 0:
        return {
            "n_observations": 0,
            "MAE": np.nan,
            "RMSE": np.nan,
            "Bias": np.nan,
            "Pearson_r": np.nan,
            "Pearson_pvalue": np.nan
        }

    errors = predicted - observed

    if (
        len(observed) >= 2
        and np.std(observed) > 0
        and np.std(predicted) > 0
    ):

        correlation, correlation_p = pearsonr(
            observed,
            predicted
        )

    else:
        correlation = np.nan
        correlation_p = np.nan

    return {
        "n_observations": len(observed),
        "MAE": np.mean(np.abs(errors)),
        "RMSE": np.sqrt(np.mean(errors ** 2)),
        "Bias": np.mean(errors),
        "Pearson_r": correlation,
        "Pearson_pvalue": correlation_p
    }


# ============================================================
# MÉTRICAS AGRUPADAS
# ============================================================

def calculate_grouped_metrics(data, group_columns):
    """
    Calcula las métricas para cada grupo indicado.
    """

    results = []

    for group_values, group in data.groupby(
        group_columns,
        dropna=False
    ):

        if not isinstance(group_values, tuple):
            group_values = (group_values,)

        result = dict(
            zip(group_columns, group_values)
        )

        result.update(
            calculate_metrics(group)
        )

        results.append(result)

    return pd.DataFrame(results)


# ============================================================
# EVALUACIÓN COMPLETA
# ============================================================

def calculate_all_evaluation_metrics(data):
    """
    Calcula las métricas:
        - Globales.
        - Por año.
        - Por mes.
        - Por año y mes.
        - Por estación.
        - Por píxel.
    """

    global_metrics = pd.DataFrame([
        calculate_metrics(data)
    ])

    yearly_metrics = calculate_grouped_metrics(
        data,
        ["year"]
    )

    monthly_metrics = calculate_grouped_metrics(
        data,
        ["month"]
    )

    yearly_monthly_metrics = calculate_grouped_metrics(
        data,
        ["year", "month"]
    )

    station_metrics = calculate_grouped_metrics(
        data,
        ["station_id"]
    )

    pixel_metrics = calculate_grouped_metrics(
        data,
        ["pixel_lat", "pixel_lon"]
    )

    return {
        "global": global_metrics,
        "year": yearly_metrics,
        "month": monthly_metrics,
        "year_month": yearly_monthly_metrics,
        "station": station_metrics,
        "pixel": pixel_metrics
    }