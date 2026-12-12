from itertools import combinations

import numpy as np
import pandas as pd

from scipy.stats import (
    pearsonr,
    ttest_rel,
    f as f_distribution
)

from scipy.spatial import cKDTree
from pyproj import Transformer


MIN_TEMPORAL_OBS = 3
MAX_SPATIAL_PAIRS = 200_000
RANDOM_STATE = 42


# ============================================================
# ALINEACIÓN DE DOS MODELOS
# ============================================================

def prepare_pair(data_a, data_b, coord_decimals=5):
    """
    Alinea dos modelos espacial y temporalmente.

    Solo conserva las observaciones presentes en ambos modelos
    para el mismo píxel y la misma fecha.
    """

    keys = ["lat", "lon", "year", "month"]

    a = data_a[
        keys + ["prediction"]
    ].copy()

    b = data_b[
        keys + ["prediction"]
    ].copy()

    for data in [a, b]:
        data["lat"] = data["lat"].round(coord_decimals)
        data["lon"] = data["lon"].round(coord_decimals)

    a = a.rename(
        columns={"prediction": "prediction_a"}
    )

    b = b.rename(
        columns={"prediction": "prediction_b"}
    )

    return pd.merge(
        a,
        b,
        on=keys,
        how="inner",
        validate="one_to_one"
    )


# ============================================================
# CORRECCIÓN FDR
# ============================================================

def benjamini_hochberg(p_values):
    """
    Aplica la corrección FDR de Benjamini-Hochberg.
    """

    p_values = np.asarray(p_values, dtype=float)

    adjusted = np.full(
        len(p_values),
        np.nan
    )

    valid = np.isfinite(p_values)

    if not valid.any():
        return adjusted

    p = p_values[valid]
    n = len(p)

    order = np.argsort(p)
    ranked_p = p[order]

    adjusted_sorted = (
        ranked_p * n / np.arange(1, n + 1)
    )

    adjusted_sorted = np.minimum.accumulate(
        adjusted_sorted[::-1]
    )[::-1]

    adjusted_sorted = np.clip(
        adjusted_sorted,
        0,
        1
    )

    adjusted_valid = np.empty(n)
    adjusted_valid[order] = adjusted_sorted

    adjusted[valid] = adjusted_valid

    return adjusted


# ============================================================
# MÉTRICAS POR PÍXEL
# ============================================================

def calculate_pixel_metrics(
    merged,
    model_a_name="a",
    model_b_name="b"
):
    """
    Calcula métricas temporales para cada píxel.
    """

    results = []

    for (lat, lon), group in merged.groupby(
        ["lat", "lon"]
    ):

        a = group["prediction_a"].to_numpy(dtype=float)
        b = group["prediction_b"].to_numpy(dtype=float)

        valid = np.isfinite(a) & np.isfinite(b)

        a = a[valid]
        b = b[valid]

        n = len(a)

        if n < MIN_TEMPORAL_OBS:
            continue

        result = {
            "lat": lat,
            "lon": lon,
            "n_observations": n
        }

        # Correlación de Pearson
        if np.std(a) > 0 and np.std(b) > 0:
            corr, corr_p = pearsonr(a, b)
        else:
            corr, corr_p = np.nan, np.nan

        result["pearson_r"] = corr
        result["pearson_pvalue"] = corr_p

        # Test t pareado
        if np.std(a - b) > 0:
            t_stat, t_p = ttest_rel(a, b)
        else:
            t_stat, t_p = 0.0, 1.0

        result[f"mean_{model_a_name}"] = np.mean(a)
        result[f"mean_{model_b_name}"] = np.mean(b)
        result["mean_difference"] = np.mean(a - b)
        result["paired_t_statistic"] = t_stat
        result["paired_t_pvalue"] = t_p

        # Cociente de varianzas y test F
        var_a = np.var(a, ddof=1)
        var_b = np.var(b, ddof=1)

        if var_a > 0 and var_b > 0:

            variance_ratio = var_a / var_b

            df1 = n - 1
            df2 = n - 1

            f_cdf = f_distribution.cdf(
                variance_ratio,
                df1,
                df2
            )

            f_p = min(
                2 * min(f_cdf, 1 - f_cdf),
                1.0
            )

        else:
            variance_ratio = np.nan
            f_p = np.nan

        result[f"variance_{model_a_name}"] = var_a
        result[f"variance_{model_b_name}"] = var_b
        result["variance_ratio"] = variance_ratio
        result["variance_f_pvalue"] = f_p

        # KS sobre series estandarizadas independientemente
        std_a = np.std(a, ddof=1)
        std_b = np.std(b, ddof=1)

        if std_a > 0 and std_b > 0:

            standardized_a = (
                a - np.mean(a)
            ) / std_a

            standardized_b = (
                b - np.mean(b)
            ) / std_b

            # Importación local para mantener las dependencias
            # estadísticas de este módulo agrupadas.
            from scipy.stats import ks_2samp

            ks_stat, ks_p = ks_2samp(
                standardized_a,
                standardized_b
            )

        else:
            ks_stat, ks_p = np.nan, np.nan

        result["ks_statistic"] = ks_stat
        result["ks_pvalue"] = ks_p

        results.append(result)

    metrics = pd.DataFrame(results)

    if metrics.empty:
        return metrics

    # Corrección FDR por separado para cada contraste
    p_columns = [
        "paired_t_pvalue",
        "variance_f_pvalue",
        "ks_pvalue",
        "pearson_pvalue"
    ]

    for column in p_columns:
        metrics[f"{column}_fdr"] = benjamini_hochberg(
            metrics[column].to_numpy()
        )

    return metrics


def summarize_pixel_metrics(metrics):
    """
    Resume las métricas obtenidas para todos los píxeles.
    """

    if metrics.empty:
        return pd.DataFrame()

    result = {
        "n_pixels": len(metrics),
        "mean_pearson_r": metrics["pearson_r"].mean(),
        "median_pearson_r": metrics["pearson_r"].median(),
        "mean_difference": metrics["mean_difference"].mean(),
        "mean_absolute_difference": (
            metrics["mean_difference"].abs().mean()
        ),
        "mean_variance_ratio": metrics["variance_ratio"].mean(),
        "mean_ks_statistic": metrics["ks_statistic"].mean()
    }

    for column in [
        "paired_t_pvalue_fdr",
        "variance_f_pvalue_fdr",
        "ks_pvalue_fdr"
    ]:

        result[f"percentage_significant_{column}"] = (
            metrics[column].lt(0.05).mean() * 100
        )

    return pd.DataFrame([result])


# ============================================================
# MÉTRICAS TEMPORALES
# ============================================================

def calculate_temporal_metrics(
    merged,
    model_a_name="a",
    model_b_name="b"
):
    """
    Compara las series temporales de los promedios espaciales.

    Utiliza exactamente los mismos píxeles comunes y fechas
    para los dos modelos.
    """

    temporal = (
        merged.groupby(
            ["year", "month"],
            as_index=False
        )
        .agg(
            mean_a=("prediction_a", "mean"),
            mean_b=("prediction_b", "mean"),
            n_pixels=("lat", "size")
        )
    )

    a = temporal["mean_a"].to_numpy()
    b = temporal["mean_b"].to_numpy()

    if (
        len(temporal) >= MIN_TEMPORAL_OBS
        and np.std(a) > 0
        and np.std(b) > 0
    ):
        correlation, correlation_p = pearsonr(a, b)
    else:
        correlation, correlation_p = np.nan, np.nan

    # Año decimal
    temporal["decimal_year"] = (
        temporal["year"]
        + (temporal["month"] - 0.5) / 12
    )

    if len(temporal) >= 2:

        slope_a = np.polyfit(
            temporal["decimal_year"],
            temporal["mean_a"],
            1
        )[0]

        slope_b = np.polyfit(
            temporal["decimal_year"],
            temporal["mean_b"],
            1
        )[0]

    else:
        slope_a = np.nan
        slope_b = np.nan

    summary = pd.DataFrame([{
        "n_months": len(temporal),
        f"mean_temporal_{model_a_name}": np.mean(a),
        f"mean_temporal_{model_b_name}": np.mean(b),
        "temporal_pearson_r": correlation,
        "temporal_pearson_pvalue": correlation_p,
        f"trend_{model_a_name}_per_decade": slope_a * 10,
        f"trend_{model_b_name}_per_decade": slope_b * 10,
        "trend_difference_per_decade": (
            (slope_a - slope_b) * 10
        )
    }])

    # Ciclo anual: promedio de los valores espaciales
    # para cada mes, a lo largo de los años.
    annual_cycle = (
        temporal.groupby(
            "month",
            as_index=False
        )
        .agg(
            mean_a=("mean_a", "mean"),
            mean_b=("mean_b", "mean")
        )
    )

    if (
        len(annual_cycle) >= 3
        and annual_cycle["mean_a"].std() > 0
        and annual_cycle["mean_b"].std() > 0
    ):

        annual_corr, annual_p = pearsonr(
            annual_cycle["mean_a"],
            annual_cycle["mean_b"]
        )

    else:
        annual_corr, annual_p = np.nan, np.nan

    summary["annual_cycle_pearson_r"] = annual_corr
    summary["annual_cycle_pearson_pvalue"] = annual_p

    temporal = temporal.rename(
        columns={
            "mean_a": f"mean_{model_a_name}",
            "mean_b": f"mean_{model_b_name}"
        }
    )

    annual_cycle = annual_cycle.rename(
        columns={
            "mean_a": f"mean_{model_a_name}",
            "mean_b": f"mean_{model_b_name}"
        }
    )

    return summary, temporal, annual_cycle


# ============================================================
# MÉTRICAS ESPACIALES
# ============================================================

def calculate_spatial_metrics(
    merged,
    random_state=RANDOM_STATE,
    model_a_name="a",
    model_b_name="b"
):
    """
    Calcula métricas espaciales a partir del promedio temporal
    de cada píxel.

    Las distancias se calculan en kilómetros mediante EPSG:3035.
    """

    spatial = (
        merged.groupby(
            ["lat", "lon"],
            as_index=False
        )
        .agg(
            mean_a=("prediction_a", "mean"),
            mean_b=("prediction_b", "mean")
        )
    )

    if len(spatial) < 3:
        spatial = spatial.rename(
            columns={
                "mean_a": f"mean_{model_a_name}",
                "mean_b": f"mean_{model_b_name}"
            }
        )
        return pd.DataFrame(), spatial

    transformer = Transformer.from_crs(
        "EPSG:4326",
        "EPSG:3035",
        always_xy=True
    )

    x, y = transformer.transform(
        spatial["lon"].to_numpy(),
        spatial["lat"].to_numpy()
    )

    coordinates = np.column_stack(
        [x, y]
    ) / 1000

    values_a = spatial["mean_a"].to_numpy()
    values_b = spatial["mean_b"].to_numpy()

    # --------------------------------------------------------
    # Variabilidad espacial
    # --------------------------------------------------------

    def spatial_summary(values, suffix):

        return {
            f"spatial_mean_{suffix}": np.mean(values),
            f"spatial_std_{suffix}": np.std(values),
            f"spatial_variance_{suffix}": np.var(values),
            f"spatial_min_{suffix}": np.min(values),
            f"spatial_max_{suffix}": np.max(values),
            f"spatial_range_{suffix}": (
                np.max(values) - np.min(values)
            )
        }

    result = {}

    result.update(
        spatial_summary(values_a, model_a_name)
    )
    result.update(
        spatial_summary(values_b, model_b_name)
    )

    if np.std(values_a) > 0 and np.std(values_b) > 0:
        spatial_corr, _ = pearsonr(values_a, values_b)
    else:
        spatial_corr = np.nan

    result["spatial_pearson_r"] = spatial_corr

    # --------------------------------------------------------
    # Suavidad espacial
    # --------------------------------------------------------

    tree = cKDTree(coordinates)

    distances, indices = tree.query(
        coordinates,
        k=2
    )

    nearest_distances = distances[:, 1]
    nearest_indices = indices[:, 1]

    valid = nearest_distances > 0

    smoothness_a = np.mean(
        np.abs(
            values_a[valid] - values_a[nearest_indices[valid]]
        ) / nearest_distances[valid]
    )

    smoothness_b = np.mean(
        np.abs(
            values_b[valid] - values_b[nearest_indices[valid]]
        ) / nearest_distances[valid]
    )

    result[f"smoothness_{model_a_name}_per_km"] = smoothness_a
    result[f"smoothness_{model_b_name}_per_km"] = smoothness_b

    # --------------------------------------------------------
    # Longitud de correlación espacial aproximada
    # --------------------------------------------------------

    rng = np.random.default_rng(random_state)

    n = len(coordinates)
    total_pairs = n * (n - 1) // 2

    if total_pairs > MAX_SPATIAL_PAIRS:

        i = rng.integers(
            0,
            n,
            MAX_SPATIAL_PAIRS
        )

        j = rng.integers(
            0,
            n,
            MAX_SPATIAL_PAIRS
        )

        valid_pairs = i != j

        i = i[valid_pairs]
        j = j[valid_pairs]

    else:
        i, j = np.triu_indices(n, k=1)

    pair_distances = np.linalg.norm(
        coordinates[i] - coordinates[j],
        axis=1
    )

    def estimate_correlation_length(values):

        mean_value = np.mean(values)

        centered = values - mean_value
        variance = np.mean(centered ** 2)

        if variance <= 0:
            return np.nan

        covariance = (
            (values[i] - mean_value)
            * (values[j] - mean_value)
        )

        correlations = covariance / variance

        max_distance = np.percentile(
            pair_distances,
            95
        )

        if max_distance <= 0:
            return np.nan

        bins = np.linspace(
            0,
            max_distance,
            31
        )

        bin_ids = np.digitize(
            pair_distances,
            bins
        )

        distance_means = []
        correlation_means = []

        for bin_id in range(1, len(bins)):

            mask = bin_ids == bin_id

            if mask.sum() < 10:
                continue

            distance_means.append(
                np.mean(pair_distances[mask])
            )

            correlation_means.append(
                np.mean(correlations[mask])
            )

        if len(correlation_means) < 2:
            return np.nan

        threshold = 1 / np.e

        for distance, correlation in zip(
            distance_means,
            correlation_means
        ):

            if correlation <= threshold:
                return distance

        return np.nan

    result[f"correlation_length_{model_a_name}_km"] = (
        estimate_correlation_length(values_a)
    )

    result[f"correlation_length_{model_b_name}_km"] = (
        estimate_correlation_length(values_b)
    )

    spatial = spatial.rename(
        columns={
            "mean_a": f"mean_{model_a_name}",
            "mean_b": f"mean_{model_b_name}"
        }
    )

    return pd.DataFrame([result]), spatial