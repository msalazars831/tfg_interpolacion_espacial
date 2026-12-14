
from pathlib import Path
import re
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import matplotlib.dates as mdates


# ============================================================
# CONFIGURACIÓN
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

INPUT_DIR = (
    BASE_DIR
    / "results"
    / "evaluation"
    / "model_comparison"
)

OUTPUT_DIR = INPUT_DIR / "figures"

VARIABLES = ["tg", "tn", "tx", "rr"]

MODELS = ["rk", "nn", "nn_fe"]

MODEL_LABELS = {
    "rk": "Regression Kriging",
    "nn": "Neural Network",
    "nn_fe": "Neural Network (fixed epochs)"
}

VARIABLE_LABELS = {
    "tg": "Mean temperature",
    "tn": "Minimum temperature",
    "tx": "Maximum temperature",
    "rr": "Precipitation"
}

VARIABLE_UNITS = {
    "tg": "Temperature (°C)",
    "tn": "Temperature (°C)",
    "tx": "Temperature (°C)",
    "rr": "Precipitation (mm)"
}

# Resolución con la que se han redondeado las coordenadas.
COORD_DECIMALS = 5

# Número de puntos por figura de mapa.
MAP_POINT_SIZE = 8

# Formato de las figuras.
FIGURE_DPI = 300
FIGURE_FORMAT = "png"

# Corrección FDR utilizada en pixel_metrics.csv.
# Se buscarán primero las columnas de p-valor ajustado.
P_VALUE_THRESHOLD = 0.05

# Colormap de las figuras.
CMAP_CORRELATION = "RdBu_r"
CMAP_DIFFERENCE = "RdBu_r"
CMAP_VARIANCE = "RdBu_r"
CMAP_SIGNIFICANCE = "viridis"
CMAP_SPATIAL = "viridis"


# ============================================================
# UTILIDADES GENERALES
# ============================================================

def create_output_directories():
    """Crea las carpetas de salida."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    for variable in VARIABLES:
        (OUTPUT_DIR / variable).mkdir(parents=True, exist_ok=True)


def save_figure(fig, filepath):
    """Guarda una figura y libera la memoria."""
    filepath.parent.mkdir(parents=True, exist_ok=True)

    fig.savefig(
        filepath,
        dpi=FIGURE_DPI,
        bbox_inches="tight",
        format=FIGURE_FORMAT
    )

    plt.close(fig)


def read_csv(filepath):
    """Lee un CSV y comprueba que existe."""
    if not filepath.exists():
        warnings.warn(f"File not found: {filepath}")
        return None

    return pd.read_csv(filepath)


def normalize_coordinates(df):
    """Redondea las coordenadas para evitar discrepancias."""
    df = df.copy()

    if "lat" in df.columns:
        df["lat"] = pd.to_numeric(
            df["lat"], errors="coerce"
        ).round(COORD_DECIMALS)

    if "lon" in df.columns:
        df["lon"] = pd.to_numeric(
            df["lon"], errors="coerce"
        ).round(COORD_DECIMALS)

    return df


def find_column(df, candidates, description):
    """
    Devuelve la primera columna existente entre los candidatos.
    """
    for column in candidates:
        if column in df.columns:
            return column

    raise ValueError(
        f"Could not find column for '{description}'. "
        f"Expected one of: {candidates}. "
        f"Available columns: {list(df.columns)}"
    )


def find_metric_column(df, metric):
    """Localiza una métrica a partir de posibles nombres."""

    candidates = {
        "correlation": [
            "pearson_r",
            "pearson_corr",
            "pearson_correlation",
            "correlation",
            "r"
        ],

        "mean_difference": [
            "mean_difference",
            "mean_diff",
            "difference_mean",
            "mean_diff_a_b"
        ],

        "variance_ratio": [
            "variance_ratio",
            "var_ratio",
            "variance_ratio_a_b"
        ],

        "t_pvalue_adj": [
            "t_pvalue_adj",
            "t_pvalue_fdr",
            "t_pvalue_corrected",
            "t_pvalue_bh",
            "t_p_adj",
            "t_pvalue"
        ]
    }

    return find_column(
        df,
        candidates[metric],
        metric
    )


def find_model_mean_column(df, model):
    """
    Localiza la columna que contiene la media de un modelo.

    Se contemplan dos formatos:
      - mean_a / mean_b
      - mean_rk / mean_nn / mean_nn_fe
    """

    candidates = [
        f"mean_{model}",
        f"{model}_mean",
        f"prediction_{model}",
        f"{model}_prediction",
        f"mean_prediction_{model}"
    ]

    return find_column(
        df,
        candidates,
        f"mean prediction of {model}"
    )


def find_pair_mean_columns(df, model_a, model_b):
    """
    Localiza las dos columnas de medias cuando los CSV
    utilizan nombres genéricos mean_a y mean_b.
    """

    try:
        col_a = find_model_mean_column(df, model_a)
        col_b = find_model_mean_column(df, model_b)

        return col_a, col_b

    except ValueError:
        pass

    col_a = find_column(
        df,
        ["mean_a", "mean_model_a", "prediction_a", "model_a_mean"],
        "mean of first model"
    )

    col_b = find_column(
        df,
        ["mean_b", "mean_model_b", "prediction_b", "model_b_mean"],
        "mean of second model"
    )

    return col_a, col_b


def get_comparisons():
    """Genera todas las comparaciones posibles entre modelos."""

    comparisons = []

    for i in range(len(MODELS)):
        for j in range(i + 1, len(MODELS)):
            comparisons.append((MODELS[i], MODELS[j]))

    return comparisons


def get_comparison_directory(variable, model_a, model_b):
    return (
        INPUT_DIR
        / variable
        / f"{model_a}_vs_{model_b}"
    )


def get_comparison_title(variable, model_a, model_b):
    return (
        f"{VARIABLE_LABELS[variable]}: "
        f"{MODEL_LABELS[model_a]} vs "
        f"{MODEL_LABELS[model_b]}"
    )


def add_map_labels(ax):
    """Formato común para los mapas geográficos."""

    ax.set_xlabel("Longitude (°)")
    ax.set_ylabel("Latitude (°)")

    ax.set_xlim(-10, 5)
    ax.set_ylim(35, 45)

    ax.set_aspect("equal", adjustable="box")

    ax.grid(
        True,
        linestyle="--",
        linewidth=0.4,
        alpha=0.35
    )


# ============================================================
# 1. MAPAS DE MÉTRICAS POR PÍXEL
# ============================================================

def plot_pixel_metric_map(
    df,
    variable,
    model_a,
    model_b,
    metric,
    output_path
):
    """
    Representa una métrica calculada en cada píxel.

    Métricas:
      - correlation
      - mean_difference
      - variance_ratio
      - t_pvalue_adj
    """

    df = normalize_coordinates(df)

    required = ["lat", "lon"]

    if not all(col in df.columns for col in required):
        raise ValueError(
            "pixel_metrics.csv must contain lat and lon."
        )

    metric_col = find_metric_column(df, metric)

    df[metric_col] = pd.to_numeric(
        df[metric_col], errors="coerce"
    )

    df = df.dropna(
        subset=["lat", "lon", metric_col]
    )

    if df.empty:
        warnings.warn(
            f"No valid values for {metric} in "
            f"{variable}/{model_a}_vs_{model_b}"
        )
        return

    fig, ax = plt.subplots(figsize=(9, 7))

    values = df[metric_col].to_numpy(dtype=float)

    if metric == "correlation":

        scatter = ax.scatter(
            df["lon"],
            df["lat"],
            c=values,
            cmap=CMAP_CORRELATION,
            vmin=-1,
            vmax=1,
            s=MAP_POINT_SIZE,
            linewidths=0
        )

        colorbar_label = "Pearson correlation"

    elif metric == "mean_difference":

        max_abs = np.nanmax(np.abs(values))

        if not np.isfinite(max_abs) or max_abs == 0:
            max_abs = 1

        scatter = ax.scatter(
            df["lon"],
            df["lat"],
            c=values,
            cmap=CMAP_DIFFERENCE,
            norm=mcolors.TwoSlopeNorm(
                vmin=-max_abs,
                vcenter=0,
                vmax=max_abs
            ),
            s=MAP_POINT_SIZE,
            linewidths=0
        )

        colorbar_label = (
            f"Mean difference ({model_a} - {model_b})"
        )

    elif metric == "variance_ratio":

        # Representamos log2(var_a / var_b).
        # El valor 0 indica igualdad de varianzas.
        positive = values > 0

        df = df.loc[positive].copy()

        if df.empty:
            warnings.warn(
                f"No positive variance ratios in {output_path}"
            )
            plt.close(fig)
            return

        values = np.log2(
            df[metric_col].to_numpy(dtype=float)
        )

        max_abs = np.nanmax(np.abs(values))

        if not np.isfinite(max_abs) or max_abs == 0:
            max_abs = 1

        scatter = ax.scatter(
            df["lon"],
            df["lat"],
            c=values,
            cmap=CMAP_VARIANCE,
            norm=mcolors.TwoSlopeNorm(
                vmin=-max_abs,
                vcenter=0,
                vmax=max_abs
            ),
            s=MAP_POINT_SIZE,
            linewidths=0
        )

        colorbar_label = (
            r"$\log_2(\mathrm{Var}_a/\mathrm{Var}_b)$"
        )

    elif metric == "t_pvalue_adj":

        # 1: diferencia estadísticamente significativa.
        # 0: diferencia no significativa.
        significant = (
            df[metric_col] < P_VALUE_THRESHOLD
        ).astype(int)

        scatter = ax.scatter(
            df["lon"],
            df["lat"],
            c=significant,
            cmap=CMAP_SIGNIFICANCE,
            vmin=0,
            vmax=1,
            s=MAP_POINT_SIZE,
            linewidths=0
        )

        colorbar_label = (
            f"Significant difference (adjusted p < "
            f"{P_VALUE_THRESHOLD})"
        )

        scatter.set_clim(0, 1)

    else:
        raise ValueError(f"Unknown metric: {metric}")

    colorbar = fig.colorbar(
        scatter,
        ax=ax,
        shrink=0.8
    )

    colorbar.set_label(colorbar_label)

    ax.set_title(
        f"{get_comparison_title(variable, model_a, model_b)}\n"
        f"{metric.replace('_', ' ').title()}",
        fontsize=12
    )

    add_map_labels(ax)

    save_figure(fig, output_path)


def generate_pixel_figures(
    variable,
    model_a,
    model_b
):
    """Genera todos los mapas de métricas por píxel."""

    directory = get_comparison_directory(
        variable, model_a, model_b
    )

    filepath = directory / "pixel_metrics.csv"

    df = read_csv(filepath)

    if df is None:
        return

    metrics = [
        "correlation",
        "mean_difference",
        "variance_ratio",
        "t_pvalue_adj"
    ]

    for metric in metrics:

        output_path = (
            OUTPUT_DIR
            / variable
            / "pixel"
            / f"{variable}_{model_a}_vs_{model_b}_{metric}.png"
        )

        try:
            plot_pixel_metric_map(
                df=df,
                variable=variable,
                model_a=model_a,
                model_b=model_b,
                metric=metric,
                output_path=output_path
            )

        except ValueError as error:
            warnings.warn(
                f"Could not generate {metric} map: {error}"
            )


# ============================================================
# 2. FIGURAS DE EVALUACIÓN TEMPORAL
# ============================================================

def create_date_column(df):
    """Construye una fecha a partir de year y month."""

    df = df.copy()

    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"])
        return df

    year_col = find_column(
        df,
        ["year", "año"],
        "year"
    )

    month_col = find_column(
        df,
        ["month", "mes"],
        "month"
    )

    df["date"] = pd.to_datetime(
        dict(
            year=df[year_col],
            month=df[month_col],
            day=15
        )
    )

    return df


def plot_temporal_series(
    df,
    variable,
    model_a,
    model_b,
    output_path
):
    """
    Representa la evolución temporal de la media espacial
    de ambos modelos.
    """

    df = create_date_column(df)

    col_a, col_b = find_pair_mean_columns(
        df, model_a, model_b
    )

    df[col_a] = pd.to_numeric(
        df[col_a], errors="coerce"
    )

    df[col_b] = pd.to_numeric(
        df[col_b], errors="coerce"
    )

    df = df.dropna(
        subset=["date", col_a, col_b]
    ).sort_values("date")

    if df.empty:
        return

    fig, ax = plt.subplots(figsize=(12, 5))

    ax.plot(
        df["date"],
        df[col_a],
        label=MODEL_LABELS[model_a],
        linewidth=1.1
    )

    ax.plot(
        df["date"],
        df[col_b],
        label=MODEL_LABELS[model_b],
        linewidth=1.1
    )

    ax.set_title(
        f"{VARIABLE_LABELS[variable]} - "
        f"Spatial mean through time"
    )

    ax.set_xlabel("Date")
    ax.set_ylabel(VARIABLE_UNITS[variable])

    ax.xaxis.set_major_locator(
        mdates.YearLocator(10)
    )

    ax.xaxis.set_major_formatter(
        mdates.DateFormatter("%Y")
    )

    ax.grid(
        True,
        linestyle="--",
        alpha=0.35
    )

    ax.legend()

    fig.autofmt_xdate()

    save_figure(fig, output_path)


def plot_annual_cycle(
    df,
    variable,
    model_a,
    model_b,
    output_path
):
    """
    Representa el ciclo anual medio de ambos modelos.
    """

    month_col = find_column(
        df,
        ["month", "mes"],
        "month"
    )

    col_a, col_b = find_pair_mean_columns(
        df, model_a, model_b
    )

    df = df.copy()

    df[month_col] = pd.to_numeric(
        df[month_col], errors="coerce"
    )

    df[col_a] = pd.to_numeric(
        df[col_a], errors="coerce"
    )

    df[col_b] = pd.to_numeric(
        df[col_b], errors="coerce"
    )

    df = df.dropna(
        subset=[month_col, col_a, col_b]
    ).sort_values(month_col)

    if df.empty:
        return

    month_names = [
        "Jan", "Feb", "Mar", "Apr",
        "May", "Jun", "Jul", "Aug",
        "Sep", "Oct", "Nov", "Dec"
    ]

    fig, ax = plt.subplots(figsize=(9, 5))

    ax.plot(
        df[month_col],
        df[col_a],
        marker="o",
        linewidth=2,
        label=MODEL_LABELS[model_a]
    )

    ax.plot(
        df[month_col],
        df[col_b],
        marker="o",
        linewidth=2,
        label=MODEL_LABELS[model_b]
    )

    ax.set_xticks(range(1, 13))
    ax.set_xticklabels(month_names)

    ax.set_xlabel("Month")
    ax.set_ylabel(VARIABLE_UNITS[variable])

    ax.set_title(
        f"{VARIABLE_LABELS[variable]} - Annual cycle"
    )

    ax.grid(
        True,
        linestyle="--",
        alpha=0.35
    )

    ax.legend()

    save_figure(fig, output_path)


def generate_temporal_figures(
    variable,
    model_a,
    model_b
):
    """Genera las figuras de evaluación temporal."""

    directory = get_comparison_directory(
        variable, model_a, model_b
    )

    # Serie temporal.
    temporal_df = read_csv(
        directory / "temporal_series.csv"
    )

    if temporal_df is not None:

        output_path = (
            OUTPUT_DIR
            / variable
            / "temporal"
            / f"{variable}_{model_a}_vs_{model_b}_temporal_series.png"
        )

        try:
            plot_temporal_series(
                temporal_df,
                variable,
                model_a,
                model_b,
                output_path
            )

        except ValueError as error:
            warnings.warn(
                f"Could not generate temporal series: {error}"
            )

    # Ciclo anual.
    annual_df = read_csv(
        directory / "annual_cycle.csv"
    )

    if annual_df is not None:

        output_path = (
            OUTPUT_DIR
            / variable
            / "temporal"
            / f"{variable}_{model_a}_vs_{model_b}_annual_cycle.png"
        )

        try:
            plot_annual_cycle(
                annual_df,
                variable,
                model_a,
                model_b,
                output_path
            )

        except ValueError as error:
            warnings.warn(
                f"Could not generate annual cycle: {error}"
            )


# ============================================================
# 3. MAPAS DE DISTRIBUCIÓN ESPACIAL
# ============================================================

def load_spatial_maps(variable):
    """
    Recupera los mapas espaciales de los tres modelos.

    Cada spatial_map.csv contiene las medias temporales
    de los dos modelos de su comparación.

    Se combinan los resultados de las comparaciones para
    obtener un mapa de cada uno de los tres modelos.
    """

    model_maps = {}

    for model_a, model_b in get_comparisons():

        directory = get_comparison_directory(
            variable, model_a, model_b
        )

        df = read_csv(
            directory / "spatial_map.csv"
        )

        if df is None:
            continue

        df = normalize_coordinates(df)

        col_a, col_b = find_pair_mean_columns(
            df, model_a, model_b
        )

        for model, column in [
            (model_a, col_a),
            (model_b, col_b)
        ]:

            if model in model_maps:
                continue

            model_maps[model] = (
                df[["lat", "lon", column]]
                .rename(columns={column: "spatial_mean"})
                .dropna()
                .drop_duplicates(
                    subset=["lat", "lon"]
                )
            )

    return model_maps


def plot_spatial_mean_maps(
    variable,
    model_maps,
    output_path
):
    """
    Representa los mapas de media temporal de los tres modelos.

    Todos utilizan la misma escala de colores para facilitar
    la comparación.
    """

    available_models = [
        model for model in MODELS
        if model in model_maps
    ]

    if not available_models:
        return

    all_values = np.concatenate([
        model_maps[model]["spatial_mean"].to_numpy(
            dtype=float
        )
        for model in available_models
    ])

    all_values = all_values[
        np.isfinite(all_values)
    ]

    if len(all_values) == 0:
        return

    vmin = np.nanmin(all_values)
    vmax = np.nanmax(all_values)

    if vmin == vmax:
        vmax = vmin + 1

    n_models = len(available_models)

    fig, axes = plt.subplots(
        1,
        n_models,
        figsize=(6 * n_models, 6),
        sharex=True,
        sharey=True
    )

    if n_models == 1:
        axes = [axes]

    scatter = None

    for ax, model in zip(axes, available_models):

        df = model_maps[model]

        scatter = ax.scatter(
            df["lon"],
            df["lat"],
            c=df["spatial_mean"],
            cmap=CMAP_SPATIAL,
            vmin=vmin,
            vmax=vmax,
            s=MAP_POINT_SIZE,
            linewidths=0
        )

        ax.set_title(MODEL_LABELS[model])

        add_map_labels(ax)

    colorbar = fig.colorbar(
        scatter,
        ax=axes,
        shrink=0.75,
        pad=0.02
    )

    colorbar.set_label(
        f"Temporal mean ({VARIABLE_UNITS[variable]})"
    )

    fig.suptitle(
        f"{VARIABLE_LABELS[variable]} - "
        "Spatial distribution of temporal means",
        fontsize=14
    )

    save_figure(fig, output_path)


def generate_spatial_figures(variable):
    """Genera los mapas espaciales de los tres modelos."""

    model_maps = load_spatial_maps(variable)

    output_path = (
        OUTPUT_DIR
        / variable
        / f"{variable}_spatial_mean_maps.png"
    )

    plot_spatial_mean_maps(
        variable,
        model_maps,
        output_path
    )


# ============================================================
# 4. EJECUCIÓN COMPLETA
# ============================================================

def main():

    create_output_directories()

    comparisons = get_comparisons()

    print("\nGenerating model comparison figures...\n")

    for variable in VARIABLES:

        print(f"\nVariable: {variable}")

        # ----------------------------------------------------
        # Evaluación por píxel y temporal
        # ----------------------------------------------------

        for model_a, model_b in comparisons:

            print(
                f"  Comparison: {model_a} vs {model_b}"
            )

            generate_pixel_figures(
                variable,
                model_a,
                model_b
            )

            generate_temporal_figures(
                variable,
                model_a,
                model_b
            )

        # ----------------------------------------------------
        # Evaluación espacial
        # ----------------------------------------------------

        print("  Generating spatial maps...")

        generate_spatial_figures(variable)

    print("\nFigure generation completed.")
    print(f"Output directory: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
