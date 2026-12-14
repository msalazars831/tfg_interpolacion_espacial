
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm


# ============================================================
# 1. CONFIGURACIÓN
# ============================================================

ROOT = Path(__file__).resolve().parent

VARIABLES = ["rr", "tg", "tx", "tn"]

MODELS = ["rk", "nn", "nn_fe"]

MODEL_NAMES = {
    "rk": "Regression Kriging",
    "nn": "Neural Network",
    "nn_fe": "Neural Network (fixed epochs)",
}

VARIABLE_NAMES = {
    "rr": "Precipitación",
    "tg": "Temperatura media",
    "tx": "Temperatura máxima",
    "tn": "Temperatura mínima",
}

# Busca automáticamente la carpeta de resultados.
POSSIBLE_INPUT_DIRS = [
    # ROOT / "results" / "real_evaluation",
    ROOT / "results" / "evaluation" / "real_evaluation"
    # ROOT / "real_evaluation",
]

INPUT_DIR = next(
    (path for path in POSSIBLE_INPUT_DIRS if path.exists()),
    POSSIBLE_INPUT_DIRS[0],
)

OUTPUT_DIR = ROOT / "results" / "evaluation" / "real_evaluation" / "figures"

FIG_DPI = 300
FIG_FORMATS = ["png", "pdf"]

FIGSIZE_MAP = (9, 7)
FIGSIZE = (9, 5)

# Distancia máxima empleada en el emparejamiento.
MAX_DISTANCE_KM = 15

# Número mínimo de observaciones para calcular una correlación
# o representar una serie con cierta estabilidad.
MIN_OBSERVATIONS = 3

plt.rcParams.update({
    "figure.dpi": 120,
    "savefig.dpi": FIG_DPI,
    "font.size": 10,
    "axes.titlesize": 12,
    "axes.labelsize": 10,
    "legend.fontsize": 9,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
})


# ============================================================
# 2. FUNCIONES GENERALES
# ============================================================

def save_figure(fig, filepath):
    """Guarda una figura en PNG y PDF."""

    filepath = Path(filepath)
    filepath.parent.mkdir(parents=True, exist_ok=True)

    for extension in FIG_FORMATS:
        fig.savefig(
            filepath.with_suffix(f".{extension}"),
            dpi=FIG_DPI,
            bbox_inches="tight",
        )

    plt.close(fig)


def load_csv(folder, filename):
    """Carga un CSV si existe."""

    filepath = Path(folder) / filename

    if not filepath.exists():
        warnings.warn(f"No se encuentra el fichero: {filepath}")
        return None

    try:
        df = pd.read_csv(filepath)
        df.columns = df.columns.str.strip()
        return df.dropna(how="all")

    except Exception as exc:
        warnings.warn(f"Error leyendo {filepath}: {exc}")
        return None


def numeric_column(df, column):
    """Convierte una columna a valores numéricos."""

    if df is None or column not in df.columns:
        return pd.Series(dtype=float)

    return (
        pd.to_numeric(df[column], errors="coerce")
        .replace([np.inf, -np.inf], np.nan)
    )


def valid_data(df, columns):
    """Comprueba que existen las columnas necesarias."""

    return (
        df is not None
        and all(column in df.columns for column in columns)
    )


def metric_column(df, metric):
    """
    Localiza una métrica independientemente de pequeñas
    diferencias entre mayúsculas y minúsculas.
    """

    if df is None:
        return None

    lookup = {
        str(column).strip().lower(): column
        for column in df.columns
    }

    return lookup.get(metric.lower())


def get_metric(df, metric):
    """Obtiene una métrica sin depender de sus mayúsculas."""

    column = metric_column(df, metric)

    if column is None:
        return pd.Series(dtype=float)

    return numeric_column(df, column).dropna()


def get_coords_columns(df):
    """
    Identifica las coordenadas del píxel.

    En pixel_metrics.csv se esperan pixel_lat y pixel_lon.
    """

    if df is None:
        return None, None

    lat = next(
        (c for c in ["pixel_lat", "lat", "latitude"] if c in df.columns),
        None,
    )

    lon = next(
        (c for c in ["pixel_lon", "lon", "longitude"] if c in df.columns),
        None,
    )

    return lat, lon


def get_output_folder(variable, model):
    """Carpeta de salida para una combinación variable-modelo."""

    folder = OUTPUT_DIR / variable / model
    folder.mkdir(parents=True, exist_ok=True)

    return folder


def get_shared_color_limits(dataframes, metric, symmetric=False):
    """
    Calcula límites de color comunes para una métrica
    considerando conjuntamente todos los modelos.

    Parameters
    ----------
    dataframes : dict
        Diccionario {modelo: dataframe}.

    metric : str
        Métrica que se quiere representar.

    symmetric : bool
        Si True, devuelve límites simétricos respecto a cero.

    Returns
    -------
    vmin, vmax
    """

    all_values = []

    for df in dataframes.values():

        values = get_metric(df, metric)

        if not values.empty:
            all_values.extend(values.to_numpy())

    if not all_values:
        return None, None

    all_values = np.asarray(all_values, dtype=float)
    all_values = all_values[np.isfinite(all_values)]

    if len(all_values) == 0:
        return None, None

    if symmetric:

        max_abs = np.max(np.abs(all_values))

        if max_abs == 0:
            max_abs = 1

        return -max_abs, max_abs

    vmin = np.min(all_values)
    vmax = np.max(all_values)

    if vmin == vmax:
        vmax = vmin + 1

    return vmin, vmax


def get_station_count_dataframe(matched):
    """
    Calcula el número de estaciones diferentes asociadas
    a cada píxel de predicción.
    """

    required = [
        "pixel_lat",
        "pixel_lon",
        "station_id",
    ]

    if not valid_data(matched, required):
        return None

    data = matched[required].dropna().copy()

    if data.empty:
        return None

    return (
        data.groupby(["pixel_lat", "pixel_lon"])["station_id"]
        .nunique()
        .reset_index(name="n_stations")
    )


def get_input_folder(variable, model):
    """Carpeta donde se encuentran los CSV de evaluación."""

    return INPUT_DIR / variable / model


def model_label(model):
    return MODEL_NAMES.get(model, model)


def variable_label(variable):
    return VARIABLE_NAMES.get(variable, variable.upper())


# ============================================================
# 3. MAPAS ESPACIALES
# ============================================================


def plot_pixel_map(
    df,
    metric,
    title,
    filepath,
    cmap="viridis",
    symmetric=False,
    min_value=None,
    max_value=None,
):
    """
    Representa una métrica sobre los píxeles de predicción.

    min_value y max_value permiten establecer límites comunes
    entre los mapas de diferentes modelos.
    """

    lat_col, lon_col = get_coords_columns(df)

    if lat_col is None or lon_col is None:
        warnings.warn(
            f"No se pueden encontrar las coordenadas para {title}"
        )
        return

    metric_col = metric_column(df, metric)

    if metric_col is None:
        warnings.warn(f"No existe la métrica {metric}")
        return

    data = df[[lat_col, lon_col, metric_col]].copy()

    for col in data.columns:
        data[col] = pd.to_numeric(data[col], errors="coerce")

    data = data.replace([np.inf, -np.inf], np.nan).dropna()

    if data.empty:
        return

    values = data[metric_col].to_numpy()

    # Si se solicita una escala simétrica, se centra en cero.
    if symmetric:

        max_abs = max(
            abs(min_value) if min_value is not None else 0,
            abs(max_value) if max_value is not None else 0,
        )

        if max_abs == 0:
            max_abs = 1

        norm = TwoSlopeNorm(
            vmin=-max_abs,
            vcenter=0,
            vmax=max_abs,
        )

        scatter_kwargs = {"norm": norm}

    else:

        scatter_kwargs = {
            "vmin": min_value,
            "vmax": max_value,
        }

    fig, ax = plt.subplots(figsize=FIGSIZE_MAP)

    scatter = ax.scatter(
        data[lon_col],
        data[lat_col],
        c=values,
        cmap=cmap,
        s=9,
        alpha=0.9,
        linewidths=0,
        **scatter_kwargs,
    )

    cbar = fig.colorbar(scatter, ax=ax)
    cbar.set_label(metric)

    ax.set_xlabel("Longitud")
    ax.set_ylabel("Latitud")
    ax.set_title(title)

    ax.set_aspect("equal", adjustable="datalim")
    ax.grid(alpha=0.2)

    save_figure(fig, filepath)



def plot_station_count_map(matched, filepath, title):
    """
    Calcula y representa el número de estaciones distintas
    asociadas a cada píxel de predicción.

    Se calcula a partir de matched_observations.csv.
    """

    required = [
        "pixel_lat",
        "pixel_lon",
        "station_id",
    ]

    if not valid_data(matched, required):
        return

    data = matched[required].dropna().copy()

    if data.empty:
        return

    counts = (
        data.groupby(["pixel_lat", "pixel_lon"])["station_id"]
        .nunique()
        .reset_index(name="n_stations")
    )

    plot_pixel_map(
        counts,
        metric="n_stations",
        title=title,
        filepath=filepath,
        cmap="viridis",
    )


# ============================================================
# 4. COMPARACIÓN DE DISTRIBUCIONES
# ============================================================

def plot_boxplot(
    data_by_model,
    metric,
    title,
    ylabel,
    filepath,
):
    """
    Boxplot comparativo entre modelos.

    Cada modelo contiene una distribución de valores por píxel
    o por estación.
    """

    values = []
    labels = []

    for model, df in data_by_model.items():

        series = get_metric(df, metric)

        if len(series) == 0:
            continue

        values.append(series.to_numpy())
        labels.append(model_label(model))

    if not values:
        return

    fig, ax = plt.subplots(figsize=FIGSIZE)

    ax.boxplot(
        values,
        labels=labels,
        showfliers=False,
        patch_artist=True,
    )

    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.grid(axis="y", alpha=0.25)

    plt.xticks(rotation=12, ha="right")

    save_figure(fig, filepath)


def plot_histogram(df, metric, title, xlabel, filepath, bins=40):
    """Histograma de una métrica."""

    values = get_metric(df, metric)

    if len(values) == 0:
        return

    fig, ax = plt.subplots(figsize=FIGSIZE)

    ax.hist(
        values,
        bins=bins,
        edgecolor="black",
        alpha=0.8,
    )

    ax.axvline(
        values.mean(),
        linestyle="--",
        label=f"Media: {values.mean():.3f}",
    )

    ax.axvline(
        values.median(),
        linestyle=":",
        label=f"Mediana: {values.median():.3f}",
    )

    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Frecuencia")
    ax.grid(axis="y", alpha=0.2)
    ax.legend()

    save_figure(fig, filepath)


# ============================================================
# 5. COMPARACIÓN DE MÉTRICAS GLOBALES
# ============================================================

def plot_global_metrics(global_data, variable, filepath):
    """
    Compara las métricas globales de los tres modelos.

    No genera tablas: representa MAE, RMSE, Bias y Pearson r.
    """

    metrics = ["MAE", "RMSE", "Bias", "Pearson_r"]

    available = []

    for metric in metrics:
        if any(
            metric_column(df, metric) is not None
            for df in global_data.values()
        ):
            available.append(metric)

    if not available:
        return

    fig, axes = plt.subplots(
        1,
        len(available),
        figsize=(5 * len(available), 4.5),
        squeeze=False,
    )

    for ax, metric in zip(axes.ravel(), available):

        labels = []
        values = []

        for model in MODELS:

            df = global_data.get(model)

            if df is None or df.empty:
                continue

            column = metric_column(df, metric)

            if column is None:
                continue

            value = pd.to_numeric(
                df[column],
                errors="coerce",
            ).dropna()

            if len(value) == 0:
                continue

            labels.append(model_label(model))
            values.append(value.iloc[0])

        if not values:
            ax.set_visible(False)
            continue

        ax.bar(labels, values)

        ax.set_title(metric)
        ax.tick_params(axis="x", rotation=30)
        ax.grid(axis="y", alpha=0.2)

    fig.suptitle(
        f"Métricas globales - {variable_label(variable)}",
        fontsize=14,
    )

    save_figure(fig, filepath)


# ============================================================
# 6. EVOLUCIÓN ANUAL Y CICLO MENSUAL
# ============================================================

def plot_temporal_metric(
    temporal_data,
    metric,
    x_column,
    title,
    xlabel,
    ylabel,
    filepath,
):
    """
    Compara una métrica temporal entre los tres modelos.
    """

    fig, ax = plt.subplots(figsize=(11, 5))

    plotted = False

    for model in MODELS:

        df = temporal_data.get(model)

        if not valid_data(df, [x_column]):
            continue

        metric_col = metric_column(df, metric)

        if metric_col is None:
            continue

        data = df[[x_column, metric_col]].copy()

        data[x_column] = pd.to_numeric(
            data[x_column],
            errors="coerce",
        )

        data[metric_col] = pd.to_numeric(
            data[metric_col],
            errors="coerce",
        )

        data = data.dropna().sort_values(x_column)

        if data.empty:
            continue

        ax.plot(
            data[x_column],
            data[metric_col],
            marker="o",
            markersize=3,
            linewidth=1.3,
            label=model_label(model),
        )

        plotted = True

    if not plotted:
        plt.close(fig)
        return

    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)

    ax.grid(alpha=0.25)
    ax.legend()

    save_figure(fig, filepath)


# ============================================================
# 7. HEATMAP AÑO-MES
# ============================================================

def plot_year_month_heatmap(
    df,
    metric,
    title,
    filepath,
    cmap="viridis",
):
    """
    Heatmap de una métrica con años en el eje vertical
    y meses en el eje horizontal.
    """

    required = ["year", "month"]

    if not valid_data(df, required):
        return

    metric_col = metric_column(df, metric)

    if metric_col is None:
        return

    data = df[["year", "month", metric_col]].copy()

    for col in data.columns:
        data[col] = pd.to_numeric(data[col], errors="coerce")

    data = data.dropna()

    if data.empty:
        return

    pivot = data.pivot_table(
        index="year",
        columns="month",
        values=metric_col,
        aggfunc="mean",
    )

    if pivot.empty:
        return

    fig, ax = plt.subplots(figsize=(12, 7))

    image = ax.imshow(
        pivot,
        aspect="auto",
        interpolation="nearest",
        cmap=cmap,
    )

    ax.set_xticks(range(len(pivot.columns)))
    ax.set_xticklabels(pivot.columns)

    n_years = len(pivot.index)
    step = max(1, n_years // 15)

    positions = np.arange(0, n_years, step)

    ax.set_yticks(positions)
    ax.set_yticklabels(pivot.index.to_numpy()[positions])

    ax.set_xlabel("Mes")
    ax.set_ylabel("Año")
    ax.set_title(title)

    fig.colorbar(image, ax=ax, label=metric)

    save_figure(fig, filepath)


# ============================================================
# 8. ANÁLISIS DE ERRORES
# ============================================================

def plot_error_distribution(matched, filepath, title):
    """
    Histograma de los errores prediction - observed.
    """

    if "error" not in matched.columns:
        return

    errors = numeric_column(matched, "error").dropna()

    if errors.empty:
        return

    fig, ax = plt.subplots(figsize=FIGSIZE)

    ax.hist(
        errors,
        bins=50,
        edgecolor="black",
        alpha=0.8,
    )

    ax.axvline(0, color="black", linestyle="--", linewidth=1)

    ax.axvline(
        errors.mean(),
        linestyle=":",
        label=f"Bias = {errors.mean():.3f}",
    )

    ax.set_title(title)
    ax.set_xlabel("Error (predicción - observación)")
    ax.set_ylabel("Frecuencia")
    ax.legend()
    ax.grid(axis="y", alpha=0.2)

    save_figure(fig, filepath)


def plot_observed_vs_predicted(matched, filepath, title):
    """
    Diagrama de dispersión entre valores observados
    y predichos.

    Se utiliza hexbin para evitar saturación cuando hay
    un gran número de registros.
    """

    required = ["observed", "predicted"]

    if not valid_data(matched, required):
        return

    data = matched[required].copy()

    for col in required:
        data[col] = pd.to_numeric(data[col], errors="coerce")

    data = data.replace([np.inf, -np.inf], np.nan).dropna()

    if data.empty:
        return

    observed = data["observed"].to_numpy()
    predicted = data["predicted"].to_numpy()

    min_value = min(observed.min(), predicted.min())
    max_value = max(observed.max(), predicted.max())

    fig, ax = plt.subplots(figsize=(7, 7))

    image = ax.hexbin(
        observed,
        predicted,
        gridsize=55,
        mincnt=1,
        bins="log",
        cmap="viridis",
    )

    ax.plot(
        [min_value, max_value],
        [min_value, max_value],
        linestyle="--",
        color="red",
        label="Predicción = Observación",
    )

    ax.set_xlabel("Observaciones reales")
    ax.set_ylabel("Predicciones")
    ax.set_title(title)

    ax.legend()

    fig.colorbar(image, ax=ax, label="Número de registros (escala log)")

    save_figure(fig, filepath)


def plot_error_vs_observed(matched, filepath, title):
    """
    Representa el error frente al valor observado.
    """

    required = ["observed", "error"]

    if not valid_data(matched, required):
        return

    data = matched[required].copy()

    for col in required:
        data[col] = pd.to_numeric(data[col], errors="coerce")

    data = data.replace([np.inf, -np.inf], np.nan).dropna()

    if data.empty:
        return

    fig, ax = plt.subplots(figsize=FIGSIZE)

    ax.scatter(
        data["observed"],
        data["error"],
        s=5,
        alpha=0.2,
    )

    ax.axhline(0, linestyle="--", color="red")

    ax.set_xlabel("Observación real")
    ax.set_ylabel("Error (predicción - observación)")
    ax.set_title(title)

    ax.grid(alpha=0.2)

    save_figure(fig, filepath)


# ============================================================
# 9. FUNCIÓN PRINCIPAL POR VARIABLE
# ============================================================

def plot_variable(variable):
    """
    Genera todas las figuras de una variable climática
    para los tres modelos.
    """

    print(f"\nGenerando figuras para {variable.upper()}...")

    pixel_data = {}
    station_data = {}
    global_data = {}
    year_data = {}
    month_data = {}
    year_month_data = {}
    matched_data = {}

    # --------------------------------------------------------
    # Cargar todos los resultados
    # --------------------------------------------------------

    for model in MODELS:

        input_folder = get_input_folder(variable, model)

        if not input_folder.exists():
            warnings.warn(f"No existe la carpeta: {input_folder}")
            continue

        pixel_data[model] = load_csv(
            input_folder,
            "pixel_metrics.csv",
        )

        station_data[model] = load_csv(
            input_folder,
            "station_metrics.csv",
        )

        global_data[model] = load_csv(
            input_folder,
            "global_metrics.csv",
        )

        year_data[model] = load_csv(
            input_folder,
            "year_metrics.csv",
        )

        month_data[model] = load_csv(
            input_folder,
            "month_metrics.csv",
        )

        year_month_data[model] = load_csv(
            input_folder,
            "year_month_metrics.csv",
        )

        matched_data[model] = load_csv(
            input_folder,
            "matched_observations.csv",
        )

    variable_output = OUTPUT_DIR / variable
    variable_output.mkdir(parents=True, exist_ok=True)

    
    # ========================================================
    # A. MAPAS ESPACIALES
    # ========================================================

    # --------------------------------------------------------
    # Calcular límites comunes para cada métrica
    # --------------------------------------------------------

    shared_limits = {}

    spatial_metrics = [
        ("MAE", "viridis", False),
        ("RMSE", "viridis", False),
        ("Bias", "RdBu_r", True),
        ("n_observations", "plasma", False),
    ]

    for metric, cmap, symmetric in spatial_metrics:

        vmin, vmax = get_shared_color_limits(
            pixel_data,
            metric,
            symmetric=symmetric,
        )

        shared_limits[metric] = (vmin, vmax)

    # --------------------------------------------------------
    # Calcular número de estaciones por píxel para cada modelo
    # --------------------------------------------------------

    station_count_data = {}

    for model in MODELS:

        matched = matched_data.get(model)

        if matched is not None:

            station_count_data[model] = (
                get_station_count_dataframe(matched)
            )

    # Límites comunes también para el número de estaciones.
    station_vmin, station_vmax = get_shared_color_limits(
        station_count_data,
        "n_stations",
    )

    # --------------------------------------------------------
    # Generar mapas para cada modelo
    # --------------------------------------------------------

    for model in MODELS:

        pixels = pixel_data.get(model)

        if pixels is None:
            continue

        output = get_output_folder(variable, model)

        # Mapas de métricas de error.
        for metric, cmap, symmetric in spatial_metrics:

            vmin, vmax = shared_limits[metric]

            plot_pixel_map(
                df=pixels,
                metric=metric,
                title=(
                    f"{metric} por píxel - "
                    f"{variable_label(variable)} - "
                    f"{model_label(model)}"
                ),
                filepath=output / f"map_{metric.lower()}",
                cmap=cmap,
                symmetric=symmetric,
                min_value=vmin,
                max_value=vmax,
            )

        # Mapa del número de estaciones por píxel.
        station_counts = station_count_data.get(model)

        if station_counts is not None:

            plot_pixel_map(
                df=station_counts,
                metric="n_stations",
                title=(
                    f"Número de estaciones por píxel - "
                    f"{variable_label(variable)} - "
                    f"{model_label(model)}"
                ),
                filepath=output / "map_n_stations",
                cmap="viridis",
                min_value=station_vmin,
                max_value=station_vmax,
            )


    # ========================================================
    # B. BOXPLOTS POR PÍXEL
    # ========================================================

    for metric in ["MAE", "RMSE", "Bias", "Pearson_r"]:

        plot_boxplot(
            pixel_data,
            metric,
            title=(
                f"Distribución de {metric} por píxel - "
                f"{variable_label(variable)}"
            ),
            ylabel=metric,
            filepath=variable_output / f"boxplot_pixel_{metric.lower()}",
        )

    # ========================================================
    # C. BOXPLOTS POR ESTACIÓN
    # ========================================================

    for metric in ["MAE", "RMSE", "Bias", "Pearson_r"]:

        plot_boxplot(
            station_data,
            metric,
            title=(
                f"Distribución de {metric} por estación - "
                f"{variable_label(variable)}"
            ),
            ylabel=metric,
            filepath=variable_output / f"boxplot_station_{metric.lower()}",
        )

    # ========================================================
    # D. MÉTRICAS GLOBALES
    # ========================================================

    plot_global_metrics(
        global_data,
        variable,
        variable_output / "global_metrics_comparison",
    )

    # ========================================================
    # E. EVOLUCIÓN ANUAL
    # ========================================================

    for metric in ["MAE", "RMSE", "Bias", "Pearson_r"]:

        plot_temporal_metric(
            temporal_data=year_data,
            metric=metric,
            x_column="year",
            title=(
                f"Evolución anual de {metric} - "
                f"{variable_label(variable)}"
            ),
            xlabel="Año",
            ylabel=metric,
            filepath=variable_output / f"annual_{metric.lower()}",
        )

    # ========================================================
    # F. CICLO ANUAL
    # ========================================================

    for metric in ["MAE", "RMSE", "Bias", "Pearson_r"]:

        plot_temporal_metric(
            temporal_data=month_data,
            metric=metric,
            x_column="month",
            title=(
                f"Ciclo anual de {metric} - "
                f"{variable_label(variable)}"
            ),
            xlabel="Mes",
            ylabel=metric,
            filepath=variable_output / f"monthly_{metric.lower()}",
        )

    # ========================================================
    # G. HEATMAPS AÑO-MES
    # ========================================================

    for model in MODELS:

        data = year_month_data.get(model)

        if data is None:
            continue

        output = get_output_folder(variable, model)

        for metric in ["MAE", "RMSE", "Bias"]:

            plot_year_month_heatmap(
                data,
                metric,
                title=(
                    f"{metric} por año y mes - "
                    f"{variable_label(variable)} - "
                    f"{model_label(model)}"
                ),
                filepath=output / f"heatmap_{metric.lower()}",
                cmap="RdBu_r" if metric == "Bias" else "viridis",
            )

    # ========================================================
    # H. DISTRIBUCIÓN DE ERRORES
    # ========================================================

    for model in MODELS:

        matched = matched_data.get(model)

        if matched is None:
            continue

        output = get_output_folder(variable, model)

        plot_error_distribution(
            matched,
            output / "error_distribution",
            (
                f"Distribución de errores - "
                f"{variable_label(variable)} - "
                f"{model_label(model)}"
            ),
        )

        plot_observed_vs_predicted(
            matched,
            output / "observed_vs_predicted",
            (
                f"Observaciones frente a predicciones - "
                f"{variable_label(variable)} - "
                f"{model_label(model)}"
            ),
        )

        plot_error_vs_observed(
            matched,
            output / "error_vs_observed",
            (
                f"Error frente a observación - "
                f"{variable_label(variable)} - "
                f"{model_label(model)}"
            ),
        )

    print(f"Figuras guardadas en: {variable_output}")


# ============================================================
# 10. EJECUCIÓN
# ============================================================

def main():

    print("============================================")
    print(" GENERACIÓN DE FIGURAS: EVALUACIÓN REAL")
    print("============================================")

    print(f"Directorio de entrada: {INPUT_DIR}")
    print(f"Directorio de salida: {OUTPUT_DIR}")

    if not INPUT_DIR.exists():
        raise FileNotFoundError(
            f"No se encuentra el directorio de resultados: {INPUT_DIR}"
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    for variable in VARIABLES:
        plot_variable(variable)

    print("\n============================================")
    print(" GENERACIÓN DE FIGURAS FINALIZADA")
    print("============================================")


if __name__ == "__main__":
    main()
