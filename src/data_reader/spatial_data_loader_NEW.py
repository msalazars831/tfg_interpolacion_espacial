import pandas as pd
import numpy as np
import os

INVALID_COVARIATE_STATION_IDS = [
    '027518', '027368', '027070', '027046', '027105', '027338',
    '027403', '027422', '027431', '027535', '010905', '011382',
    '026858', '026977', '026979', '011056', '026984', '026993',
    '027009', '027665', '011023', '027011', '027648', '027700',
    '027701'
]


class SpatialDataLoader:
    """
    Gestión integral de datos espaciales climáticos.
    Integra:
        - Variable climática
        - Metadatos de estación
        - Covariables topográficas
    """

    def __init__(self, master_path, covariates_path):
        """
        Inicializa la clase SpatialDataLoader cargando los datos maestros
        de estaciones y las covariables topográficas.

        Parameters
        ----------
        master_path : str
            Ruta al archivo CSV que contiene los metadatos de las estaciones
            (ID, nombre, longitud, latitud, elevación, país).
        covariates_path : str
            Ruta al archivo CSV que contiene las covariables topográficas
            para cada estación.

        Returns
        -------
        None
        """

        # -------------------------
        # CARGAR MASTER
        # -------------------------
        self.master = pd.read_csv(
            master_path,
            header=None,
            names=["station_id", "station_name", "lon", "lat", "elevation", "country"]
        )

        self.master["station_id"] = (
            self.master["station_id"]
            .astype(str)
            .str.strip().str.zfill(6)
        )

        # -------------------------
        # CARGAR COVARIABLES
        # -------------------------
        self.covariates = pd.read_csv(covariates_path)

        # Eliminar espacios en blanco en los nombres de columnas
        self.covariates.columns = self.covariates.columns.str.strip()
        self.covariates = self.covariates.rename(columns={"Id": "station_id"})

        # Rellenar NaN de covariables con ceros
        self.covariates = self.covariates.apply(pd.to_numeric, errors="coerce")
        self.covariates = self.covariates.drop(columns=["swi"], errors="ignore") # Eliminar columna 'swi' si existe, ya que tiene 842 NaN
        # self.covariates = self.covariates.replace([' NaN'], np.nan)
        self.covariates = self.covariates.fillna(0) # Rellenar el resto de columnas con 0

        # Filas con NaN (sin ids repetidos):
        # station_id      0
        # Longitud        0
        # Latitud         0
        # topo            0
        # topo2           0
        # topo3           0
        # DistCosta       0
        # DistCosta2      0
        # DistCosta3      0
        # N              29
        # NW             23
        # W               8
        # SW             27
        # S              39
        # SE             44
        # E              20
        # NE             28
        # distN           0
        # distNW          0
        # distW           0
        # distSW          0
        # distS           0
        # distSE          0
        # distE           0
        # distNE          0
        # aspect         13
        # slope           0
        # vcurv           0
        # hcurv           0
        # curv            0
        # swi           842
        # dtype: int64

        # guardar el dataframe como CSV en la carpeta data
        # self.covariates.to_csv(os.path.join('data', 'covariates_filled.csv'), index=False)
        self.covariates["station_id"] = (self.covariates["station_id"].astype(str).str.strip().str.zfill(6))

    def delete_duplicates_in_covariates(self, drop_station_ids=None):
        """
        Procesa las covariables topográficas eliminando estaciones indicadas.

        Si no se pasa una lista, elimina las estaciones definidas en
        INVALID_COVARIATE_STATION_IDS.

        Parameters
        ----------
        drop_station_ids : list[str] | None
            Lista de IDs de estaciones a eliminar. Los IDs se normalizan a
            cadenas de 6 dígitos.

        Returns
        -------
        pandas.DataFrame
            DataFrame de covariables filtrado.
        """

        if drop_station_ids is None:
            drop_station_ids = INVALID_COVARIATE_STATION_IDS

        station_ids = [str(s).strip().zfill(6) for s in drop_station_ids]

        self.covariates = self.covariates.loc[
            ~self.covariates["station_id"].isin(station_ids)
        ].copy()

        return self.covariates

    def covariate(self):
        return self.covariates
    
    def master(self):
        return self.master

    def load_climate_variable(self, filepath):
        """
        Carga una variable climática desde un archivo CSV y la transforma
        a formato largo.

        El archivo debe tener la primera fila como cabecera con 'YYYYMM'
        seguido de los IDs de las estaciones. Cada fila posterior contiene
        el período en formato YYYYMM y los valores de la variable para cada
        estación.

        Parameters
        ----------
        filepath : str
            Ruta al archivo CSV de la variable climática.

        Returns
        -------
        pandas.DataFrame
            DataFrame en formato largo con columnas: station_id, year, month, value.
        """

        # leer csv tal cual (asumimos que el separador es coma y la primera fila
        # ya es la cabecera con 'YYYYMM' + ids de estaciones)
        df = pd.read_csv(filepath, dtype=str)

        # asegurarnos de que la columna de fecha existe
        if "YYYYMM" not in df.columns:
            raise ValueError("El fichero debe tener una columna 'YYYYMM' en la cabecera")

        # fundir las columnas de estaciones en una sola columna 'station_id'
        df_long = df.melt(
            id_vars=["YYYYMM"],
            var_name="station_id",
            value_name="value"
        )

        # eliminar filas sin valor
        df_long = df_long.dropna(subset=["value"])

        # extraer año y mes de la cadena YYYYMM
        df_long["year"] = df_long["YYYYMM"].str.slice(0, 4).astype(int)
        df_long["month"] = df_long["YYYYMM"].str.slice(4, 6).astype(int)

        # normalizar station_id a 6 dígitos como string, eliminando
        # espacios en blanco antes o después
        df_long["station_id"] = (
            df_long["station_id"].astype(str).str.strip().str.zfill(6)
        )

        # reordenar columnas para mayor claridad
        cols = ["station_id", "year", "month", "value"]
        df_long = df_long[cols]

        # convertir 'value' a numérico, forzando errores a NaN (en caso de datos corruptos)
        df_long["value"] = pd.to_numeric(df_long["value"], errors='coerce')

        return df_long
    
    def media_por_estacion_months_avl(self, df, station_col='station_id', value_col='value', min_months=60):
        """
        Calcula la media de la variable climática por estación, filtrando
        únicamente las estaciones que tienen al menos un número mínimo de
        meses con datos válidos.

        Parameters
        ----------
        df : pandas.DataFrame
            DataFrame con los datos climáticos en formato largo
        station_col : str
            Nombre de la columna que contiene el ID de la estación
        value_col : str
            Nombre de la columna que contiene el valor de la variable climática
        min_months : int
            Número mínimo de meses con datos válidos requeridos para incluir
            la estación en el cálculo de la media

        Returns
        -------
        pandas.DataFrame
            DataFrame con dos columnas: 'station_id' y la media de la variable
            climática por estación
        """

        # eliminar NaN
        df_valid = df.dropna(subset=[value_col])

        # contar meses válidos por estación
        counts = df_valid.groupby(station_col)[value_col].count()

        # estaciones con suficientes datos
        estaciones_validas = counts[counts >= min_months].index

        df_filtrado = df_valid[df_valid[station_col].isin(estaciones_validas)]

        # media por estación
        media_estacion = df_filtrado.groupby(station_col)[value_col].mean()

        return media_estacion.reset_index()
    
    def media_por_estacion_threshold(self, df, station_col='station_id', value_col='value', threshold=0.7):
        """
        Calcula la media de la variable climática por estación filtrando estaciones
        que no tengan un porcentaje mínimo de datos disponibles.

        Parameters
        ----------
        df : pandas.DataFrame
        station_col : str
            columna con el id de estación
        value_col : str
            variable climática (precipitación)
        threshold : float
            porcentaje mínimo de datos disponibles (0.7 = 70%)

        Returns
        -------
        media_estacion : DataFrame
            media de precipitación por estación
        resumen_estaciones : DataFrame
            info sobre porcentaje de datos disponibles
        """

        # total de meses esperados por estación
        total_meses = df.groupby(station_col)[value_col].size()

        # meses con dato válido
        meses_validos = df.groupby(station_col)[value_col].count()

        # calcular porcentaje disponible
        porcentaje = meses_validos / total_meses

        resumen = pd.DataFrame({
            'total_meses': total_meses,
            'meses_validos': meses_validos,
            'porcentaje_disponible': porcentaje
        }).reset_index()

        # estaciones que cumplen el umbral
        estaciones_validas = resumen.loc[
            resumen['porcentaje_disponible'] >= threshold, station_col
        ]

        # filtrar dataset
        df_filtrado = df[df[station_col].isin(estaciones_validas)]

        # eliminar NaN
        df_filtrado = df_filtrado.dropna(subset=[value_col])

        # calcular media
        media_estacion = (
            df_filtrado
            .groupby(station_col)[value_col]
            .mean()
            .reset_index(name='valor_medio')
        )

        return media_estacion, resumen
    
    def mean_per_station(self, climate_df):
        """
        Calcula el valor medio de la variable climática por estación.

        Parameters
        ----------
        climate_df : pandas.DataFrame
            DataFrame con los datos climáticos en formato largo.

        Returns
        -------
        pandas.DataFrame
            DataFrame con el valor medio por estación.
        """

        mean_df = climate_df.groupby("station_id")["value"].mean().reset_index()

        return mean_df

    def remove_nan_values(self, climate_df):
        """
        Elimina las filas donde la columna 'value' es NaN.

        Parameters
        ----------
        climate_df : pandas.DataFrame
            DataFrame con los datos climáticos en formato largo.

        Returns
        -------
        pandas.DataFrame
            DataFrame sin filas donde 'value' es NaN.
        """

        df_clean = climate_df.dropna(subset=["value"])

        return df_clean

    def add_monthly_sin_cos(self, climate_df):
        """
        Añade columnas de seno y coseno del mes para capturar la estacionalidad.

        Parameters
        ----------
        climate_df : pandas.DataFrame
            DataFrame con los datos climáticos en formato largo.

        Returns
        -------
        pandas.DataFrame
            DataFrame con columnas adicionales 'month_sin' y 'month_cos'.
        """

        # Asegurarse de que la columna 'month' existe
        if "month" not in climate_df.columns:
            raise ValueError("El DataFrame debe contener una columna 'month'.")

        # Calcular seno y coseno del mes (normalizado a [0, 2π])
        climate_df["month_sin"] = np.sin(2 * np.pi * (climate_df["month"] - 1) / 12)
        climate_df["month_cos"] = np.cos(2 * np.pi * (climate_df["month"] - 1) / 12)

        return climate_df

    def join_covars(self, climate_df, covariates_df=None):
        """
        Integra los datos climáticos con las covariables topográficas
        mediante un merge por el ID de la estación.

        Parameters
        ----------
        climate_df : pandas.DataFrame
            DataFrame con los datos climáticos en formato largo.
        covariates_df : pandas.DataFrame | None
            DataFrame de covariables a usar. Si es None, se usa
            self.covariates.

        Returns
        -------
        pandas.DataFrame
            DataFrame integrado con las covariables topográficas.
        """

        if covariates_df is None:
            covariates_df = self.covariates

        df = climate_df.merge(
            covariates_df,
            on="station_id",
            how="inner"
            # how="left"
        )

        return df
    
    def generate_temporal_range(self, first_year, first_month, last_year, last_month):
        """Genera una fila por cada mes dentro del rango indicado, ambos inclusive."""
        start = pd.Timestamp(year=first_year, month=first_month, day=1)
        end = pd.Timestamp(year=last_year, month=last_month, day=1)
        if start > end:
            raise ValueError("La fecha inicial debe ser anterior o igual a la fecha final.")

        months = pd.date_range(start=start, end=end, freq="MS")
        return pd.DataFrame({"year": months.year, "month": months.month})

    def load_full_mesh(self, first_year=1951, last_year=2025, first_month=1, last_month=9):
        """
        Carga la malla completa de puntos para interpolación, incluyendo
        latitud, longitud y covariables topográficas.

        Returns
        -------
        pandas.DataFrame
            DataFrame con columnas: lat, lon, covariable1, covariable2, ...
        """

        # (covariables en toda la región, sin variable objetivo)
        malla = pd.read_csv("data/coVariables_Gris10km.csv")
        # eliminar espacios en blanco en los nombres de columnas
        malla.columns = malla.columns.str.strip()
        malla = malla.rename(columns={"Id": "station_id"})

        # rellenar 0 de covariables con ceros
        malla = malla.apply(pd.to_numeric, errors="coerce")
        # self.covariates = self.covariates.replace([' NaN'], np.nan)
        # malla = malla.dropna()
        malla = malla.fillna(0)
        malla = malla.drop(columns=["swi"], errors="ignore")

        malla["station_id"] = (malla["station_id"].astype(str).str.strip().str.zfill(6))

        # malla = self.add_temporal_features(
        #     malla,
        #     first_year=first_year,
        #     first_month=first_month,
        #     last_year=last_year,
        #     last_month=last_month,
        # )

        # malla = self.add_monthly_sin_cos(malla)

        # X_malla, _, coords_malla, station_ids_malla = preprocessor.get_model_arrays(malla) # TODO: modificar funcion o crear nueva porque la malla no tiene y
        # TODO: solucion temporal:
        # Coordenadas (usar las del fichero de covariables)
        # coords_malla = malla[["Longitud", "Latitud"]].values
        # station_ids_malla = malla["station_id"].values
        # # Columnas que NO deben entrar en X_malla
        # exclude_cols = ["station_id", "Longitud", "Latitud"]
        # feature_cols = [
        #     col for col in malla.columns
        #     if col not in exclude_cols
        # ]
        # X_malla = malla[feature_cols].values

        # # Columnas que NO deben entrar en X_malla_2
        # exclude_cols_2 = ["station_id", "aspect"]
        # feature_cols_2 = [
        #     col for col in malla.columns
        #     if col not in exclude_cols_2
        # ]
        # malla_2 = malla[feature_cols_2].values

        return malla