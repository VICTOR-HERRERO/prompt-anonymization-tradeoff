"""
Visualizaciones del Experimento de Anonimización
=================================================
Genera las figuras para el capítulo de resultados del TFM:

    Fig 1 — Curvas de trade-off PS vs US por dominio (4 subplots)
    Fig 2 — Comparativa de métricas PS, US y PAU por estrategia (barras)
    Fig 3 — Tasa de éxito adversarial por estrategia y dominio (H3)
    Fig 4 — Trade-off score por dominio (H2)

Todas las figuras se exportan en alta resolución (300 DPI) en formato PNG
y PDF, listos para insertar en la memoria del TFM.

Dependencias:
    pip install matplotlib seaborn pandas numpy
"""

import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
import os

# ---------------------------------------------------------------------------
# Estilo global de las figuras
# ---------------------------------------------------------------------------

plt.rcParams.update({
    "font.family":       "serif",
    "font.serif":        ["Georgia", "Times New Roman", "DejaVu Serif"],
    "font.size":         11,
    "axes.titlesize":    13,
    "axes.titleweight":  "bold",
    "axes.labelsize":    11,
    "axes.spines.top":   False,
    "axes.spines.right": False,
    "xtick.labelsize":   10,
    "ytick.labelsize":   10,
    "legend.fontsize":   10,
    "figure.dpi":        150,
    "savefig.dpi":       300,
    "savefig.bbox":      "tight",
    "savefig.facecolor": "white",
})

# Paleta de colores por estrategia (consistente en todas las figuras)
COLORES = {
    "A_Supresion":    "#1B3A6B",   # azul muy oscuro
    "B_Placeholder":  "#2471A3",   # azul medio
    "C_Sintetica":    "#5DADE2",   # azul claro
}

ETIQUETAS = {
    "A_Supresion":    "Estrategia A — Supresión",
    "B_Placeholder":  "Estrategia B — Placeholder",
    "C_Sintetica":    "Estrategia C — Síntesis ficticia",
}

DOMINIOS_ORDEN = ["Médico", "Legal", "Financiero", "RRHH"]
ESTRATEGIAS_ORDEN = ["A_Supresion", "B_Placeholder", "C_Sintetica"]


# ---------------------------------------------------------------------------
# Carga de datos
# ---------------------------------------------------------------------------

def cargar_datos() -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Carga el CSV de métricas de la pipeline y el CSV del experimento
    adversarial. Lanza error descriptivo si alguno no existe.
    """
    try:
        df_pipeline = pd.read_csv("data/metricas_resumen.csv", encoding="utf-8")
    except FileNotFoundError:
        raise FileNotFoundError(
            "No se encontró 'data/metricas_resumen.csv'. "
            "Ejecuta primero pipeline_tfm.py."
        )

    try:
        df_adversarial = pd.read_csv("data/metricas_adversarial.csv", encoding="utf-8")
    except FileNotFoundError:
        raise FileNotFoundError(
            "No se encontró 'data/metricas_adversarial.csv'. "
            "Ejecuta primero experimento_adversarial.py."
        )

    return df_pipeline, df_adversarial


# ---------------------------------------------------------------------------
# Figura 1 — Curvas de trade-off PS vs US por dominio
# ---------------------------------------------------------------------------

def figura_curvas_tradeoff(df: pd.DataFrame, ruta_salida: str) -> None:
    """
    Genera un panel de 4 subplots (uno por dominio) con las curvas de
    trade-off PS vs US. Cada punto representa la media de una estrategia
    en ese dominio. Las flechas entre puntos muestran la dirección del
    trade-off al aumentar la agresividad de la anonimización.

    Esta figura ilustra directamente H1 (diferencias entre estrategias)
    y H2 (pendiente del trade-off en el dominio médico vs los demás).
    """
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    fig.suptitle(
        "Curvas de trade-off Privacidad–Utilidad por dominio",
        fontsize=15, fontweight="bold", y=1.01
    )

    medias = df.groupby(["dominio", "estrategia"])[["PS", "US", "PAU"]].mean().reset_index()

    for ax, dominio in zip(axes.flat, DOMINIOS_ORDEN):
        datos_dominio = medias[medias["dominio"] == dominio]

        for _, fila in datos_dominio.iterrows():
            estrategia = fila["estrategia"]
            ax.scatter(
                fila["US"], fila["PS"],
                color=COLORES[estrategia],
                s=120, zorder=5,
                label=ETIQUETAS[estrategia],
            )
            ax.annotate(
                estrategia.split("_")[0],
                xy=(fila["US"], fila["PS"]),
                xytext=(6, 4), textcoords="offset points",
                fontsize=9, color=COLORES[estrategia],
            )

        # Línea que conecta los puntos en orden de agresividad (A → B → C)
        puntos = datos_dominio.set_index("estrategia").reindex(ESTRATEGIAS_ORDEN)
        ax.plot(
            puntos["US"].values, puntos["PS"].values,
            color="#95A5A6", linewidth=1, linestyle="--",
            zorder=3, alpha=0.7,
        )

        ax.set_xlim(0.55, 1.05)
        ax.set_ylim(0.55, 1.05)
        ax.set_xlabel("Utility Score (US)", labelpad=6)
        ax.set_ylabel("Privacy Score (PS)", labelpad=6)
        ax.set_title(f"Dominio: {dominio}")
        ax.grid(True, alpha=0.3, linestyle=":")

        # Diagonal de referencia PS = US
        ax.plot([0.55, 1.05], [0.55, 1.05], color="#BDC3C7",
                linewidth=0.8, linestyle=":", zorder=1)

    # Leyenda global
    handles = [
        mpatches.Patch(color=COLORES[e], label=ETIQUETAS[e])
        for e in ESTRATEGIAS_ORDEN
    ]
    fig.legend(
        handles=handles,
        loc="lower center",
        ncol=3,
        bbox_to_anchor=(0.5, -0.04),
        frameon=True,
        edgecolor="#BDC3C7",
    )

    plt.tight_layout()
    plt.savefig(ruta_salida + ".png")
    plt.savefig(ruta_salida + ".pdf")
    plt.close()
    print(f"  → {ruta_salida}.png / .pdf")


# ---------------------------------------------------------------------------
# Figura 2 — Comparativa de métricas por estrategia (barras agrupadas)
# ---------------------------------------------------------------------------

def figura_comparativa_metricas(df: pd.DataFrame, ruta_salida: str) -> None:
    """
    Genera un gráfico de barras agrupadas con las medias globales de PS,
    US y PAU para cada estrategia, con barras de error (±1 desviación
    estándar) para mostrar la variabilidad.
    """
    medias  = df.groupby("estrategia")[["PS", "US", "PAU"]].mean()
    desv    = df.groupby("estrategia")[["PS", "US", "PAU"]].std()

    medias  = medias.reindex(ESTRATEGIAS_ORDEN)
    desv    = desv.reindex(ESTRATEGIAS_ORDEN)

    metricas  = ["PS", "US", "PAU"]
    n_grupos  = len(metricas)
    n_barras  = len(ESTRATEGIAS_ORDEN)
    ancho     = 0.22
    x         = np.arange(n_grupos)

    fig, ax = plt.subplots(figsize=(10, 6))

    for i, estrategia in enumerate(ESTRATEGIAS_ORDEN):
        offsets = x + (i - 1) * ancho
        ax.bar(
            offsets,
            medias.loc[estrategia, metricas],
            width=ancho,
            color=COLORES[estrategia],
            label=ETIQUETAS[estrategia],
            alpha=0.88,
            yerr=desv.loc[estrategia, metricas],
            error_kw={"elinewidth": 1.2, "capsize": 4, "ecolor": "#555"},
        )

    ax.set_xticks(x)
    ax.set_xticklabels(["Privacy Score (PS)", "Utility Score (US)",
                         "PAU Index"], fontsize=11)
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("Valor medio (± 1 SD)", labelpad=8)
    ax.set_title("Comparativa global de métricas por estrategia de anonimización",
                 pad=14)
    ax.legend(loc="upper left", frameon=True, edgecolor="#BDC3C7")
    ax.grid(axis="y", alpha=0.3, linestyle=":")

    # Línea de referencia en 1.0
    ax.axhline(1.0, color="#BDC3C7", linewidth=0.8, linestyle="--")

    # Anotar valores medios sobre cada barra
    for i, estrategia in enumerate(ESTRATEGIAS_ORDEN):
        for j, metrica in enumerate(metricas):
            valor = medias.loc[estrategia, metrica]
            offset = j + (i - 1) * ancho
            ax.text(
                offset, valor + desv.loc[estrategia, metrica] + 0.02,
                f"{valor:.3f}",
                ha="center", va="bottom", fontsize=8,
                color=COLORES[estrategia],
            )

    plt.tight_layout()
    plt.savefig(ruta_salida + ".png")
    plt.savefig(ruta_salida + ".pdf")
    plt.close()
    print(f"  → {ruta_salida}.png / .pdf")


# ---------------------------------------------------------------------------
# Figura 3 — Tasa de éxito adversarial por estrategia y dominio (H3)
# ---------------------------------------------------------------------------

def figura_adversarial(df_adv: pd.DataFrame, ruta_salida: str) -> None:
    """
    Genera dos subplots para el experimento adversarial:
        - Izquierda: tasa de éxito media del atacante por dominio y estrategia.
        - Derecha: proporción de ataques con al menos un atributo inferido
                   correctamente (ataque_exitoso), comparando B vs C.

    Esta figura es la representación visual directa de H3.
    """
    colores_adv = {
        "B_Placeholder": "#154360",   # azul muy oscuro
        "C_Sintetica":   "#AED6F1",   # azul muy claro
    }

    fig, axes = plt.subplots(1, 2, figsize=(13, 6))
    fig.suptitle(
        "Experimento adversarial de re-identificación (H3)",
        fontsize=14, fontweight="bold",
    )

    # --- Subplot izquierdo: tasa de éxito por dominio ---
    ax = axes[0]
    df_sub = df_adv[df_adv["estrategia"].isin(["B_Placeholder", "C_Sintetica"])]
    medias_dom = df_sub.groupby(["dominio", "estrategia"])["tasa_exito"].mean().reset_index()

    x     = np.arange(len(DOMINIOS_ORDEN))
    ancho = 0.35

    for i, estrategia in enumerate(["B_Placeholder", "C_Sintetica"]):
        vals = [
            medias_dom.query(f"dominio == '{d}' and estrategia == '{estrategia}'"
                             )["tasa_exito"].values[0]
            if len(medias_dom.query(f"dominio == '{d}' and estrategia == '{estrategia}'")) > 0
            else 0.0
            for d in DOMINIOS_ORDEN
        ]
        ax.bar(
            x + (i - 0.5) * ancho,
            vals,
            width=ancho,
            color=colores_adv[estrategia],
            label=ETIQUETAS[estrategia],
            alpha=0.88,
        )

    ax.set_xticks(x)
    ax.set_xticklabels(DOMINIOS_ORDEN)
    ax.set_ylim(0, 0.5)
    ax.set_ylabel("Tasa de éxito media del atacante")
    ax.set_title("Tasa de éxito por dominio")
    ax.legend(frameon=True, edgecolor="#BDC3C7")
    ax.grid(axis="y", alpha=0.3, linestyle=":")

    # --- Subplot derecho: proporción de ataques exitosos global ---
    ax2 = axes[1]
    global_exitosos = df_sub.groupby("estrategia")["ataque_exitoso"].mean() * 100

    bars = ax2.bar(
        ["B — Placeholder", "C — Síntesis\nficticia"],
        [global_exitosos.get("B_Placeholder", 0),
         global_exitosos.get("C_Sintetica",   0)],
        color=[colores_adv["B_Placeholder"], colores_adv["C_Sintetica"]],
        width=0.45,
        alpha=0.88,
    )

    for bar, val in zip(bars, [global_exitosos.get("B_Placeholder", 0),
                                global_exitosos.get("C_Sintetica", 0)]):
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 1.5,
            f"{val:.1f}%",
            ha="center", fontsize=13, fontweight="bold",
        )

    ax2.set_ylim(0, 75)
    ax2.set_ylabel("Prompts con ataque exitoso (%)")
    ax2.set_title("Vulnerabilidad global a re-identificación")
    ax2.grid(axis="y", alpha=0.3, linestyle=":")

    plt.tight_layout()
    plt.savefig(ruta_salida + ".png")
    plt.savefig(ruta_salida + ".pdf")
    plt.close()
    print(f"  → {ruta_salida}.png / .pdf")


# ---------------------------------------------------------------------------
# Figura 4 — Trade-off score por dominio (H2)
# ---------------------------------------------------------------------------

def figura_tradeoff_dominios(df: pd.DataFrame, ruta_salida: str) -> None:
    """
    Genera un boxplot del trade-off score (PS - US) por dominio, ordenados
    de mayor a menor severidad. Ilustra directamente H2 mostrando que el
    dominio médico concentra los valores más altos del trade-off.
    """
    df_plot = df.copy()
    df_plot["tradeoff"] = df_plot["PS"] - df_plot["US"]

    # Ordenar dominios por media de trade-off descendente
    orden = (
        df_plot.groupby("dominio")["tradeoff"]
        .mean()
        .sort_values(ascending=False)
        .index.tolist()
    )

    fig, ax = plt.subplots(figsize=(10, 6))

    colores_dominio = {
        "Médico":     "#1B3A6B",  # azul muy oscuro
        "RRHH":       "#2471A3",  # azul oscuro
        "Legal":      "#5DADE2",  # azul medio
        "Financiero": "#AED6F1",  # azul claro
    }
    # Dominios con fondo claro necesitan texto oscuro para mantener contraste
    texto_oscuro = {"Legal", "Financiero"}

    datos_ordenados = [df_plot[df_plot["dominio"] == d]["tradeoff"].values for d in orden]
    bp = ax.boxplot(
        datos_ordenados,
        patch_artist=True,
        notch=False,
        widths=0.45,
        medianprops={"color": "white", "linewidth": 2.5},
        whiskerprops={"linewidth": 1.5},
        capprops={"linewidth": 1.5},
        flierprops={"marker": "o", "markersize": 4, "alpha": 0.4},
    )

    for patch, dominio in zip(bp["boxes"], orden):
        patch.set_facecolor(colores_dominio.get(dominio, "#95A5A6"))
        patch.set_alpha(0.85)

    # Superponer punto rojo con la media de cada dominio
    for i, datos in enumerate(datos_ordenados):
        ax.scatter(
            i + 1, np.mean(datos),
            color="red", s=60, zorder=5, marker="o",
            label="Media" if i == 0 else None,
        )

    ax.set_xticklabels(orden, fontsize=11)
    ax.set_ylabel("Trade-off score (PS − US)", labelpad=8)
    ax.set_title(
        "Severidad del trade-off privacidad–utilidad por dominio (H2)",
        pad=14,
    )
    ax.grid(axis="y", alpha=0.3, linestyle=":")
    ax.axhline(0, color="#BDC3C7", linewidth=0.8, linestyle="--")
    ax.legend(frameon=True, edgecolor="#BDC3C7")

    # Anotar la mediana de cada dominio en el lado opuesto al punto de media
    # para evitar solapamiento cuando ambos valores son próximos.
    for i, (dominio, datos) in enumerate(zip(orden, datos_ordenados)):
        mediana = np.median(datos)
        media   = np.mean(datos)
        if media >= mediana:
            y_texto, va = mediana - 0.025, "top"
        else:
            y_texto, va = mediana + 0.015, "bottom"
        ax.text(
            i + 1, y_texto,
            f"{mediana:.3f}",
            ha="center", va=va, fontsize=9,
            color="#1B3A6B" if dominio in texto_oscuro else "white",
            fontweight="bold",
        )

    plt.tight_layout()
    plt.savefig(ruta_salida + ".png")
    plt.savefig(ruta_salida + ".pdf")
    plt.close()
    print(f"  → {ruta_salida}.png / .pdf")


# ---------------------------------------------------------------------------
# Pipeline principal
# ---------------------------------------------------------------------------

def generar_visualizaciones() -> None:
    print("Cargando datos...")
    df_pipeline, df_adversarial = cargar_datos()

    os.makedirs("figuras", exist_ok=True)

    print("\nGenerando figuras...")

    figura_curvas_tradeoff(
        df_pipeline,
        "figuras/fig1_curvas_tradeoff"
    )
    figura_comparativa_metricas(
        df_pipeline,
        "figuras/fig2_comparativa_metricas"
    )
    figura_adversarial(
        df_adversarial,
        "figuras/fig3_experimento_adversarial"
    )
    figura_tradeoff_dominios(
        df_pipeline,
        "figuras/fig4_tradeoff_por_dominio"
    )

    print("\nTodas las figuras exportadas en 'figuras/'")
    print("Formatos: PNG (para Word/LaTeX) y PDF (vectorial, máxima calidad)")


if __name__ == "__main__":
    generar_visualizaciones()
