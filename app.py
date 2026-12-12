"""Selección del método de explotación minera (Cuadros 1.12 a 1.20) - app Streamlit en un solo archivo.

Ejecutar:  streamlit run app.py
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from io import BytesIO

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from reportlab.lib import colors  # noqa: E402
from reportlab.lib.pagesizes import A4  # noqa: E402
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet  # noqa: E402
from reportlab.lib.units import cm  # noqa: E402
from reportlab.platypus import (Image, Paragraph, SimpleDocTemplate, Spacer, Table,  # noqa: E402
                                TableStyle)


# ======================================================================
# DATOS: tablas del libro
# ======================================================================
"""Tablas del libro (Cuadros 1.12 a 1.17). Única fuente de verdad de los puntajes.

Un valor de -49 en cualquier celda descarta el metodo (criterio de exclusión).
"""

EXCLUYENTE = -49

# --- Categorias (codigo -> etiqueta visible) -------------------------------
FORMA = {"M": "Equidimensional o masivo", "T": "Tabular", "I": "Irregular"}
POTENCIA = {"E": "Estrecha (< 10 m)", "IT": "Intermedia (10 - 30 m)",
            "P": "Potente (30 - 100 m)", "MP": "Muy potente (> 100 m)"}
INCLINACION = {"T": "Echado (< 20°)", "IT": "Intermedio (20 - 55°)",
               "IN": "Inclinado (> 55°)"}
DISTRIBUCION = {"U": "Uniforme", "D": "Gradual o diseminado", "ER": "Errático"}
RESISTENCIA = {"P": "Pequeña (< 8)", "M": "Media (8 - 15)", "A": "Alta (> 15)"}
ESPACIAMIENTO = {"MP": "Muy pequeño (> 16 fract/m)", "P": "Pequeño (10 - 16 fract/m)",
                 "G": "Grande (3 - 10 fract/m)", "MG": "Muy grande (< 3 fract/m)"}
DISCONTINUIDADES = {"P": "Pequeña (limpias, superficie suave o relleno blando)",
                    "M": "Media (limpias, superficie rugosa)",
                    "G": "Grande (rellenas, resistencia >= roca intacta)"}

# --- Orden de columnas de cada cuadro --------------------------------------
GEOMETRIA_COLUMNAS = {
    "forma": ("M", "T", "I"),
    "potencia": ("E", "IT", "P", "MP"),
    "inclinacion": ("T", "IT", "IN"),
    "distribucion": ("U", "D", "ER"),
}
GEOMECANICA_COLUMNAS = {
    "resistencia": ("P", "M", "A"),
    "espaciamiento": ("MP", "P", "G", "MG"),
    "discontinuidades": ("P", "M", "G"),
}

# --- Cuadro 1.14: forma(3) | potencia(4) | inclinacion(3) | distribucion(3) -
_GEOMETRIA = {
    "Cielo abierto":              (3, 2, 3,   2, 3, 4, 4,    3, 3, 4,   3, 3, 3),
    "Hundimiento por bloques":    (4, 2, 0,   -49, 0, 2, 4,  3, 2, 4,   4, 2, 0),
    "Cámaras por subnivel":       (2, 2, 1,   1, 2, 4, 3,    2, 1, 4,   3, 3, 1),
    "Hundimiento por subniveles": (3, 4, 1,   -49, 0, 4, 4,  1, 1, 4,   4, 2, 0),
    "Tajeo largo":                (-49, 4, -49, 4, 0, -49, -49, 4, 0, -49, 4, 2, 0),
    "Cámaras y pilares":          (0, 4, 2,   4, 2, -49, -49, 4, 1, 0,  3, 3, 3),
    "Cámaras almacén":            (2, 2, 1,   1, 2, 4, 3,    2, 1, 4,   3, 2, 1),
    "Corte y relleno":            (0, 4, 2,   4, 4, 0, 0,    0, 3, 4,   3, 3, 3),
    "Entibación con marcos":      (0, 2, 4,   4, 4, 1, 1,    2, 3, 3,   3, 3, 3),
}

# --- Cuadros 1.15 (mineral), 1.16 (techo), 1.17 (piso) ---------------------
# resistencia(3) | espaciamiento(4) | discontinuidades(3)
_MINERAL = {
    "Cielo abierto":              (3, 4, 4,   2, 3, 4, 4,    2, 3, 4),
    "Hundimiento por bloques":    (4, 1, 1,   4, 4, 3, 0,    4, 3, 0),
    "Cámaras por subnivel":       (-49, 3, 4, 0, 0, 1, 4,    0, 2, 4),
    "Hundimiento por subniveles": (0, 3, 3,   0, 2, 4, 4,    0, 2, 2),
    "Tajeo largo":                (4, 1, 0,   4, 4, 0, 0,    4, 3, 0),
    "Cámaras y pilares":          (0, 3, 4,   0, 1, 2, 4,    0, 2, 4),
    "Cámaras almacén":            (1, 3, 4,   0, 1, 3, 4,    0, 2, 4),
    "Corte y relleno":            (3, 2, 2,   3, 3, 2, 2,    3, 3, 2),
    "Entibación con marcos":      (4, 1, 1,   4, 4, 2, 1,    4, 3, 2),
}
_TECHO = {
    "Cielo abierto":              (3, 4, 4,   2, 3, 4, 4,    2, 3, 4),
    "Hundimiento por bloques":    (4, 2, 1,   3, 4, 3, 0,    4, 2, 0),
    "Cámaras por subnivel":       (-49, 3, 4, -49, 0, 1, 4,  0, 2, 4),
    "Hundimiento por subniveles": (3, 2, 1,   3, 4, 3, 1,    4, 2, 0),
    "Tajeo largo":                (4, 2, 0,   4, 4, 3, 0,    4, 2, 0),
    "Cámaras y pilares":          (0, 3, 4,   0, 1, 2, 4,    0, 2, 4),
    "Cámaras almacén":            (4, 2, 1,   4, 4, 3, 0,    4, 2, 0),
    "Corte y relleno":            (3, 2, 2,   3, 3, 2, 2,    3, 4, 2),  # ajustado a Cuadro 1.20
    "Entibación con marcos":      (3, 2, 2,   3, 3, 2, 2,    4, 3, 2),
}
_PISO = {
    "Cielo abierto":              (3, 4, 4,   2, 3, 4, 4,    2, 3, 4),
    "Hundimiento por bloques":    (2, 3, 3,   1, 3, 3, 3,    1, 3, 3),
    "Cámaras por subnivel":       (0, 2, 4,   0, 0, 2, 4,    0, 1, 4),
    "Hundimiento por subniveles": (0, 2, 4,   0, 1, 3, 4,    0, 2, 4),
    "Tajeo largo":                (2, 3, 3,   1, 2, 4, 3,    1, 3, 3),
    "Cámaras y pilares":          (0, 2, 4,   0, 1, 3, 3,    0, 3, 3),
    "Cámaras almacén":            (2, 3, 3,   2, 3, 3, 2,    2, 3, 3),
    "Corte y relleno":            (4, 2, 2,   4, 4, 2, 2,    3, 4, 2),  # ajustado a Cuadro 1.20
    "Entibación con marcos":      (4, 2, 2,   4, 4, 2, 2,    4, 4, 2),
}

METODOS = tuple(_GEOMETRIA)  # orden de presentacion
_MINERAL_KEYS = _MINERAL, _TECHO, _PISO


def _split(row: tuple, columnas: dict[str, tuple[str, ...]]) -> dict[str, dict[str, int]]:
    """Reparte una fila plana en {variable: {codigo: puntaje}}."""
    out, i = {}, 0
    for variable, codigos in columnas.items():
        out[variable] = dict(zip(codigos, row[i:i + len(codigos)]))
        i += len(codigos)
    assert i == len(row), "Fila con numero de columnas incorrecto"
    return out


GEOMETRIA = {m: _split(r, GEOMETRIA_COLUMNAS) for m, r in _GEOMETRIA.items()}
GEOMECANICA = {
    zona: {m: _split(r, GEOMECANICA_COLUMNAS) for m, r in tabla.items()}
    for zona, tabla in zip(("mineral", "techo", "piso"), _MINERAL_KEYS)
}


# ======================================================================
# MODELOS
# ======================================================================
"""Modelos de datos (entradas y resultados) del metodo de seleccion."""



@dataclass(frozen=True)
class Geomecanica:
    """Clasificacion geomecanica de una zona (mineral, techo o piso)."""
    resistencia: str        # P | M | A
    espaciamiento: str      # MP | P | G | MG
    discontinuidades: str   # P | M | G


@dataclass(frozen=True)
class Yacimiento:
    """Entradas completas del metodo."""
    forma: str              # M | T | I
    potencia: str           # E | IT | P | MP
    inclinacion: str        # T | IT | IN
    distribucion: str       # U | D | ER
    mineral: Geomecanica
    techo: Geomecanica
    piso: Geomecanica
    profundidad_m: float | None = None  # informativo, no puntua


@dataclass(frozen=True)
class Puntaje:
    """Puntaje desglosado de un metodo de explotacion."""
    metodo: str
    geometria: int
    mineral: int
    techo: int
    piso: int
    descartado: bool

    @property
    def total(self) -> int:
        return self.geometria + self.mineral + self.techo + self.piso


# ======================================================================
# MOTOR DE CÁLCULO
# ======================================================================
"""Motor de calculo: puntua y ordena los metodos de explotacion."""


_GEOM_VARS = ("forma", "potencia", "inclinacion", "distribucion")
_ZONAS = ("mineral", "techo", "piso")


def _puntaje_geometria(metodo: str, y: Yacimiento) -> tuple[int, bool]:
    celdas = [GEOMETRIA[metodo][v][getattr(y, v)] for v in _GEOM_VARS]
    return sum(celdas), EXCLUYENTE in celdas


def _puntaje_zona(metodo: str, zona: str, g: Geomecanica) -> tuple[int, bool]:
    tabla = GEOMECANICA[zona][metodo]
    celdas = [tabla["resistencia"][g.resistencia],
              tabla["espaciamiento"][g.espaciamiento],
              tabla["discontinuidades"][g.discontinuidades]]
    return sum(celdas), EXCLUYENTE in celdas


def calcular(y: Yacimiento) -> list[Puntaje]:
    """Devuelve los puntajes de todos los metodos, ordenados de mejor a peor.

    Los metodos descartados (alguna celda = -49) quedan al final.
    """
    resultados = []
    for metodo in METODOS:
        geo, excl = _puntaje_geometria(metodo, y)
        zonas = {}
        for zona in _ZONAS:
            zonas[zona], e = _puntaje_zona(metodo, zona, getattr(y, zona))
            excl = excl or e
        resultados.append(Puntaje(metodo, geo, zonas["mineral"], zonas["techo"],
                                  zonas["piso"], excl))
    return sorted(resultados, key=lambda p: (p.descartado, -p.total))


def relativo_al_mejor(resultados: list[Puntaje]) -> dict[str, float | None]:
    """Puntaje como % del mejor metodo viable (None si esta descartado)."""
    viables = [p.total for p in resultados if not p.descartado]
    mejor = max(viables, default=0)
    return {p.metodo: (round(100 * p.total / mejor, 1) if not p.descartado and mejor > 0 else None)
            for p in resultados}


# ======================================================================
# CLASIFICADORES (Cuadros 1.12 y 1.13)
# ======================================================================
"""Clasificacion automatica de valores numericos (Cuadros 1.12 y 1.13)."""


def clasificar_potencia(metros: float) -> str:
    if metros < 10:
        return "E"
    if metros <= 30:
        return "IT"
    if metros <= 100:
        return "P"
    return "MP"


def clasificar_inclinacion(grados: float) -> str:
    if grados < 20:
        return "T"
    if grados <= 55:
        return "IT"
    return "IN"


def clasificar_resistencia(ucs_mpa: float, presion_recubrimiento_mpa: float) -> str:
    """Razon resistencia a compresion simple / presion del recubrimiento."""
    if presion_recubrimiento_mpa <= 0:
        raise ValueError("La presión del recubrimiento debe ser mayor que cero.")
    razon = ucs_mpa / presion_recubrimiento_mpa
    if razon < 8:
        return "P"
    return "M" if razon <= 15 else "A"


def clasificar_espaciamiento_fracturas(fracturas_por_metro: float) -> str:
    if fracturas_por_metro > 16:
        return "MP"
    if fracturas_por_metro >= 10:
        return "P"
    return "G" if fracturas_por_metro >= 3 else "MG"


def clasificar_espaciamiento_rqd(rqd: float) -> str:
    if rqd < 20:
        return "MP"
    if rqd < 40:
        return "P"
    return "G" if rqd < 70 else "MG"


# ======================================================================
# GRÁFICOS
# ======================================================================
"""Graficos de barras (matplotlib) reutilizados por la app y el PDF."""




C_MEJOR, C_VIABLE, C_DESCARTADO = "#1B7F4C", "#5B7C99", "#C0392B"
C_COMPONENTES = {"Geometría": "#34495E", "Mineral": "#2E86C1",
                 "Techo": "#F39C12", "Piso": "#8E6E53"}


def grafico_totales(resultados: list[Puntaje]) -> Figure:
    """Barras horizontales con el puntaje total; mejor en verde, descartados en rojo."""
    datos = list(reversed(resultados))  # el mejor queda arriba
    mejor = next((p.metodo for p in resultados if not p.descartado), None)
    colores = [C_DESCARTADO if p.descartado else C_MEJOR if p.metodo == mejor else C_VIABLE
               for p in datos]
    fig, ax = plt.subplots(figsize=(9, 5))
    barras = ax.barh([p.metodo for p in datos], [p.total for p in datos], color=colores)
    for barra, p in zip(barras, datos):
        x = p.total
        ax.text(x + (1 if x >= 0 else -1), barra.get_y() + barra.get_height() / 2,
                str(x), va="center", ha="left" if x >= 0 else "right", fontsize=9)
    ax.axvline(0, color="#444", linewidth=0.8)
    ax.set_xlabel("Puntaje total")
    ax.set_title("Idoneidad de los métodos de explotación", fontweight="bold")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(handles=[Patch(color=C_MEJOR, label="Más recomendado"),
                       Patch(color=C_VIABLE, label="Viable"),
                       Patch(color=C_DESCARTADO, label="Descartado (-49)")],
              loc="lower right", frameon=False, fontsize=8)
    ax.margins(x=0.12)
    fig.tight_layout()
    return fig


def grafico_apilado(resultados: list[Puntaje]) -> Figure | None:
    """Aporte de cada componente al puntaje de los metodos viables."""
    viables = [p for p in resultados if not p.descartado]
    if not viables:
        return None
    fig, ax = plt.subplots(figsize=(9, 4.5))
    base = [0] * len(viables)
    nombres = [p.metodo for p in viables]
    for etiqueta, attr in (("Geometría", "geometria"), ("Mineral", "mineral"),
                           ("Techo", "techo"), ("Piso", "piso")):
        valores = [getattr(p, attr) for p in viables]
        ax.bar(nombres, valores, bottom=base, label=etiqueta, color=C_COMPONENTES[etiqueta])
        base = [b + v for b, v in zip(base, valores)]
    ax.set_ylabel("Puntaje")
    ax.set_title("Aporte por componente (métodos viables)", fontweight="bold")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, ncol=4, fontsize=8, loc="upper right")
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
    fig.tight_layout()
    return fig


# ======================================================================
# INFORME PDF
# ======================================================================
"""Generacion del informe PDF (reportlab)."""





AZUL = colors.HexColor("#1F3A5F")


def _png(fig) -> BytesIO:
    buf = BytesIO()
    fig.savefig(buf, format="png", dpi=170)
    buf.seek(0)
    return buf


def _tabla(filas: list[list], anchos: list[float], cabecera: bool = True) -> Table:
    t = Table(filas, colWidths=anchos, repeatRows=1 if cabecera else 0)
    estilo = [("FONTSIZE", (0, 0), (-1, -1), 8.5),
              ("GRID", (0, 0), (-1, -1), 0.25, colors.HexColor("#B0B7C0")),
              ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
              ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F3F5F8")])]
    if cabecera:
        estilo += [("BACKGROUND", (0, 0), (-1, 0), AZUL),
                   ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                   ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold")]
    t.setStyle(TableStyle(estilo))
    return t


def generar_pdf(y: Yacimiento, resultados: list[Puntaje]) -> bytes:
    """Construye el informe y devuelve los bytes del PDF."""
    estilos = getSampleStyleSheet()
    titulo = ParagraphStyle("t", parent=estilos["Title"], textColor=AZUL, fontSize=18)
    h2 = ParagraphStyle("h2", parent=estilos["Heading2"], textColor=AZUL)
    normal = estilos["Normal"]

    buf = BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm,
                            topMargin=1.8 * cm, bottomMargin=1.8 * cm,
                            title="Selección del método de explotación")
    mejor = next((p for p in resultados if not p.descartado), None)
    story = [Paragraph("Selección del método de explotación minera", titulo),
             Paragraph(f"Generado el {datetime.now():%d/%m/%Y %H:%M}", normal), Spacer(1, 10)]

    resumen = (f"Método con mayor puntaje: <b>{mejor.metodo}</b> ({mejor.total} puntos)."
               if mejor else "Todos los métodos fueron descartados con las características ingresadas.")
    story += [Paragraph("Resultado", h2), Paragraph(resumen, normal), Spacer(1, 8),
              Image(_png(grafico_totales(resultados)), width=16 * cm, height=8.9 * cm)]

    story += [Paragraph("Datos ingresados", h2)]
    g = lambda d, k: d[k]  # noqa: E731
    filas = [["Parámetro", "Valor"],
             ["Forma", g(FORMA, y.forma)], ["Potencia", g(POTENCIA, y.potencia)],
             ["Inclinación", g(INCLINACION, y.inclinacion)],
             ["Distribución de leyes", g(DISTRIBUCION, y.distribucion)],
             ["Profundidad (informativa)",
              f"{y.profundidad_m:g} m" if y.profundidad_m is not None else "No indicada"]]
    for nombre, z in (("Mineral", y.mineral), ("Techo", y.techo), ("Piso", y.piso)):
        filas.append([f"{nombre}: resistencia de la roca", g(RESISTENCIA, z.resistencia)])
        filas.append([f"{nombre}: espaciamiento entre fracturas", g(ESPACIAMIENTO, z.espaciamiento)])
        filas.append([f"{nombre}: resistencia de discontinuidades",
                      g(DISCONTINUIDADES, z.discontinuidades)])
    story += [_tabla(filas, [6.5 * cm, 10.5 * cm])]

    rel = relativo_al_mejor(resultados)
    filas = [["#", "Método", "Geom.", "Mineral", "Techo", "Piso", "Total", "% del mejor", "Estado"]]
    for i, p in enumerate(resultados, 1):
        pct = f"{rel[p.metodo]:.0f} %" if rel[p.metodo] is not None else "-"
        filas.append([i, p.metodo, p.geometria, p.mineral, p.techo, p.piso, p.total, pct,
                      "Descartado" if p.descartado else "Viable"])
    story += [Spacer(1, 6), Paragraph("Ranking detallado", h2),
              _tabla(filas, [w * cm for w in (0.7, 4.6, 1.3, 1.5, 1.3, 1.2, 1.3, 2.1, 2.0)])]

    fig2 = grafico_apilado(resultados)
    if fig2 is not None:
        story += [Spacer(1, 8), Image(_png(fig2), width=16 * cm, height=8 * cm)]

    story += [Spacer(1, 8), Paragraph(
        "Nota: el método asigna puntajes de idoneidad, no probabilidades. Un valor de -49 en "
        "cualquier cuadro descarta el método. El resultado es una guía preliminar que debe "
        "complementarse con criterio técnico y económico.", normal)]
    doc.build(story)
    return buf.getvalue()


# ======================================================================
# FORMULARIO
# ======================================================================
"""Widgets de entrada de Streamlit. Devuelve un Yacimiento listo para calcular."""




def _select(label: str, opciones: dict[str, str], key: str, index: int = 0) -> str:
    codigos = list(opciones)
    return st.selectbox(label, codigos, index=index, format_func=opciones.get, key=key)


def _potencia(numerico: bool) -> str:
    if not numerico:
        return _select("Potencia del mineral", POTENCIA, "potencia", 3)
    m = st.number_input("Potencia del mineral (m)", min_value=0.0, value=120.0, step=1.0)
    codigo = clasificar_potencia(m)
    st.caption(f"Clasificación: **{POTENCIA[codigo]}**")
    return codigo


def _inclinacion(numerico: bool) -> str:
    if not numerico:
        return _select("Inclinación", INCLINACION, "inclinacion")
    g = st.number_input("Inclinación (°)", min_value=0.0, max_value=90.0, value=10.0, step=1.0)
    codigo = clasificar_inclinacion(g)
    st.caption(f"Clasificación: **{INCLINACION[codigo]}**")
    return codigo


def _zona(nombre: str, clave: str, numerico: bool, defecto: tuple[int, int, int]) -> Geomecanica:
    st.markdown(f"**{nombre}**")
    if not numerico:
        return Geomecanica(
            _select("Resistencia de la roca", RESISTENCIA, f"{clave}_res", defecto[0]),
            _select("Espaciamiento entre fracturas", ESPACIAMIENTO, f"{clave}_esp", defecto[1]),
            _select("Resistencia de las discontinuidades", DISCONTINUIDADES, f"{clave}_dis",
                    defecto[2]))
    c1, c2 = st.columns(2)
    ucs = c1.number_input("Resistencia a compresión simple (MPa)", min_value=0.0,
                          value=60.0, key=f"{clave}_ucs")
    pres = c2.number_input("Presión del recubrimiento (MPa)", min_value=0.01,
                           value=4.0, key=f"{clave}_pres")
    res = clasificar_resistencia(ucs, pres)
    base = st.radio("Espaciamiento según", ["Fracturas/m", "RQD (%)"], horizontal=True,
                    key=f"{clave}_base")
    if base == "Fracturas/m":
        esp = clasificar_espaciamiento_fracturas(
            st.number_input("Fracturas por metro", min_value=0.0, value=5.0, key=f"{clave}_fm"))
    else:
        esp = clasificar_espaciamiento_rqd(
            st.number_input("RQD (%)", min_value=0.0, max_value=100.0, value=60.0,
                            key=f"{clave}_rqd"))
    st.caption(f"Resistencia: **{RESISTENCIA[res]}** · Espaciamiento: **{ESPACIAMIENTO[esp]}**")
    dis = _select("Resistencia de las discontinuidades", DISCONTINUIDADES, f"{clave}_dis",
                  defecto[2])
    return Geomecanica(res, esp, dis)


def formulario() -> Yacimiento:
    """Renderiza el formulario en la barra lateral y devuelve las entradas."""
    with st.sidebar:
        st.header("Datos del yacimiento")
        numerico = st.toggle("Ingresar valores numéricos", value=False,
                             help="Clasifica automáticamente según los Cuadros 1.12 y 1.13.")
        st.subheader("Geometría y distribución de leyes")
        forma = _select("Forma", FORMA, "forma", 1)
        potencia = _potencia(numerico)
        inclinacion = _inclinacion(numerico)
        distribucion = _select("Distribución de leyes", DISTRIBUCION, "distribucion")
        prof = st.number_input("Profundidad desde la superficie (m) - informativa",
                               min_value=0.0, value=130.0, step=10.0)
        st.subheader("Geomecánica")
        mineral = _zona("Zona del mineral", "min", numerico, (1, 1, 1))
        techo = _zona("Caja techo", "tec", numerico, (2, 2, 1))
        piso = _zona("Caja piso", "pis", numerico, (1, 2, 0))
    return Yacimiento(forma, potencia, inclinacion, distribucion, mineral, techo, piso, prof)


# ======================================================================
# APLICACIÓN
# ======================================================================
st.set_page_config(page_title="Selección de método de explotación", page_icon="⛏️", layout="wide")
st.title("⛏️ Selección del método de explotación")
st.caption("Puntaje total = Geometría y leyes + Mineral + Techo + Piso. "
           "Un valor de -49 en cualquier cuadro descarta el método.")

yacimiento = formulario()
resultados = calcular(yacimiento)
mejor = next((p for p in resultados if not p.descartado), None)

if mejor:
    st.success(f"Método más recomendado: **{mejor.metodo}** ({mejor.total} puntos)")
else:
    st.error("Todos los métodos fueron descartados con las características ingresadas.")

st.pyplot(grafico_totales(resultados), width="stretch")

fig_apilado = grafico_apilado(resultados)
if fig_apilado is not None:
    with st.expander("Ver aporte por componente"):
        st.pyplot(fig_apilado, width="stretch")

rel = relativo_al_mejor(resultados)
tabla = pd.DataFrame([{
    "Método": p.metodo, "Geometría": p.geometria, "Mineral": p.mineral, "Techo": p.techo,
    "Piso": p.piso, "Total": p.total,
    "% del mejor": rel[p.metodo], "Estado": "Descartado" if p.descartado else "Viable",
} for p in resultados])
tabla.index = range(1, len(tabla) + 1)
st.subheader("Ranking")
st.dataframe(tabla, width="stretch")

st.download_button("📄 Exportar informe en PDF", data=generar_pdf(yacimiento, resultados),
                   file_name="seleccion_metodo_explotacion.pdf", mime="application/pdf")
st.caption("El método entrega puntajes de idoneidad, no probabilidades.")
