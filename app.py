"""Selección del método de explotación minera (Cuadros 1.12 a 1.20).

Ejecutar:  streamlit run app.py
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from io import BytesIO

import matplotlib
import numpy as np
import plotly.graph_objects as go
from matplotlib.colors import LinearSegmentedColormap

matplotlib.use("Agg")
import logging  # noqa: E402

logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from reportlab.lib import colors  # noqa: E402
from reportlab.lib.pagesizes import A4  # noqa: E402
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet  # noqa: E402
from reportlab.lib.units import cm  # noqa: E402
from reportlab.platypus import (Image, Paragraph, SimpleDocTemplate, Spacer, Table,  # noqa: E402
                                TableStyle)

# ===================== DATOS (Cuadros 1.12 a 1.17) =====================
EXCLUYENTE = -49  # descarta el método

FORMA = {"M": "Equidimensional o masivo", "T": "Tabular", "I": "Irregular"}
POTENCIA = {"E": "Estrecha (< 10 m)", "IT": "Intermedia (10 - 30 m)",
            "P": "Potente (30 - 100 m)", "MP": "Muy potente (> 100 m)"}
INCLINACION = {"T": "Echado (< 20°)", "IT": "Intermedio (20 - 55°)", "IN": "Inclinado (> 55°)"}
DISTRIBUCION = {"U": "Uniforme", "D": "Gradual o diseminado", "ER": "Errático"}
RESISTENCIA = {"P": "Pequeña (< 8)", "M": "Media (8 - 15)", "A": "Alta (> 15)"}
ESPACIAMIENTO = {"MP": "Muy pequeño (> 16 fract/m)", "P": "Pequeño (10 - 16 fract/m)",
                 "G": "Grande (3 - 10 fract/m)", "MG": "Muy grande (< 3 fract/m)"}
DISCONTINUIDADES = {"P": "Pequeña (limpias, superficie suave o relleno blando)",
                    "M": "Media (limpias, superficie rugosa)",
                    "G": "Grande (rellenas, resistencia >= roca intacta)"}

GEOMETRIA_COLUMNAS = {"forma": ("M", "T", "I"), "potencia": ("E", "IT", "P", "MP"),
                      "inclinacion": ("T", "IT", "IN"), "distribucion": ("U", "D", "ER")}
GEOMECANICA_COLUMNAS = {"resistencia": ("P", "M", "A"), "espaciamiento": ("MP", "P", "G", "MG"),
                        "discontinuidades": ("P", "M", "G")}

# Cuadro 1.14: forma(3) | potencia(4) | inclinacion(3) | distribucion(3)
_GEOMETRIA = {
    "Cielo abierto":              (3, 2, 3,   2, 3, 4, 4,    3, 3, 4,   3, 3, 3),
    "Hundimiento por bloques":    (4, 2, 0,   -49, 0, 2, 4,  3, 2, 4,   4, 2, 0),
    "Cámaras por subnivel":       (2, 2, 1,   1, 2, 4, 3,    2, 1, 4,   3, 3, 1),
    "Hundimiento por subniveles": (3, 4, 1,   -49, 0, 4, 4,  1, 1, 4,   4, 2, 0),
    "Tajeo largo":                (-49, 0, -49, 4, 0, -49, -49, 4, 0, -49, 4, 2, 0),
    "Cámaras y pilares":          (0, 4, 2,   4, 2, -49, -49, 4, 1, 0,  3, 3, 3),
    "Cámaras almacén":            (2, 2, 1,   1, 2, 4, 3,    2, 1, 4,   3, 2, 1),
    "Corte y relleno":            (0, 4, 2,   4, 4, 0, 0,    0, 3, 4,   3, 3, 3),
    "Entibación con marcos":      (0, 2, 4,   4, 4, 1, 1,    2, 3, 3,   3, 3, 3),
}
# Cuadros 1.15 a 1.17: resistencia(3) | espaciamiento(4) | discontinuidades(3)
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
    "Corte y relleno":            (3, 2, 2,   3, 3, 2, 2,    4, 3, 2),
    "Entibación con marcos":      (3, 2, 2,   3, 3, 2, 2,    4, 3, 2),
}
_PISO = {
    "Cielo abierto":              (3, 4, 4,   2, 3, 4, 4,    2, 3, 4),
    "Hundimiento por bloques":    (2, 3, 3,   1, 3, 3, 3,    1, 3, 3),
    "Cámaras por subnivel":       (0, 2, 4,   0, 0, 2, 4,    0, 1, 4),
    "Hundimiento por subniveles": (0, 2, 4,   0, 1, 3, 4,    0, 2, 4),
    "Tajeo largo":                (2, 3, 3,   1, 2, 4, 3,    1, 3, 3),
    "Cámaras y pilares":          (0, 2, 4,   0, 1, 3, 3,    0, 3, 3),
    "Cámaras almacén":            (2, 3, 3,   2, 3, 3, 2,    2, 2, 3),
    "Corte y relleno":            (4, 2, 2,   4, 4, 2, 2,    4, 4, 2),
    "Entibación con marcos":      (4, 2, 2,   4, 4, 2, 2,    4, 4, 2),
}
METODOS = tuple(_GEOMETRIA)


def _split(row, columnas):
    out, i = {}, 0
    for variable, codigos in columnas.items():
        out[variable] = dict(zip(codigos, row[i:i + len(codigos)]))
        i += len(codigos)
    assert i == len(row), "Fila con número de columnas incorrecto"
    return out


GEOMETRIA = {m: _split(r, GEOMETRIA_COLUMNAS) for m, r in _GEOMETRIA.items()}
GEOMECANICA = {zona: {m: _split(r, GEOMECANICA_COLUMNAS) for m, r in tabla.items()}
               for zona, tabla in zip(("mineral", "techo", "piso"), (_MINERAL, _TECHO, _PISO))}


# ===================== MODELOS Y CÁLCULO =====================
@dataclass(frozen=True)
class Geomecanica:
    resistencia: str
    espaciamiento: str
    discontinuidades: str


@dataclass(frozen=True)
class Yacimiento:
    forma: str
    potencia: str
    inclinacion: str
    distribucion: str
    mineral: Geomecanica
    techo: Geomecanica
    piso: Geomecanica
    profundidad_m: float | None = None


@dataclass(frozen=True)
class Puntaje:
    metodo: str
    geometria: int
    mineral: int
    techo: int
    piso: int
    descartado: bool

    @property
    def total(self):
        return self.geometria + self.mineral + self.techo + self.piso


def calcular(y):
    resultados = []
    for metodo in METODOS:
        celdas = [GEOMETRIA[metodo][v][getattr(y, v)] for v in GEOMETRIA_COLUMNAS]
        geo, excl = sum(celdas), EXCLUYENTE in celdas
        zonas = []
        for zona in ("mineral", "techo", "piso"):
            g = getattr(y, zona)
            c = [GEOMECANICA[zona][metodo][v][getattr(g, v)] for v in GEOMECANICA_COLUMNAS]
            zonas.append(sum(c))
            excl = excl or EXCLUYENTE in c
        resultados.append(Puntaje(metodo, geo, *zonas, excl))
    return sorted(resultados, key=lambda p: (p.descartado, -p.total))


def relativo_al_mejor(resultados):
    mejor = max((p.total for p in resultados if not p.descartado), default=0)
    return {p.metodo: round(100 * p.total / mejor, 1) if not p.descartado and mejor > 0 else None
            for p in resultados}


def clasificar_potencia(m):
    return "E" if m < 10 else "IT" if m <= 30 else "P" if m <= 100 else "MP"


def clasificar_inclinacion(g):
    return "T" if g < 20 else "IT" if g <= 55 else "IN"


def clasificar_resistencia(ucs, presion):
    if presion <= 0:
        raise ValueError("La presión del recubrimiento debe ser mayor que cero.")
    razon = ucs / presion
    return "P" if razon < 8 else "M" if razon <= 15 else "A"


def clasificar_espaciamiento_fracturas(f):
    return "MP" if f > 16 else "P" if f >= 10 else "G" if f >= 3 else "MG"


def clasificar_espaciamiento_rqd(rqd):
    return "MP" if rqd < 20 else "P" if rqd < 40 else "G" if rqd < 70 else "MG"


# ===================== GRÁFICOS =====================
C_MEJOR, C_VIABLE, C_DESCARTADO = "#FFD72E", "#6E6E76", "#E0554A"
C_COMPONENTES = {"Geometría": "#FFD72E", "Mineral": "#C99A06",
                 "Techo": "#8C7224", "Piso": "#6E6E76"}


def grafico_totales(resultados, paleta=None):
    c_mejor, c_viable, c_desc = paleta or (C_MEJOR, C_VIABLE, C_DESCARTADO)
    datos = list(reversed(resultados))
    mejor = next((p.metodo for p in resultados if not p.descartado), None)
    colores = [c_desc if p.descartado else c_mejor if p.metodo == mejor else c_viable
               for p in datos]
    fig, ax = plt.subplots(figsize=(9, 5))
    barras = ax.barh([p.metodo for p in datos], [p.total for p in datos], color=colores)
    for barra, p in zip(barras, datos):
        x = p.total
        ax.text(x + (1 if x >= 0 else -1), barra.get_y() + barra.get_height() / 2,
                str(x), va="center", ha="left" if x >= 0 else "right", fontsize=9)
    ax.axvline(0, color="#77777F", linewidth=0.8)
    ax.set_xlabel("Puntaje total")
    ax.set_title("Idoneidad de los métodos de explotación", fontweight="bold")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(handles=[Patch(color=c_mejor, label="Más recomendado"),
                       Patch(color=c_viable, label="Viable"),
                       Patch(color=c_desc, label="Descartado (-49)")],
              loc="lower right", frameon=False, fontsize=8)
    ax.margins(x=0.12)
    fig.tight_layout()
    return fig


def grafico_apilado(resultados, paleta=None):
    comp = paleta or C_COMPONENTES
    viables = [p for p in resultados if not p.descartado]
    if not viables:
        return None
    fig, ax = plt.subplots(figsize=(9, 4.5))
    base = [0] * len(viables)
    for etiqueta, attr in zip(comp, ("geometria", "mineral", "techo", "piso")):
        valores = [getattr(p, attr) for p in viables]
        ax.bar([p.metodo for p in viables], valores, bottom=base, label=etiqueta,
               color=comp[etiqueta])
        base = [b + v for b, v in zip(base, valores)]
    ax.set_ylabel("Puntaje")
    ax.set_title("Aporte por componente (métodos viables)", fontweight="bold")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, ncol=4, fontsize=8, loc="upper right")
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
    fig.tight_layout()
    return fig


# ===================== INFORME PDF =====================
ORO = colors.HexColor("#FFD72E")
TEXTO = colors.HexColor("#141416")
PALETA_PDF = ("#E5B50B", "#A9A9B0", "#C0473C")
COMPONENTES_PDF = {"Geometría": "#2B2B30", "Mineral": "#C99A06",
                   "Techo": "#F2CB3D", "Piso": "#B8B8BF"}
ESTILO_PDF = {"font.family": ["Times New Roman", "STIXGeneral"],
              "text.color": "#141416", "axes.labelcolor": "#2B2B30",
              "axes.edgecolor": "#8A8A92", "xtick.color": "#141416", "ytick.color": "#141416"}

# Comentarios: (orden de costo del libro, elegir si, cifras clave, verificar antes de decidir)
# Cifras históricas del libro, leídas con OCR: contrastar con el original.
COSTOS = {
    "Cielo abierto": (None,
        "el desbroce real es menor que el de equilibrio: (costo subterráneo - costo a cielo abierto) / costo del estéril.",
        "mina Raúl: 35,3 t/hombre-guardia en tajo frente a 5,4-18,9 en subterráneo.",
        "profundidad, taludes, botaderos, terreno superficial y permisos."),
    "Hundimiento por bloques": (1,
        "el cuerpo es masivo, grande, de baja ley y se hunde de forma controlada.",
        "recuperación 80-85 %, dilución 10-15 %, 15-50 t/hombre-guardia.",
        "estudio de hundibilidad y fragmentación; CAPEX y preparación largos afectan el VAN."),
    "Cámaras por subnivel": (2,
        "mineral y cajas son competentes y se busca alto ritmo sin personal bajo techo abierto.",
        "recuperación 95-97 %, dilución 5-10 %, 15-40 t/hombre-guardia.",
        "estabilidad del vacío, pilares y si habrá relleno (define secuencia y CAPEX)."),
    "Hundimiento por subniveles": (3,
        "el cuerpo es grande, la caja se hunde y se quiere mecanizar.",
        "recuperación 85-88 %, dilución 10-15 % (hasta 25 %), 20-50 t/hombre-guardia.",
        "ley de corte con dilución de 25 %; preparación extensa (25 %) y subsidencia."),
    "Tajeo largo": (None,
        "hay un manto continuo, casi horizontal (0-15°), con varios paneles adyacentes.",
        "producción continua; inversión alta en soporte móvil.",
        "continuidad de la capa, cubierta del techo y subsidencia."),
    "Cámaras y pilares": (4,
        "el cuerpo es un manto de potencia moderada con techo estable.",
        "recuperación 50-75 %, sin relleno, 30-70 t/hombre-guardia en alta productividad.",
        "diseño de pilares, caída de techo y valor del mineral que queda en pilares."),
    "Cámaras almacén": (5,
        "la veta es inclinada, regular y de buenas cajas.",
        "US$ 7,95/t (San Rafael), recuperación 93-95 %, dilución 10-15 %, 5-15 t/hombre-guardia.",
        "solo se extrae 30-40 % al inicio: capital inmovilizado, atoros y oxidación."),
    "Corte y relleno": (6,
        "la ley es alta, el cuerpo irregular y la roca regular a mala.",
        "recuperación 93-95 %, dilución 15-30 %, 10-40 t/hombre-guardia.",
        "costo del relleno y drenaje; que la ley pague el mayor OPEX."),
    "Entibación con marcos": (8,
        "quedan pilares o bolsones de ley muy alta en terreno muy malo.",
        "hasta 100 % de recuperación; 10-20 t/hombre-guardia (Bunker Hill).",
        "costo de madera y mano de obra; rara vez sirve como método principal."),
}


def _fondo(lienzo, doc):
    """Fondo blanco con cuadrícula gris amplia y filete dorado."""
    ancho, alto = A4
    lienzo.saveState()
    lienzo.setFillColor(colors.white)
    lienzo.rect(0, 0, ancho, alto, stroke=0, fill=1)
    lienzo.setStrokeColor(colors.HexColor("#E2E2E6"))
    lienzo.setLineWidth(0.5)
    paso = 1.2 * cm
    for i in range(int(ancho / paso) + 1):
        lienzo.line(i * paso, 0, i * paso, alto)
    for j in range(int(alto / paso) + 1):
        lienzo.line(0, j * paso, ancho, j * paso)
    lienzo.setFillColor(ORO)
    lienzo.rect(0, alto - 0.22 * cm, ancho, 0.22 * cm, stroke=0, fill=1)
    lienzo.restoreState()


def _comentarios(y, resultados, h2, normal):
    """Un solo comentario de decisión con las variables que más pesan."""
    story = [Paragraph("Comentario para la decisión", h2)]
    viables = [p for p in resultados if not p.descartado]
    if not viables:
        return story + [Paragraph("Ningún método es viable: revisar los datos de entrada.", normal)]
    p = viables[0]
    zonas = {"mineral": p.mineral, "techo": p.techo, "piso": p.piso}
    debil = min(zonas, key=zonas.get)
    g = getattr(y, debil)
    orden, _, cifras, verificar = COSTOS[p.metodo]
    ventaja = f", {p.total - viables[1].total} sobre {viables[1].metodo}" if len(viables) > 1 else ""
    costo = f"costo {orden}.º de 8" if orden else "costo por evaluar aparte"
    potencia, buz = dimensiones(y)
    texto = (
        f"<b>{p.metodo}</b> ({p.total} puntos{ventaja}; {costo}). "
        f"Cuerpo {FORMA[y.forma].lower()}, potencia {potencia:g} m, buzamiento {buz:g}°, "
        f"leyes de distribución {DISTRIBUCION[y.distribucion].lower()}, "
        f"techo a {y.profundidad_m or 0:g} m. Zona crítica: {debil} "
        f"(resistencia {RESISTENCIA[g.resistencia].lower()}, espaciamiento "
        f"{ESPACIAMIENTO[g.espaciamiento].lower()}). Referencia: {cifras} "
        f"<b>Adoptar solo si se confirma:</b> {verificar}")
    return story + [Paragraph(texto, normal), Spacer(1, 6)]


def _png(fig):
    buf = BytesIO()
    fig.savefig(buf, format="png", dpi=170, transparent=True)
    plt.close(fig)
    buf.seek(0)
    return buf


def _tabla(filas, anchos):
    t = Table(filas, colWidths=[a * cm for a in anchos], repeatRows=1)
    t.setStyle(TableStyle([
        ("FONTNAME", (0, 0), (-1, -1), "Times-Roman"),
        ("FONTSIZE", (0, 0), (-1, -1), 9.5),
        ("GRID", (0, 0), (-1, -1), 0.25, colors.HexColor("#C9C9CF")),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F7F7F8")]),
        ("TEXTCOLOR", (0, 1), (-1, -1), TEXTO),
        ("BACKGROUND", (0, 0), (-1, 0), ORO),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.HexColor("#141416")),
        ("FONTNAME", (0, 0), (-1, 0), "Times-Bold")]))
    return t


def generar_pdf(y, resultados):
    with plt.rc_context(ESTILO_PDF):
        return _construir_pdf(y, resultados)


def _construir_pdf(y, resultados):
    estilos = getSampleStyleSheet()
    titulo = ParagraphStyle("t", parent=estilos["Title"], textColor=TEXTO, fontName="Times-Bold", fontSize=19)
    h2 = ParagraphStyle("h2", parent=estilos["Heading2"], textColor=TEXTO, fontName="Times-Bold")
    normal = ParagraphStyle("n", parent=estilos["Normal"], textColor=TEXTO,
                            fontName="Times-Roman", fontSize=11, leading=13.5)
    buf = BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm,
                            topMargin=1.8 * cm, bottomMargin=1.8 * cm,
                            title="Selección del método de explotación")
    mejor = next((p for p in resultados if not p.descartado), None)
    resumen = (f"Método con mayor puntaje: <b>{mejor.metodo}</b> ({mejor.total} puntos)."
               if mejor else "Todos los métodos fueron descartados con las características ingresadas.")
    story = [Paragraph("Selección del método de explotación minera", titulo),
             Paragraph(f"Generado el {datetime.now():%d/%m/%Y %H:%M}", normal), Spacer(1, 10),
             Paragraph("Resultado", h2), Paragraph(resumen, normal), Spacer(1, 8),
             Image(_png(grafico_totales(resultados, PALETA_PDF)), width=16 * cm, height=8.9 * cm),
             Paragraph("Corte del depósito", h2),
             Image(_png(corte_deposito(y)), width=17 * cm, height=7.8 * cm),
             Paragraph("Esquema conceptual: rumbo N-S, coordenadas locales desde cero, "
                       "extensión y leyes ilustrativas.", normal),
             *_comentarios(y, resultados, h2, normal),
             Paragraph("Datos ingresados", h2)]

    filas = [["Parámetro", "Valor"], ["Forma", FORMA[y.forma]], ["Potencia", POTENCIA[y.potencia]],
             ["Inclinación", INCLINACION[y.inclinacion]],
             ["Distribución de leyes", DISTRIBUCION[y.distribucion]],
             ["Profundidad (informativa)",
              f"{y.profundidad_m:g} m" if y.profundidad_m is not None else "No indicada"]]
    for nombre, z in (("Mineral", y.mineral), ("Techo", y.techo), ("Piso", y.piso)):
        filas += [[f"{nombre}: resistencia de la roca", RESISTENCIA[z.resistencia]],
                  [f"{nombre}: espaciamiento entre fracturas", ESPACIAMIENTO[z.espaciamiento]],
                  [f"{nombre}: resistencia de discontinuidades",
                   DISCONTINUIDADES[z.discontinuidades]]]
    story.append(_tabla(filas, (6.5, 10.5)))

    rel = relativo_al_mejor(resultados)
    filas = [["#", "Método", "Geom.", "Mineral", "Techo", "Piso", "Total", "% del mejor", "Estado"]]
    for i, p in enumerate(resultados, 1):
        pct = f"{rel[p.metodo]:.0f} %" if rel[p.metodo] is not None else "-"
        filas.append([i, p.metodo, p.geometria, p.mineral, p.techo, p.piso, p.total, pct,
                      "Descartado" if p.descartado else "Viable"])
    story += [Spacer(1, 6), Paragraph("Ranking detallado", h2),
              _tabla(filas, (0.7, 4.6, 1.3, 1.5, 1.3, 1.2, 1.3, 2.1, 2.0))]

    fig2 = grafico_apilado(resultados, COMPONENTES_PDF)
    if fig2 is not None:
        story += [Spacer(1, 8), Image(_png(fig2), width=16 * cm, height=8 * cm)]
    story += [Spacer(1, 8), Paragraph(
        "Nota: el método asigna puntajes de idoneidad, no probabilidades. Un valor de -49 en "
        "cualquier cuadro descarta el método. El resultado es una guía preliminar que debe "
        "complementarse con criterio técnico y económico.", normal)]
    doc.build(story, onFirstPage=_fondo, onLaterPages=_fondo)
    return buf.getvalue()


# ===================== FORMULARIO =====================
def _select(label, opciones, key, index=0):
    return st.selectbox(label, list(opciones), index=index, format_func=opciones.get, key=key)


def _potencia(numerico):
    if not numerico:
        return _select("Potencia del mineral", POTENCIA, "potencia", 3)
    m = st.number_input("Potencia del mineral (m)", min_value=0.0, value=120.0, step=1.0, key="potencia_m")
    codigo = clasificar_potencia(m)
    st.caption(f"Clasificación: **{POTENCIA[codigo]}**")
    return codigo


def _inclinacion(numerico):
    if not numerico:
        return _select("Inclinación", INCLINACION, "inclinacion")
    g = st.number_input("Inclinación (°)", min_value=0.0, max_value=90.0, value=10.0, step=1.0, key="incl_g")
    codigo = clasificar_inclinacion(g)
    st.caption(f"Clasificación: **{INCLINACION[codigo]}**")
    return codigo


def _zona(nombre, clave, numerico, defecto):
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


def formulario():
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


# ===================== DEPÓSITO 3D (esquema conceptual) =====================
def geometria_deposito(y, potencia, buzamiento):
    """Cuerpo centrado en E=0, N=0; superficie en cota 0. Rumbo N, buzamiento al E."""
    este = norte = 0.0
    masivo = y.forma == "M"
    largo = max(1.5 * potencia, 120.0) if masivo else 300.0
    ancho = largo if masivo else 250.0
    d = np.radians(buzamiento)

    def semiespesor(a, b):  # a: rumbo, b: buzamiento, ambos entre -1 y 1
        # Engrosamientos y adelgazamientos (pinch & swell)
        fuerza = 0.45 if y.forma == "I" else 0.28
        h = potencia / 2 * (1 + fuerza * np.sin(5 * a + 2 * b) * np.cos(3 * b - a)
                            + 0.12 * np.sin(11 * a - 7 * b))
        if masivo:
            return h * np.sqrt(np.clip(1 - a**2 - b**2, 0, None))
        return h * np.sqrt(np.clip(1 - a**8, 0, 1) * np.clip(1 - b**8, 0, 1))  # bordes en cuña

    def mundo(a, b, w):
        if masivo:  # contorno lobulado
            t = np.arctan2(b, a)
            ka = kb = 1 + 0.22 * np.sin(3 * t + 1) + 0.12 * np.sin(5 * t) + 0.06 * np.sin(9 * t)
        else:  # bordes dentados, distintos en rumbo y buzamiento
            ka = 1 + 0.12 * np.sin(3 * b + 0.5) + 0.06 * np.sin(9 * b)
            kb = 1 + 0.18 * np.sin(4 * a + 1) + 0.07 * np.sin(11 * a)
        # Ondulación de la estructura en rumbo y buzamiento
        amp = min(max(0.25 * potencia, 9.0), 22.0) * (1.5 if y.forma == "I" else 1.0)
        w = w + amp * (np.sin(2.3 * a + 0.5) * np.cos(1.7 * b) + 0.4 * np.sin(5 * a + 3 * b))
        v = b * ancho / 2 * kb
        return (este + v * np.cos(d) + w * np.sin(d), norte + a * largo / 2 * ka,
                -v * np.sin(d) + w * np.cos(d))

    if masivo:  # malla polar para cerrar bien el contorno
        r, t = np.meshgrid(np.linspace(0, 1, 25), np.linspace(0, 2 * np.pi, 49))
        a, b = r * np.cos(t), r * np.sin(t)
    else:
        a, b = np.meshgrid(np.linspace(-1, 1, 40), np.linspace(-1, 1, 40))
    cajas = [mundo(a, b, signo * semiespesor(a, b)) for signo in (1, -1)]

    rng = np.random.default_rng(7)
    pa, pb = rng.uniform(-1, 1, (2, 5000))
    if masivo:
        dentro = pa**2 + pb**2 < 1
        pa, pb = pa[dentro], pb[dentro]
    pw = rng.uniform(-1, 1, pa.size) * semiespesor(pa, pb)
    px, py, pz = mundo(pa, pb, pw)

    if y.distribucion == "U":
        ley = 0.6 + rng.normal(0, 0.03, pa.size)
    elif y.distribucion == "D":
        ley = 1 - np.sqrt(pa**2 + pb**2) / 1.42
    else:
        ley = np.full(pa.size, 0.15)
        for ca, cb in rng.uniform(-0.8, 0.8, (7, 2)):
            ley += 0.85 * np.exp(-((pa - ca)**2 + (pb - cb)**2) / 0.02)
    ley = np.clip(ley, 0, 1)

    desfase = -(y.profundidad_m or 0) - max(c[2].max() for c in cajas)
    cajas = [(cx, cy, cz + desfase) for cx, cy, cz in cajas]

    def corte():  # sección vertical Este-Cota por N = 0
        b = np.linspace(-1, 1, 200)
        cero = np.zeros_like(b)
        lados = [mundo(cero, b, k * semiespesor(cero, b)) for k in (1, -1)]
        return [(x, z + desfase) for x, _, z in lados]

    return cajas, (px, py, pz + desfase), ley, corte(), largo, ancho


def dimensiones(y):
    """Potencia (m) y buzamiento (°): valor ingresado o representativo de la categoría."""
    potencia = st.session_state.get("potencia_m") or {"E": 5, "IT": 20, "P": 60, "MP": 120}[y.potencia]
    buz = st.session_state.get("incl_g")
    if buz is None:
        buz = {"T": 10, "IT": 40, "IN": 70}[y.inclinacion]
    return potencia, buz


def corte_deposito(y):
    """Figura para el PDF: corte vertical y vista en el espacio."""
    potencia, buz = dimensiones(y)
    cajas, (px, py, pz), ley, (techo, piso), largo, ancho = geometria_deposito(y, potencia, buz)
    mapa = LinearSegmentedColormap.from_list("ley", ["#C9C9CF", "#E5B50B", "#7A4E00"])
    fig = plt.figure(figsize=(10, 4.6))

    ax = fig.add_subplot(1, 2, 1)
    franja = np.abs(py) < 0.08 * largo
    ax.scatter(px[franja], pz[franja], c=ley[franja], cmap=mapa, vmin=0, vmax=1, s=7)
    ax.plot(*techo, color="#2B2B30", lw=1.3, label="Caja techo")
    ax.plot(*piso, color="#2B2B30", lw=1.3, ls="--", label="Caja piso")
    ax.axhline(0, color="#8A6D1D", lw=2)
    xmin, xmax = min(px.min(), -100), max(px.max(), 100)
    ax.text(xmin, 4, "Superficie (cota 0)", va="bottom", fontsize=9)
    alto = np.argmax(techo[1])
    xt, zt = techo[0][alto], techo[1][alto]
    ax.annotate("", xy=(xt, zt), xytext=(xt, 0), arrowprops=dict(arrowstyle="<->", lw=0.9))
    ax.text(xt, zt / 2, f" {y.profundidad_m or 0:g} m", fontsize=9, va="center")
    ax.set_xlim(xmin - 20, xmax + 20)
    ax.set_ylim(min(pz.min(), piso[1].min()) - 20, 30)
    ax.set_aspect("equal", adjustable="datalim")
    ax.set_title(f"Corte Este-Oeste (N = 0): buzamiento {buz:g}° E, potencia {potencia:g} m",
                 fontsize=10)
    ax.set_xlabel("Este (m)")
    ax.set_ylabel("Cota (m)")
    ax.legend(frameon=False, fontsize=8, loc="lower left")

    ax3 = fig.add_subplot(1, 2, 2, projection="3d")
    paso = max(1, px.size // 1500)
    pts = ax3.scatter(px[::paso], py[::paso], pz[::paso], c=ley[::paso], cmap=mapa,
                      vmin=0, vmax=1, s=4)
    lado = max(largo, ancho) * 0.6
    gx, gy = np.meshgrid([-lado, lado], [-lado, lado])
    ax3.plot_surface(gx, gy, np.zeros_like(gx), color="#E5B50B", alpha=0.18)
    ax3.set_box_aspect((2 * lado, 2 * lado, max(-pz.min(), 0.6 * lado)))
    ax3.view_init(elev=18, azim=-68)
    ax3.set_title("Vista en el espacio", fontsize=10)
    ax3.set_xlabel("Este (m)")
    ax3.set_ylabel("Norte (m)")
    ax3.set_zlabel("Cota (m)")
    ax3.tick_params(labelsize=7)
    fig.colorbar(pts, ax=ax3, shrink=0.55, pad=0.12, label="Ley relativa")
    fig.subplots_adjust(left=0.07, right=0.95, bottom=0.12, top=0.9, wspace=0.08)
    return fig


def figura_deposito(y, potencia, buzamiento):
    cajas, (px, py, pz), ley, _, largo, ancho = geometria_deposito(y, potencia, buzamiento)
    fig = go.Figure(go.Scatter3d(
        x=px, y=py, z=pz, mode="markers", name="Mineral",
        marker=dict(size=2.5, color=ley, cmin=0, cmax=1,
                    colorscale=[[0, "#4A4A52"], [0.5, "#C99A06"], [1, "#FFF08A"]],
                    colorbar=dict(title="Ley relativa", thickness=12)),
        hovertemplate="E %{x:.0f}<br>N %{y:.0f}<br>Cota %{z:.0f}<extra>Mineral</extra>"))
    for (cx, cy, cz), nombre, color in zip(cajas, ("Contacto con techo", "Contacto con piso"),
                                           ("#C99A06", "#8C7224")):
        fig.add_trace(go.Surface(x=cx, y=cy, z=cz, name=nombre, opacity=0.35,
                                 showscale=False, colorscale=[[0, color], [1, color]],
                                 hovertemplate=f"<extra>{nombre}</extra>"))
    lado = max(largo, ancho) * 0.75
    gx, gy = np.meshgrid([-lado, lado], [-lado, lado])
    fig.add_trace(go.Surface(x=gx, y=gy, z=np.zeros(gx.shape), name="Superficie",
                             opacity=0.18, showscale=False,
                             colorscale=[[0, "#FFD72E"], [1, "#FFD72E"]],
                             hovertemplate="<extra>Superficie</extra>"))
    eje = dict(gridcolor="#3A3A40", backgroundcolor="#1C1C1F", showbackground=True)
    fig.update_layout(
        height=560, margin=dict(l=0, r=0, t=0, b=0), paper_bgcolor="#1C1C1F",
        font=dict(family="Figtree, Arial", color="#F4F4F5"), showlegend=False,
        scene=dict(aspectmode="data", xaxis=dict(title="Este (m)", **eje),
                   yaxis=dict(title="Norte (m)", **eje), zaxis=dict(title="Cota (m)", **eje),
                   camera=dict(eye=dict(x=0.3, y=-1.8, z=0.6))))
    return fig


def seccion_deposito(y):
    tipo = "Cuerpo" if y.forma != "T" else "Manto" if dimensiones(y)[1] < 20 else "Veta"
    st.subheader(f"{tipo} (esquema conceptual)")
    potencia, buz = dimensiones(y)
    st.plotly_chart(figura_deposito(y, potencia, buz))
    st.caption(f"Rumbo N-S referencial · buzamiento {buz:g}° E · potencia {potencia:g} m · "
               f"techo a {y.profundidad_m or 0:g} m de la superficie. Extensión y leyes ilustrativas.")


# ===================== DISEÑO =====================
TEMA = {"theme.base": "dark", "theme.primaryColor": "#FFD72E",
        "theme.backgroundColor": "#141416", "theme.secondaryBackgroundColor": "#1C1C1F",
        "theme.textColor": "#F4F4F5"}

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Figtree:wght@400;600;700&display=swap');
html, body, .stApp, button, input { font-family: 'Figtree', Arial, sans-serif; }
h1, h2, h3 { font-family: 'Figtree', Arial, sans-serif !important; font-weight: 700 !important;
             color: #FFFFFF; letter-spacing: -0.01em; }
h1 { font-size: 2.2rem !important; margin-bottom: 1.2rem !important; }
.stApp { background: #141416; }
header[data-testid="stHeader"] { background: transparent; }
#MainMenu, [data-testid="stAppDeployButton"], footer { display: none; }
.block-container { max-width: 1080px; padding-top: 3.5rem; }
[data-testid="stSidebar"] { background: #1A1A1D; border-right: 1px solid #2E2E32; }
[data-testid="stSidebar"] h3 { font-size: 1.05rem !important; border-bottom: 2px solid #FFD72E;
                              padding-bottom: .35rem !important; }
[data-testid="stSelectbox"] div[data-baseweb="select"] > div,
[data-testid="stSelectbox"] [role="group"],
[data-testid="stNumberInputContainer"] {
    background: #232327 !important; border: 1px solid #48484F !important;
    border-radius: 12px !important; }
[data-testid="stSelectbox"] div[data-baseweb="select"] > div:hover,
[data-testid="stSelectbox"] [role="group"]:hover,
[data-testid="stNumberInputContainer"]:focus-within { border-color: #FFD72E !important; }
[data-testid="stSelectbox"] svg { color: #FFD72E; fill: #FFD72E; }
[data-testid="stNumberInput"] button { background: #2E2A18; color: #FFD72E; border-radius: 0; }
[data-testid="stNumberInput"] button:hover { background: #FFD72E; color: #141416; }
[data-testid="stRadio"] [role="radiogroup"] label {
    background: #232327; border: 1px solid #48484F; border-radius: 12px; padding: .3rem .7rem; }
[data-testid="stRadio"] [role="radiogroup"] label:has(input:checked) {
    background: #2E2A18; border-color: #FFD72E; }
[data-testid="stDownloadButton"] button {
    background: linear-gradient(90deg, #FFF08A, #FFD72E 55%, #E5B50B);
    border: 0; border-radius: 14px; padding: .75rem 2rem; }
[data-testid="stDownloadButton"] button, [data-testid="stDownloadButton"] button p {
    color: #141416; font-weight: 600; }
[data-testid="stDownloadButton"] button:hover { filter: brightness(1.08); }
button:focus-visible { outline: 3px solid #FFF08A !important; outline-offset: 2px; }
[data-testid="stAlertContainer"] {
    background: #232115; border: 1px solid #FFD72E; border-radius: 14px; }
[data-testid="stAlertContainer"] p { color: #FFD72E; font-size: 1.1rem; }
[data-testid="stExpander"] details { background: #1C1C1F; border-color: #2E2E32; border-radius: 14px; }
/* Opción elegida en las listas desplegables */
[role="listbox"] [role="option"]:hover { background: #2E2A18 !important; }
[role="listbox"] [role="option"][aria-selected="true"] {
    background: #FFD72E !important; font-weight: 600; }
[role="listbox"] [role="option"][aria-selected="true"] * {
    color: #141416 !important; background: transparent !important; }
[role="listbox"] [role="option"][aria-selected="true"] { color: #141416 !important; }
</style>
"""


def aplicar_estilo():
    if st.get_option("theme.primaryColor") != TEMA["theme.primaryColor"]:
        for clave, valor in TEMA.items():
            st._config.set_option(clave, valor)
        st.rerun()  # el tema se aplica en la siguiente ejecución
    st.markdown(CSS, unsafe_allow_html=True)
    plt.rcParams.update({"figure.facecolor": "#1C1C1F", "axes.facecolor": "#1C1C1F",
                         "savefig.facecolor": "#1C1C1F", "text.color": "#F4F4F5",
                         "axes.labelcolor": "#A1A1AA", "axes.edgecolor": "#3A3A40",
                         "xtick.color": "#C4C4CA", "ytick.color": "#C4C4CA"})


# ===================== APLICACIÓN =====================
st.set_page_config(page_title="Selección de método de explotación", page_icon="⛏️", layout="wide")
aplicar_estilo()
st.title("Selección del método de explotación")

yacimiento = formulario()
resultados = calcular(yacimiento)
mejor = next((p for p in resultados if not p.descartado), None)

if mejor:
    st.success(f"Método más recomendado: **{mejor.metodo}** ({mejor.total} puntos)")
else:
    st.error("Todos los métodos fueron descartados con las características ingresadas.")

st.pyplot(grafico_totales(resultados), width="stretch")

seccion_deposito(yacimiento)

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
