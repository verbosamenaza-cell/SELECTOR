"""Selección del método de explotación minera (Cuadros 1.12 a 1.20).

Ejecutar:  streamlit run app.py
Requiere Streamlit >= 1.37 (st.fragment). El tema vive en .streamlit/config.toml.

Optimizaciones respecto a la versión anterior
---------------------------------------------
* El PDF ya no se genera en cada interacción: se prepara solo al pulsar el botón.
* Gráficos de matplotlib con ``Figure`` (sin pyplot): no se acumulan figuras abiertas
  y es seguro con hilos. Se renderizan a PNG y se guardan en caché.
* Todo lo costoso se cachea con claves de tipos primitivos (tuplas), no con instancias
  de clases definidas en el script (Streamlit lo re-ejecuta y las clases cambian).
* El dibujo 3D ya no se muestra en pantalla; solo se dibuja en el PDF (geometría cacheada).
* Sin ``st.rerun()`` al iniciar: el tema se mueve a config.toml.
"""
from __future__ import annotations

import logging
import shutil
import subprocess
import tempfile
import threading
from dataclasses import astuple, dataclass
from datetime import datetime
from functools import lru_cache
from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from matplotlib import rc_context
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure
from matplotlib.patches import Patch
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (Image, Paragraph, SimpleDocTemplate, Spacer, Table,
                                TableStyle)

logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)

# ===================== DATOS (Cuadros 1.12 a 1.17) =====================
EXCLUYENTE = -49  # descarta el método
# Cambia este valor cada vez que modifiques gráficos o informe: Streamlit solo invalida la caché
# si cambia el código de la función cacheada, no el de las funciones que ella llama.
VERSION_CACHE = "2026-12-12.4"
PROF_MAX_CIELO_ABIERTO = 500.0  # m: a mayor profundidad se descarta Cielo abierto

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

# Valores representativos cuando solo se elige la categoría (no se ingresa el número)
POTENCIA_TIPICA = {"E": 5.0, "IT": 20.0, "P": 60.0, "MP": 120.0}
BUZAMIENTO_TIPICO = {"T": 10.0, "IT": 40.0, "IN": 70.0}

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
    profundidad_m: float
    potencia_m: float      # valor ingresado o representativo de la categoría
    buzamiento: float      # idem, en grados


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


def clave(y):
    """Tupla de tipos primitivos: sirve como clave de caché y de comparación."""
    return astuple(y)


def desde_clave(c):
    return Yacimiento(*c[:4], Geomecanica(*c[4]), Geomecanica(*c[5]), Geomecanica(*c[6]), *c[7:])


@lru_cache(maxsize=256)
def _calcular(c):
    y = desde_clave(c)
    resultados = []
    for metodo in METODOS:
        celdas = [GEOMETRIA[metodo][v][getattr(y, v)] for v in GEOMETRIA_COLUMNAS]
        geo, excl = sum(celdas), EXCLUYENTE in celdas
        if metodo == "Cielo abierto" and y.profundidad_m > PROF_MAX_CIELO_ABIERTO:
            excl = True
        zonas = []
        for zona in ("mineral", "techo", "piso"):
            g = getattr(y, zona)
            cz = [GEOMECANICA[zona][metodo][v][getattr(g, v)] for v in GEOMECANICA_COLUMNAS]
            zonas.append(sum(cz))
            excl = excl or EXCLUYENTE in cz
        resultados.append(Puntaje(metodo, geo, *zonas, excl))
    return tuple(sorted(resultados, key=lambda p: (p.descartado, -p.total)))


def calcular(y):
    return _calcular(clave(y))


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


# ===================== GRÁFICOS (Figure, sin pyplot) =====================
C_MEJOR, C_VIABLE, C_DESCARTADO = "#FFD72E", "#6E6E76", "#E0554A"

ESTILO_PANTALLA = {"figure.facecolor": "#1C1C1F", "axes.facecolor": "#1C1C1F",
                   "savefig.facecolor": "#1C1C1F", "text.color": "#F4F4F5",
                   "axes.labelcolor": "#A1A1AA", "axes.edgecolor": "#3A3A40",
                   "xtick.color": "#C4C4CA", "ytick.color": "#C4C4CA"}


def _png(fig, dpi=130, transparent=False, formato="png"):
    buf = BytesIO()
    fig.savefig(buf, format=formato, dpi=dpi, transparent=transparent)
    return buf.getvalue()


# rc_context modifica rcParams GLOBALES: si dos sesiones/hilos de Streamlit lo usan a la vez,
# uno puede dejar el estilo del otro (p. ej. fondo oscuro de pantalla en el PDF). El candado
# serializa los renderizados.
_RC_LOCK = threading.RLock()


def _renderizar(constructor, estilo, *args, dpi=130, transparent=False, formato="png"):
    """Construye y guarda la figura dentro del mismo contexto de estilo (los ticks se
    crean de forma diferida, así que el estilo debe seguir activo al guardar)."""
    with _RC_LOCK, rc_context(estilo):
        fig = constructor(*args)
        return None if fig is None else _png(fig, dpi, transparent, formato)


def grafico_totales(resultados, paleta=None):
    c_mejor, c_viable, c_desc = paleta or (C_MEJOR, C_VIABLE, C_DESCARTADO)
    datos = list(reversed(resultados))
    mejor = next((p.metodo for p in resultados if not p.descartado), None)
    colores = [c_desc if p.descartado else c_mejor if p.metodo == mejor else c_viable
               for p in datos]
    fig = Figure(figsize=(9, 5))
    ax = fig.subplots()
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
                       Patch(color=c_desc, label="Descartado")],
              loc="lower right", frameon=False, fontsize=8)
    ax.margins(x=0.12)
    fig.tight_layout()
    return fig


@st.cache_data(show_spinner=False, max_entries=32)
def png_totales(c, version):
    return _renderizar(grafico_totales, ESTILO_PANTALLA, _calcular(c))


# ===================== DEPÓSITO 3D (esquema conceptual) =====================
@lru_cache(maxsize=32)
def geometria_deposito(forma, distribucion, profundidad, potencia, buzamiento, n_puntos=3000):
    """Cuerpo centrado en E=0, N=0; superficie en cota 0. Rumbo N, buzamiento al E.
    Depende solo de 5 escalares: cambiar la geomecánica no la recalcula."""
    este = norte = 0.0
    masivo = forma == "M"
    largo = max(1.5 * potencia, 120.0) if masivo else 300.0
    ancho = largo if masivo else 250.0
    d = np.radians(buzamiento)

    def semiespesor(a, b):  # a: rumbo, b: buzamiento, ambos entre -1 y 1
        fuerza = 0.45 if forma == "I" else 0.28  # engrosamientos y adelgazamientos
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
        amp = min(max(0.25 * potencia, 9.0), 22.0) * (1.5 if forma == "I" else 1.0)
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
    pa, pb = rng.uniform(-1, 1, (2, n_puntos))
    if masivo:
        dentro = pa**2 + pb**2 < 1
        pa, pb = pa[dentro], pb[dentro]
    pw = rng.uniform(-1, 1, pa.size) * semiespesor(pa, pb)
    px, py, pz = mundo(pa, pb, pw)

    if distribucion == "U":
        ley = 0.6 + rng.normal(0, 0.03, pa.size)
    elif distribucion == "D":
        ley = 1 - np.sqrt(pa**2 + pb**2) / 1.42
    else:
        ley = np.full(pa.size, 0.15)
        for ca, cb in rng.uniform(-0.8, 0.8, (7, 2)):
            ley += 0.85 * np.exp(-((pa - ca)**2 + (pb - cb)**2) / 0.02)
    ley = np.clip(ley, 0, 1)

    desfase = -profundidad - max(c[2].max() for c in cajas)
    cajas = [(cx, cy, cz + desfase) for cx, cy, cz in cajas]

    bb = np.linspace(-1, 1, 200)  # sección vertical Este-Cota por N = 0
    cero = np.zeros_like(bb)
    corte = []
    for k in (1, -1):
        x, _, z = mundo(cero, bb, k * semiespesor(cero, bb))
        corte.append((x, z + desfase))

    return cajas, (px, py, pz + desfase), ley, corte, largo, ancho


def corte_deposito(y):
    """Figura para el PDF: corte vertical y vista en el espacio."""
    cajas, (px, py, pz), ley, (techo, piso), largo, ancho = geometria_deposito(
        y.forma, y.distribucion, y.profundidad_m, y.potencia_m, y.buzamiento, 6000)
    mapa = LinearSegmentedColormap.from_list("ley", ["#C9C9CF", "#E5B50B", "#7A4E00"])
    fig = Figure(figsize=(10, 4.6))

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
    ax.text(xt, zt / 2, f" {y.profundidad_m:g} m", fontsize=9, va="center")
    ax.set_xlim(xmin - 20, xmax + 20)
    ax.set_ylim(min(pz.min(), piso[1].min()) - 20, 30)
    ax.set_aspect("equal", adjustable="datalim")
    ax.set_title(f"Corte Este-Oeste (N = 0): buzamiento {y.buzamiento:g}° E, "
                 f"potencia {y.potencia_m:g} m", fontsize=10)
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


# ===================== INFORME PDF =====================
ORO = colors.HexColor("#FFD72E")
TEXTO = colors.HexColor("#141416")
PALETA_PDF = ("#E5B50B", "#A9A9B0", "#C0473C")
# STIXGeneral viene con matplotlib: evita buscar fuentes del sistema (lento) en cada figura
ESTILO_PDF = {"figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
              "font.family": "serif", "font.serif": ["STIXGeneral"],
              "text.color": "#141416", "axes.labelcolor": "#2B2B30",
              "axes.edgecolor": "#8A8A92", "xtick.color": "#141416", "ytick.color": "#141416"}

# Figuras del informe LaTeX: Latin Modern Roman (la fuente de LaTeX); si no está, STIXGeneral
ESTILO_LATEX = {**ESTILO_PDF, "font.serif": ["Latin Modern Roman", "STIXGeneral"],
                "axes.unicode_minus": False}

# Consideraciones por método (cifras históricas del libro, leídas con OCR: contrastar con el original)
CONSIDERACIONES = {
    "Cielo abierto":
        "Verificar si la profundidad es menor a 500 m y que el desbroce real sea menor que el de "
        "equilibrio [(costo subterráneo - costo a cielo abierto) / costo del estéril]. Confirmar "
        "estabilidad de taludes, botaderos, terreno superficial y permisos.",
    "Hundimiento por bloques":
        "Considerar este método solo si el cuerpo es masivo, grande, de baja ley y se hunde de "
        "forma controlada. Realizar estudio de hundibilidad y fragmentación; la preparación larga "
        "y el CAPEX alto afectan el VAN. Referencia: recuperación 80-85 %, dilución 10-15 %.",
    "Cámaras por subnivel":
        "Verificar que el mineral y las cajas sean competentes, la estabilidad del vacío y de los "
        "pilares, y si habrá relleno (define secuencia y CAPEX). Permite alto ritmo sin personal "
        "bajo techo abierto; recuperación 95-97 %, dilución 5-10 %.",
    "Hundimiento por subniveles":
        "Considerar este método si el cuerpo es grande y la caja se hunde, aceptando subsidencia "
        "en superficie y preparación extensa. Evaluar la ley de corte con dilución de hasta 25 %. "
        "Referencia: recuperación 85-88 %, 20-50 t/hombre-guardia.",
    "Tajeo largo":
        "Verificar que exista un manto continuo, casi horizontal (0-15°), con varios paneles "
        "adyacentes, y revisar la cubierta del techo y la subsidencia. Considerar la inversión "
        "alta en soporte móvil.",
    "Cámaras y pilares":
        "Verificar el diseño de pilares y la estabilidad del techo (riesgo de caída). Considerar "
        "que la recuperación es baja (50-75 %) porque queda mineral en los pilares; apropiado "
        "para mantos de potencia moderada.",
    "Cámaras almacén":
        "Considerar este método sabiendo que la productividad es baja (5-15 t/hombre-guardia) y "
        "que requiere mucha mano de obra. Solo se extrae 30-40 % al inicio (capital inmovilizado) "
        "y hay riesgo de atoros y oxidación. Apto para veta inclinada, regular y de buenas cajas.",
    "Corte y relleno":
        "Considerar este método sabiendo que el costo del relleno y el drenaje elevan el OPEX y "
        "exigen mano de obra intensiva: la ley debe pagarlo. Dilución 15-30 %. Apto para cuerpos "
        "irregulares y roca regular a mala.",
    "Entibación con marcos":
        "Considerar este método sabiendo que se tiene productividad muy baja (10-20 "
        "t/hombre-guardia), alto uso de mano de obra y alto costo de madera. Rara vez sirve como "
        "método principal; solo para pilares o bolsones de ley muy alta en terreno muy malo.",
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
    """Consideraciones de decisión de los 4 métodos viables con mayor puntaje."""
    story = [Paragraph("Comentario para la decisión", h2)]
    viables = [p for p in resultados if not p.descartado][:4]
    if not viables:
        return story + [Paragraph("Ningún método es viable: revisar los datos de entrada.", normal)]
    for i, p in enumerate(viables, 1):
        story += [Paragraph(f"<b>{i}. {p.metodo}:</b> {CONSIDERACIONES[p.metodo]}", normal),
                  Spacer(1, 4)]
    return story + [Spacer(1, 2)]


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


def _imagen_pdf(constructor, ancho_cm, alto_cm, *args):
    # Fondo blanco opaco: un PNG transparente se veía negro en el visor de PDF.
    png = _renderizar(constructor, ESTILO_PDF, *args, dpi=150, transparent=False)
    return Image(BytesIO(png), width=ancho_cm * cm, height=alto_cm * cm)


def _pdf_reportlab(y):
    """Respaldo si el servidor no tiene LaTeX instalado."""
    resultados = calcular(y)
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
             _imagen_pdf(lambda r: grafico_totales(r, PALETA_PDF), 16, 8.9, resultados),
             Paragraph("Corte del depósito", h2),
             _imagen_pdf(corte_deposito, 17, 7.8, y),
             Paragraph("Esquema conceptual: rumbo N-S, coordenadas locales desde cero, "
                       "extensión y leyes ilustrativas.", normal),
             *_comentarios(y, resultados, h2, normal),
             Paragraph("Datos ingresados", h2)]

    filas = [["Parámetro", "Valor"], ["Forma", FORMA[y.forma]], ["Potencia", POTENCIA[y.potencia]],
             ["Inclinación", INCLINACION[y.inclinacion]],
             ["Distribución de leyes", DISTRIBUCION[y.distribucion]],
             ["Profundidad (informativa)", f"{y.profundidad_m:g} m"]]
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

    story += [Spacer(1, 8), Paragraph(
        "Nota: el método asigna puntajes de idoneidad, no probabilidades. Un valor de -49 en "
        "cualquier cuadro descarta el método; Cielo abierto también se descarta si la "
        "profundidad supera 500 m. El resultado es una guía preliminar que debe "
        "complementarse con criterio técnico y económico.", normal)]
    doc.build(story, onFirstPage=_fondo, onLaterPages=_fondo)
    return buf.getvalue()


# ===================== INFORME EN LaTeX =====================
_ESC_TEX = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#",
            "_": r"\_", "{": r"\{", "}": r"\}", "~": r"\textasciitilde{}",
            "^": r"\textasciicircum{}", "°": r"\textdegree{}", "·": r"\textperiodcentered{}"}


def tex(texto):
    """Escapa caracteres especiales de LaTeX."""
    return "".join(_ESC_TEX.get(ch, ch) for ch in str(texto))


PREAMBULO_TEX = r"""\documentclass[11pt,a4paper]{article}
\usepackage[utf8]{inputenc}
\usepackage[T1]{fontenc}
\usepackage{textcomp}
\usepackage{lmodern}
\usepackage[a4paper,left=2cm,right=2cm,top=1.8cm,bottom=1.8cm]{geometry}
\usepackage[table]{xcolor}
\usepackage{graphicx,booktabs,array,tabularx,eso-pic,tikz}
\definecolor{oro}{HTML}{FFD72E}
\definecolor{texto}{HTML}{141416}
\definecolor{rejilla}{HTML}{E2E2E6}
\definecolor{filagris}{HTML}{F7F7F8}
\definecolor{zmineral}{HTML}{FFF6D6}
\definecolor{ztecho}{HTML}{E8F0FA}
\definecolor{zpiso}{HTML}{E9F4E8}
\AtBeginDocument{\color{texto}}
\setlength{\parindent}{0pt}
\setlength{\parskip}{6pt}
\sloppy
\pagestyle{empty}
\AddToShipoutPictureBG{\AtPageLowerLeft{%
  \begin{tikzpicture}[overlay]
    \draw[step=1.2cm,color=rejilla,line width=0.25pt] (0,0) grid (\paperwidth,\paperheight);
    \fill[oro] (0,\paperheight-0.22cm) rectangle (\paperwidth,\paperheight);
  \end{tikzpicture}}}
\newcommand{\seccion}[1]{\par\vspace{4pt}{\large\bfseries #1}\par\nopagebreak\vspace{2pt}}
\begin{document}
"""


def _tabla_tex(cabecera, filas, spec, colores=None):
    """colores: nombre de color de fondo por fila; si es None, filas alternadas."""
    lineas = [r"{\small\setlength{\tabcolsep}{3.5pt}", "" if colores else r"\rowcolors{2}{white}{filagris}",
              r"\begin{tabularx}{\textwidth}{" + spec + "}", r"\toprule",
              r"\rowcolor{oro}" + " & ".join(r"\textbf{" + tex(h) + "}" for h in cabecera)
              + r" \\", r"\midrule"]
    for i, fila in enumerate(filas):
        fondo = r"\rowcolor{" + colores[i] + "}" if colores else ""
        lineas.append(fondo + " & ".join(tex(c) for c in fila) + r" \\")
    lineas += [r"\bottomrule", r"\end{tabularx}", "}"]
    return "\n".join(lineas)


def construir_latex(y, resultados):
    """Devuelve (código .tex, {nombre de figura: bytes})."""
    viables = [p for p in resultados if not p.descartado]
    mejor = viables[0] if viables else None
    figuras = {
        "totales.pdf": _renderizar(lambda r: grafico_totales(r, PALETA_PDF), ESTILO_LATEX,
                                   resultados, formato="pdf"),
        "corte.png": _renderizar(corte_deposito, ESTILO_LATEX, y, dpi=200),
    }

    resumen = (r"Método con mayor puntaje: \textbf{" + tex(mejor.metodo) + "} ("
               + str(mejor.total) + " puntos)." if mejor else
               "Todos los métodos fueron descartados con las características ingresadas.")
    L = [PREAMBULO_TEX,
         r"\begin{center}{\LARGE\bfseries Selección del método de explotación minera}\\[4pt]",
         f"Generado el {datetime.now():%d/%m/%Y %H:%M}" + r"\end{center}",
         r"\seccion{Resultado}", resumen,
         r"\begin{center}\includegraphics[width=\linewidth]{totales.pdf}\end{center}",
         r"\seccion{Corte del depósito}",
         r"\begin{center}\includegraphics[width=\linewidth]{corte.png}\end{center}",
         "Esquema conceptual: rumbo N-S, coordenadas locales desde cero, extensión y leyes "
         "ilustrativas.",
         r"\seccion{Comentario para la decisión}"]
    if viables:
        for i, p in enumerate(viables[:4], 1):
            L.append(r"\textbf{" + f"{i}. " + tex(p.metodo) + r":} " + tex(CONSIDERACIONES[p.metodo]) + r"\par")
    else:
        L.append("Ningún método es viable: revisar los datos de entrada.")

    filas = [["Forma", FORMA[y.forma]], ["Potencia", POTENCIA[y.potencia]],
             ["Inclinación", INCLINACION[y.inclinacion]],
             ["Distribución de leyes", DISTRIBUCION[y.distribucion]],
             ["Profundidad (informativa)", f"{y.profundidad_m:g} m"]]
    for nombre, z in (("Mineral", y.mineral), ("Techo", y.techo), ("Piso", y.piso)):
        filas += [[f"{nombre}: resistencia de la roca", RESISTENCIA[z.resistencia]],
                  [f"{nombre}: espaciamiento entre fracturas", ESPACIAMIENTO[z.espaciamiento]],
                  [f"{nombre}: resistencia de discontinuidades",
                   DISCONTINUIDADES[z.discontinuidades]]]
    colores = ["white"] * 5 + ["zmineral"] * 3 + ["ztecho"] * 3 + ["zpiso"] * 3
    L += [r"\seccion{Datos ingresados}",
          _tabla_tex(["Parámetro", "Valor"], filas, r">{\raggedright\arraybackslash}p{6.5cm}X",
                     colores)]

    rel = relativo_al_mejor(resultados)
    filas = []
    for i, p in enumerate(resultados, 1):
        pct = f"{rel[p.metodo]:.0f} %" if rel[p.metodo] is not None else "-"
        filas.append([i, p.metodo, p.geometria, p.mineral, p.techo, p.piso, p.total, pct,
                      "Descartado" if p.descartado else "Viable"])
    L += [r"\seccion{Ranking detallado}",
          _tabla_tex(["#", "Método", "Geom.", "Mineral", "Techo", "Piso", "Total",
                      "% del mejor", "Estado"], filas, r"c>{\raggedright\arraybackslash}Xccccccc")]
    L += [r"\par\vspace{6pt}",
          tex("Nota: el método asigna puntajes de idoneidad, no probabilidades. Un valor de -49 "
              "en cualquier cuadro descarta el método; Cielo abierto también se descarta si la "
              "profundidad supera 500 m. El resultado es una guía preliminar que debe "
              "complementarse con criterio técnico y económico."),
          r"\end{document}"]
    return "\n".join(L), figuras


def compilar_latex(codigo, figuras):
    """Compila con pdflatex. Devuelve (bytes del PDF o None, motivo del fallo)."""
    exe = shutil.which("pdflatex")
    if exe is None:
        return None, "pdflatex no está instalado en el servidor"
    with tempfile.TemporaryDirectory() as carpeta:
        ruta = Path(carpeta)
        (ruta / "informe.tex").write_text(codigo, encoding="utf-8")
        for nombre, datos in figuras.items():
            (ruta / nombre).write_bytes(datos)
        try:
            r = subprocess.run([exe, "-interaction=nonstopmode", "-halt-on-error", "informe.tex"],
                               cwd=carpeta, capture_output=True, timeout=90)
        except (subprocess.TimeoutExpired, OSError) as exc:
            return None, str(exc)
        pdf = ruta / "informe.pdf"
        if r.returncode != 0 or not pdf.exists():
            return None, r.stdout.decode("utf-8", "replace")[-600:]
        return pdf.read_bytes(), ""


@st.cache_data(show_spinner=False, max_entries=8)
def generar_informe(c, version):
    """PDF compilado con LaTeX (o ReportLab como respaldo)."""
    y = desde_clave(c)
    codigo, figuras = construir_latex(y, calcular(y))
    pdf, error = compilar_latex(codigo, figuras)
    if pdf is not None:
        return {"pdf": pdf, "motor": "LaTeX", "error": ""}
    return {"pdf": _pdf_reportlab(y), "motor": "ReportLab", "error": error}


@st.fragment
def seccion_pdf(c):
    """Fragmento: pulsar el botón solo re-ejecuta esta función, no toda la página."""
    if st.button("📄 Preparar informe"):
        with st.spinner("Compilando informe..."):
            generar_informe(c, VERSION_CACHE)
        st.session_state["pdf_listo"] = c
    listo = st.session_state.get("pdf_listo")
    if listo == c:
        informe = generar_informe(c, VERSION_CACHE)
        if informe["motor"] != "LaTeX":
            st.warning("No se pudo compilar con LaTeX; se generó el PDF con el motor de respaldo.")
        st.download_button("⬇️ Descargar informe PDF", data=informe["pdf"],
                           file_name="seleccion_metodo_explotacion.pdf", mime="application/pdf")
    elif listo is not None:
        st.caption("Los datos cambiaron: vuelve a preparar el informe.")


# ===================== FORMULARIO =====================
def _select(label, opciones, key, index=0):
    return st.selectbox(label, list(opciones), index=index, format_func=opciones.get, key=key)


def _potencia(numerico):
    if not numerico:
        codigo = _select("Potencia del mineral", POTENCIA, "potencia", 3)
        return codigo, POTENCIA_TIPICA[codigo]
    m = st.number_input("Potencia del mineral (m)", min_value=0.0, value=120.0, step=1.0,
                        key="potencia_m")
    codigo = clasificar_potencia(m)
    st.caption(f"Clasificación: **{POTENCIA[codigo]}**")
    return codigo, max(m, 1.0)


def _inclinacion(numerico):
    if not numerico:
        codigo = _select("Inclinación", INCLINACION, "inclinacion")
        return codigo, BUZAMIENTO_TIPICO[codigo]
    g = st.number_input("Inclinación (°)", min_value=0.0, max_value=90.0, value=10.0, step=1.0,
                        key="incl_g")
    codigo = clasificar_inclinacion(g)
    st.caption(f"Clasificación: **{INCLINACION[codigo]}**")
    return codigo, g


def _zona(nombre, clave_zona, numerico, defecto):
    st.markdown(f"**{nombre}**")
    if not numerico:
        return Geomecanica(
            _select("Resistencia de la roca", RESISTENCIA, f"{clave_zona}_res", defecto[0]),
            _select("Espaciamiento entre fracturas", ESPACIAMIENTO, f"{clave_zona}_esp", defecto[1]),
            _select("Resistencia de las discontinuidades", DISCONTINUIDADES,
                    f"{clave_zona}_dis", defecto[2]))
    c1, c2 = st.columns(2)
    ucs = c1.number_input("Resistencia a compresión simple (MPa)", min_value=0.0,
                          value=60.0, key=f"{clave_zona}_ucs")
    pres = c2.number_input("Presión del recubrimiento (MPa)", min_value=0.01,
                           value=4.0, key=f"{clave_zona}_pres")
    res = clasificar_resistencia(ucs, pres)
    base = st.radio("Espaciamiento según", ["Fracturas/m", "RQD (%)"], horizontal=True,
                    key=f"{clave_zona}_base")
    if base == "Fracturas/m":
        esp = clasificar_espaciamiento_fracturas(
            st.number_input("Fracturas por metro", min_value=0.0, value=5.0,
                            key=f"{clave_zona}_fm"))
    else:
        esp = clasificar_espaciamiento_rqd(
            st.number_input("RQD (%)", min_value=0.0, max_value=100.0, value=60.0,
                            key=f"{clave_zona}_rqd"))
    st.caption(f"Resistencia: **{RESISTENCIA[res]}** · Espaciamiento: **{ESPACIAMIENTO[esp]}**")
    dis = _select("Resistencia de las discontinuidades", DISCONTINUIDADES,
                  f"{clave_zona}_dis", defecto[2])
    return Geomecanica(res, esp, dis)


def formulario():
    with st.sidebar:
        st.header("Datos del yacimiento")
        numerico = st.toggle("Ingresar valores numéricos", value=False,
                             help="Clasifica automáticamente según los Cuadros 1.12 y 1.13.")
        st.subheader("Geometría y distribución de leyes")
        forma = _select("Forma", FORMA, "forma", 1)
        potencia, potencia_m = _potencia(numerico)
        inclinacion, buzamiento = _inclinacion(numerico)
        distribucion = _select("Distribución de leyes", DISTRIBUCION, "distribucion")
        prof = st.number_input("Profundidad desde la superficie (m) - informativa",
                               min_value=0.0, value=130.0, step=10.0)
        st.subheader("Geomecánica")
        mineral = _zona("Zona del mineral", "min", numerico, (1, 1, 1))
        techo = _zona("Caja techo", "tec", numerico, (2, 2, 1))
        piso = _zona("Caja piso", "pis", numerico, (1, 2, 0))
    return Yacimiento(forma, potencia, inclinacion, distribucion, mineral, techo, piso,
                      float(prof), float(potencia_m), float(buzamiento))


# ===================== DISEÑO =====================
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
[role="listbox"] [role="option"]:hover { background: #2E2A18 !important; }
[role="listbox"] [role="option"][aria-selected="true"] {
    background: #FFD72E !important; font-weight: 600; }
[role="listbox"] [role="option"][aria-selected="true"] * {
    color: #141416 !important; background: transparent !important; }
[role="listbox"] [role="option"][aria-selected="true"] { color: #141416 !important; }
</style>
"""


# ===================== APLICACIÓN =====================
def main():
    st.set_page_config(page_title="Selección de método de explotación", page_icon="⛏️",
                       layout="wide")
    st.markdown(CSS, unsafe_allow_html=True)
    st.title("Selección del método de explotación")

    y = formulario()
    c = clave(y)
    resultados = calcular(y)
    mejor = next((p for p in resultados if not p.descartado), None)

    if mejor:
        st.success(f"Método más recomendado: **{mejor.metodo}** ({mejor.total} puntos)")
    else:
        st.error("Todos los métodos fueron descartados con las características ingresadas.")

    if y.profundidad_m > PROF_MAX_CIELO_ABIERTO:
        st.caption(f"Cielo abierto descartado: profundidad > {PROF_MAX_CIELO_ABIERTO:g} m.")
    st.image(png_totales(c, VERSION_CACHE), width="stretch")

    rel = relativo_al_mejor(resultados)
    tabla = pd.DataFrame([{
        "Método": p.metodo, "Geometría": p.geometria, "Mineral": p.mineral, "Techo": p.techo,
        "Piso": p.piso, "Total": p.total,
        "% del mejor": rel[p.metodo], "Estado": "Descartado" if p.descartado else "Viable",
    } for p in resultados])
    tabla.index = range(1, len(tabla) + 1)
    st.subheader("Ranking")
    st.dataframe(tabla, width="stretch")

    seccion_pdf(c)
    st.caption("El método entrega puntajes de idoneidad, no probabilidades.")


if __name__ == "__main__":
    main()
