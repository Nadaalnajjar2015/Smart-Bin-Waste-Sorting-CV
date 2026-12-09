"""Shared reportlab helpers for the project PDFs."""
import json
import os
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import Paragraph, SimpleDocTemplate, Table, TableStyle

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STUDENT_FILE = os.path.join(ROOT, "project", "student.json")


def student():
    if os.path.exists(STUDENT_FILE):
        with open(STUDENT_FILE, encoding="utf-8") as f:
            return json.load(f)
    return {"names": "STUDENT NAME", "ids": "STUDENT ID", "section": ""}


ss = getSampleStyleSheet()
TITLE = ParagraphStyle("t", parent=ss["Title"], fontSize=15, spaceAfter=2, leading=18)
SUB = ParagraphStyle("s", parent=ss["Normal"], fontSize=9, alignment=1, textColor=colors.HexColor("#444444"))
H = ParagraphStyle("h", parent=ss["Heading2"], fontSize=11, spaceBefore=6, spaceAfter=2, textColor=colors.HexColor("#1f3b6f"))
B = ParagraphStyle("b", parent=ss["Normal"], fontSize=9.2, leading=12, alignment=4)
SMALL = ParagraphStyle("sm", parent=B, fontSize=8, leading=10)
CAP = ParagraphStyle("c", parent=ss["Normal"], fontSize=8, alignment=1, textColor=colors.HexColor("#444444"))


def doc(path, top=1.4):
    return SimpleDocTemplate(path, pagesize=A4, leftMargin=1.8 * cm, rightMargin=1.8 * cm,
                             topMargin=top * cm, bottomMargin=1.3 * cm)


def header(title, phase):
    s = student()
    sec = f" · Section {s['section']}" if s.get("section") else ""
    return [Paragraph(title, TITLE),
            Paragraph(f"Computer Vision (0135326) · Dr. Akram Fatayer · Al-Zaytoonah University of Jordan · {phase}", SUB),
            Paragraph(f"<b>{s['names']}</b> ({s['ids']}){sec}", SUB)]


def table(rows, widths, font=8.4):
    cell = ParagraphStyle("cell", parent=ss["Normal"], fontSize=font, leading=font + 2)
    head = ParagraphStyle("head", parent=cell, textColor=colors.white, fontName="Helvetica-Bold")
    rows = [[Paragraph(str(v), head if r == 0 else cell) for v in row] for r, row in enumerate(rows)]
    t = Table(rows, colWidths=widths)
    t.setStyle(TableStyle([
        ("FONTSIZE", (0, 0), (-1, -1), font),
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1f3b6f")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#999999")),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#eef2f8")]),
        ("TOPPADDING", (0, 0), (-1, -1), 2), ("BOTTOMPADDING", (0, 0), (-1, -1), 2),
    ]))
    return t


def P(text, style=B):
    return Paragraph(text, style)
