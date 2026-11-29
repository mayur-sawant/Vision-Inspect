"""PDF inspection report generation (ReportLab), built only from stored results."""

from __future__ import annotations

import io

import cv2
import numpy as np
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.lib.utils import ImageReader
from reportlab.platypus import (
    Image,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from backend.app.repositories.result_store import InspectionRecord
from backend.app.services.anomaly_map import Region
from backend.app.services.visualization import draw_regions, encode_image

NAVY = colors.HexColor("#0b1220")
ACCENT = colors.HexColor("#22d3ee")
OK = colors.HexColor("#10b981")
BAD = colors.HexColor("#ef4444")
MUTED = colors.HexColor("#64748b")
GRID = colors.HexColor("#cbd5e1")

LIMITATIONS = [
    "EfficientAD is an unsupervised anomaly detector trained on normal images only. It flags deviations "
    "from learned normal appearance and does not identify defect types.",
    "The anomaly score is not a probability. The decision threshold was calibrated on held-out normal "
    "validation images and may need re-calibration for different cameras, lighting or product variants.",
    "Visual anomaly extent is a heuristic based on score and affected area, not a verified engineering "
    "assessment of physical damage.",
    "Results apply only to the product category the model was trained on (VisA dataset imagery).",
    "This report is decision support; critical quality decisions require qualified human review.",
]


def _header_footer(canvas, doc) -> None:
    canvas.saveState()
    w, h = A4
    canvas.setFillColor(NAVY)
    canvas.rect(0, h - 22 * mm, w, 22 * mm, stroke=0, fill=1)
    canvas.setFillColor(ACCENT)
    canvas.rect(0, h - 22 * mm, 4 * mm, 22 * mm, stroke=0, fill=1)
    canvas.setFillColor(colors.white)
    canvas.setFont("Helvetica-Bold", 16)
    canvas.drawString(12 * mm, h - 13 * mm, "VISIONINSPECT")
    canvas.setFont("Helvetica", 9)
    canvas.setFillColor(colors.HexColor("#94a3b8"))
    canvas.drawString(12 * mm, h - 18 * mm, "AI-Powered Industrial Visual Quality Inspection")
    canvas.drawRightString(w - 12 * mm, h - 13 * mm, "Inspection Report")
    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(MUTED)
    canvas.drawString(12 * mm, 10 * mm, "Generated from actual model inference output. Not a certification.")
    canvas.drawRightString(w - 12 * mm, 10 * mm, f"Page {doc.page}")
    canvas.restoreState()


def _img(data: bytes, max_w: float, max_h: float) -> Image:
    reader = ImageReader(io.BytesIO(data))
    iw, ih = reader.getSize()
    scale = min(max_w / iw, max_h / ih)
    return Image(io.BytesIO(data), width=iw * scale, height=ih * scale)


def _overlay_with_boxes(record: InspectionRecord) -> bytes:
    """Draw region boxes (from normalised coordinates) onto the stored overlay."""
    data = record.images["overlay"][0]
    if not record.result.regions:
        return data
    bgr = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    h, w = rgb.shape[:2]
    regions = [
        Region(g.id, round(g.bbox_normalized.x * w), round(g.bbox_normalized.y * h),
               max(1, round(g.bbox_normalized.width * w)), max(1, round(g.bbox_normalized.height * h)),
               g.area_px, g.area_pct, g.mean_score, g.max_score)
        for g in record.result.regions
    ]
    return encode_image(draw_regions(rgb, regions))


def generate_report(record: InspectionRecord) -> bytes:
    r = record.result
    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4, topMargin=30 * mm, bottomMargin=18 * mm,
                            leftMargin=14 * mm, rightMargin=14 * mm,
                            title=f"VisionInspect report {r.inspection_id}", author="VisionInspect")
    styles = getSampleStyleSheet()
    h2 = ParagraphStyle("h2", parent=styles["Heading2"], textColor=NAVY, fontSize=12, spaceBefore=8, spaceAfter=4)
    body = ParagraphStyle("body", parent=styles["BodyText"], fontSize=9, leading=12)
    small = ParagraphStyle("small", parent=body, fontSize=8, leading=10, textColor=MUTED)
    verdict_color = BAD if r.is_anomalous else OK

    story = []
    verdict = Table(
        [[Paragraph(f"<font color='white' size='14'><b>{r.prediction.upper()}</b></font>", body),
          Paragraph(f"<font color='white'>Score {r.anomaly_score:.4f} &nbsp;|&nbsp; "
                    f"{r.score_ratio:.2f}x threshold &nbsp;|&nbsp; Extent: {r.anomaly_extent.level.upper()}"
                    "</font>", body)]],
        colWidths=[45 * mm, None],
    )
    verdict.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), verdict_color),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 8), ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
        ("LEFTPADDING", (0, 0), (-1, -1), 8),
    ]))
    story += [verdict, Spacer(1, 6)]

    story.append(Paragraph("Inspection summary", h2))
    rows = [
        ["Inspection ID", r.inspection_id],
        ["Date / time (UTC)", r.created_at.strftime("%Y-%m-%d %H:%M:%S")],
        ["Product category", r.category],
        ["Prediction", r.prediction],
        ["Anomaly score (raw)", f"{r.anomaly_score:.6f}"],
        ["Calibrated threshold", f"{r.decision.threshold:.6f} ({r.decision.method})"],
        ["Visual anomaly extent", f"{r.anomaly_extent.level} - {r.anomaly_extent.affected_area_pct:.2f}% area, "
                                  f"{r.anomaly_extent.region_count} region(s)"],
        ["Processing time", f"{r.processing_time.total_ms:.0f} ms (inference {r.processing_time.inference_ms:.0f} ms)"],
        ["Image", f"{r.image.width}x{r.image.height} {r.image.format}"],
        ["Model", f"{r.model.name} - {r.model.version} ({r.model.runtime}, input "
                  f"{r.model.input_size[0]}x{r.model.input_size[1]})"],
    ]
    t = Table([[Paragraph(f"<b>{k}</b>", body), Paragraph(str(v), body)] for k, v in rows],
              colWidths=[45 * mm, None])
    t.setStyle(TableStyle([
        ("GRID", (0, 0), (-1, -1), 0.4, GRID),
        ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#f1f5f9")),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
    ]))
    story.append(t)

    story.append(Paragraph("Visual analysis", h2))
    col_w = (A4[0] - 28 * mm - 8 * mm) / 3
    cells = [_img(record.images[k][0], col_w, 60 * mm) for k in ("original", "heatmap")]
    cells.append(_img(_overlay_with_boxes(record), col_w, 60 * mm))
    imgs = Table([cells, [Paragraph(c, small) for c in ("Original", "Anomaly heatmap", "Overlay + regions")]],
                 colWidths=[col_w + 2 * mm] * 3)
    imgs.setStyle(TableStyle([("ALIGN", (0, 0), (-1, -1), "CENTER"), ("VALIGN", (0, 0), (-1, -1), "MIDDLE")]))
    story.append(imgs)

    story.append(Paragraph("Explanation", h2))
    story.append(Paragraph(r.explanation, body))

    story.append(Paragraph("Detected regions", h2))
    if r.regions:
        reg_rows = [["ID", "x, y (px)", "w x h (px)", "Area %", "Mean score", "Max score"]]
        reg_rows += [[f"R{g.id}", f"{g.bbox.x:.0f}, {g.bbox.y:.0f}", f"{g.bbox.width:.0f} x {g.bbox.height:.0f}",
                      f"{g.area_pct:.3f}", f"{g.mean_score:.4f}", f"{g.max_score:.4f}"] for g in r.regions]
        rt = Table(reg_rows, repeatRows=1)
        rt.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), NAVY), ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTSIZE", (0, 0), (-1, -1), 8), ("GRID", (0, 0), (-1, -1), 0.4, GRID),
        ]))
        story.append(rt)
    else:
        story.append(Paragraph("No region exceeded the calibrated pixel threshold.", body))

    story.append(Paragraph("Important limitations", h2))
    for item in LIMITATIONS:
        story.append(Paragraph(f"&bull; {item}", small))

    doc.build(story, onFirstPage=_header_footer, onLaterPages=_header_footer)
    return buf.getvalue()
