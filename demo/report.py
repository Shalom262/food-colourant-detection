"""Generate a one-page image screening report in memory."""
from io import BytesIO
from zoneinfo import ZoneInfo

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.platypus import Image, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle


def build_report(label, image, analysed_at, image_sha256):
    if label not in ("Low", "Medium", "High"):
        raise ValueError("Invalid intensity category")
    output = BytesIO()
    document = SimpleDocTemplate(
        output, pagesize=A4, rightMargin=48, leftMargin=48,
        topMargin=42, bottomMargin=42, title="CS-MON Colour Intensity Screening Report",
        author="CS-MON Research Demonstrator",
    )
    styles = getSampleStyleSheet()
    ink = colors.HexColor("#183d39")
    muted = colors.HexColor("#596b70")
    title = ParagraphStyle("ReportTitle", parent=styles["Title"], fontSize=21,
                           leading=27, alignment=0, textColor=ink)
    body = ParagraphStyle("ReportBody", parent=styles["BodyText"], fontSize=10,
                          leading=15, textColor=muted)
    result_style = ParagraphStyle("Result", fontName="Helvetica-Bold", fontSize=32,
                                  leading=42, alignment=TA_CENTER, textColor=ink)
    result_caption = ParagraphStyle("ResultCaption", parent=body, alignment=TA_CENTER)
    local_time = analysed_at.astimezone(ZoneInfo("Asia/Colombo"))
    story = [Paragraph("CS-MON", body), Spacer(1, 7),
             Paragraph("Colour intensity screening report", title), Spacer(1, 18)]
    metadata = Table([
        ["Analysis reference", image_sha256[:12].upper()],
        ["Analysed at", local_time.strftime("%d %b %Y, %I:%M %p") + " (Asia/Colombo, UTC+05:30)"],
        ["Model", "CS-MON - Colour-Space Mamba-Ordinal Network"],
    ], colWidths=[112, 387])
    metadata.setStyle(TableStyle([
        ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
        ("FONTNAME", (1, 0), (-1, -1), "Helvetica"),
        ("FONTSIZE", (0, 0), (-1, -1), 9),
        ("TEXTCOLOR", (0, 0), (-1, -1), muted),
        ("LEFTPADDING", (0, 0), (-1, -1), 0),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 9),
    ]))
    story.extend([metadata, Spacer(1, 17)])
    result_box = Table([[Paragraph("Estimated intensity", result_caption)],
                        [Paragraph(label, result_style)]], colWidths=[499])
    result_box.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#e4f1ed")),
        ("TOPPADDING", (0, 0), (-1, 0), 15),
        ("BOTTOMPADDING", (0, -1), (-1, -1), 15),
    ]))
    preview = BytesIO()
    image.convert("RGB").save(preview, format="PNG")
    preview.seek(0)
    story.extend([result_box, Spacer(1, 22),
                  Image(preview, width=210, height=210, kind="proportional"),
                  Spacer(1, 8), Paragraph("Model input image - 224 x 224 pixels", result_caption),
                  Spacer(1, 22), Paragraph("Scope of this report", styles["Heading3"]),
                  Paragraph("This report records an image-based estimate of a predefined intensity category. "
                            "It does not identify colourants, measure dye concentration, determine health risk, "
                            "or establish regulatory compliance. It is not a laboratory test or a food safety certificate.", body)])

    def footer(canvas, doc):
        canvas.saveState()
        canvas.setStrokeColor(colors.HexColor("#dce5e3"))
        canvas.line(48, 39, A4[0] - 48, 39)
        canvas.setFont("Helvetica", 8)
        canvas.setFillColor(muted)
        canvas.drawString(48, 26, "CS-MON | Research demonstrator")
        canvas.drawRightString(A4[0] - 48, 26, f"Page {doc.page}")
        canvas.restoreState()

    document.build(story, onFirstPage=footer, onLaterPages=footer)
    return output.getvalue()
