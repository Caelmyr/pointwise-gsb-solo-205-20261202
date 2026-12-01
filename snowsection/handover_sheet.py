"""Render the single authorized handover sheet, receipt and scope preview.

The raster/PDF documents only ever show pixels that belong to the declared
authorization crops: the colour-difference preview is exactly the reference
authorized crop grid (non-evidence pixels are synthetic checker marks), and the
PDF embeds only the cropped authorized images/preview.
"""

from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .render import decorate_layer, heatmap, png_bytes


PALE = (247, 244, 236)
SURFACE = (255, 255, 255)
TITLE = (20, 38, 48)
DETAIL = (70, 84, 90)
MUTED = (110, 124, 128)
LINE = (196, 206, 198)
ACCENT = (21, 75, 117)
ACCENT_SOFT = (225, 237, 247)
AMBER = (214, 158, 54)        # authorization scope insufficient
RED = (214, 96, 84)            # source photo not captured
PURPLE = (178, 110, 214)       # both limitations on one reading
GREEN = (47, 125, 86)
PAGE_W, PAGE_H = 1240, 1754
MARGIN = 66

_FONT_CANDIDATES = [
    Path(__file__).resolve().parent / "fonts" / "NotoSansSC-Regular.otf",
    Path.home() / ".fonts" / "NotoSansSC-Regular.otf",
    Path("/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc"),
    Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"),
    Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
]
_FONT_PATH = next((path for path in _FONT_CANDIDATES if path.exists()), None)
_FONT_CACHE: dict[tuple[int, bool], ImageFont.FreeTypeFont] = {}


def font(size, bold=False):
    key = (int(size), bool(bold))
    if key not in _FONT_CACHE:
        if _FONT_PATH is not None and _FONT_PATH.suffix.lower() in {".ttf", ".otf", ".ttc"}:
            try:
                _FONT_CACHE[key] = ImageFont.truetype(str(_FONT_PATH), int(size))
            except OSError:
                _FONT_CACHE[key] = ImageFont.load_default(size=int(size))
        else:
            _FONT_CACHE[key] = ImageFont.load_default(size=int(size))
    return _FONT_CACHE[key]


def wrap_text(text, face, max_width):
    """Word-aware wrapping; long CJK runs are broken character by character."""
    import re

    def split_long(word):
        chunks, chunk = [], ""
        for char in word:
            if chunk and face.getlength(chunk + char) > max_width:
                chunks.append(chunk)
                chunk = char
            else:
                chunk += char
        if chunk:
            chunks.append(chunk)
        return chunks

    lines = []
    for paragraph in str(text).split("\n"):
        line = ""
        for token in re.findall(r"\S+|\s+", paragraph):
            if token.isspace():
                if line and face.getlength(line + " ") <= max_width:
                    line += " "
                continue
            pieces = split_long(token) if face.getlength(token) > max_width else [token]
            for piece in pieces:
                candidate = line + piece
                if not line or face.getlength(candidate) <= max_width:
                    line = candidate
                else:
                    lines.append(line.rstrip())
                    line = piece
        lines.append(line.rstrip())
    return lines or [""]


class PdfPage:
    def __init__(self):
        self.image = Image.new("RGB", (PAGE_W, PAGE_H), PALE)
        self.draw = ImageDraw.Draw(self.image)
        self.y = MARGIN

    def space(self, needed):
        return self.y + needed <= PAGE_H - MARGIN

    def new_page(self):
        return PdfPage()


class PdfDoc:
    """Minimal paginated PDF composer with wrapped bilingual text."""

    def __init__(self):
        self.pages = [PdfPage()]

    @property
    def page(self):
        return self.pages[-1]

    def _ensure(self, height):
        if not self.page.space(height):
            self.pages.append(PdfPage())

    def text(self, value, size=16, color=DETAIL, *, gap=7, bold=False, x=None, width=None):
        face = font(size, bold)
        max_width = width or (PAGE_W - 2 * MARGIN)
        for line in wrap_text(value, face, max_width):
            line_height = int(size * 1.42) + 2
            self._ensure(line_height)
            self.page.draw.text((x if x is not None else MARGIN, self.page.y), line,
                                font=face, fill=color)
            self.page.y += line_height
        self.page.y += gap

    def heading(self, value, size=22):
        self.page.y += 4
        self.text(value, size=size, color=ACCENT, gap=4, bold=True)
        self.rule(width=2, color=LINE, gap=12)

    def rule(self, color=LINE, width=2, gap=10):
        self._ensure(width + gap)
        self.page.draw.line((MARGIN, self.page.y, PAGE_W - MARGIN, self.page.y),
                            fill=color, width=width)
        self.page.y += width + gap

    def kv_table(self, rows, value_width_ratio=0.62, size=15):
        label_x = MARGIN + 8
        value_x = MARGIN + int((PAGE_W - 2 * MARGIN) * (1 - value_width_ratio))
        value_w = PAGE_W - MARGIN - value_x
        for label, value in rows:
            face = font(size)
            value_lines = wrap_text("" if value is None else str(value), face, value_w)
            row_height = max(22, len(value_lines) * int(size * 1.42) + 6)
            self._ensure(row_height + 4)
            self.page.draw.line((MARGIN, self.page.y - 2, PAGE_W - MARGIN, self.page.y - 2),
                                fill=LINE, width=1)
            self.page.draw.text((label_x, self.page.y + 2), str(label), font=font(size - 1),
                                fill=MUTED)
            for index, line in enumerate(value_lines):
                self.page.draw.text((value_x, self.page.y + 2 + index * int(size * 1.42)),
                                    line, font=face, fill=TITLE)
            self.page.y += row_height + 5
        self.page.y += 6

    def picture(self, array, max_height=470, caption=None):
        image = Image.fromarray(np.asarray(array))
        ratio = min((PAGE_W - 2 * MARGIN) / image.width, max_height / image.height)
        view = image.resize((max(1, round(image.width * ratio)),
                             max(1, round(image.height * ratio))), Image.Resampling.NEAREST)
        self._ensure(view.height + (34 if caption else 14))
        placement_x = MARGIN + ((PAGE_W - 2 * MARGIN - view.width) // 2)
        self.page.image.paste(view, (placement_x, self.page.y))
        self.page.y += view.height + 8
        if caption:
            self.text(caption, size=13, color=MUTED, gap=10)
        else:
            self.page.y += 6

    def save_pdf(self, reference=""):
        total = len(self.pages)
        for index, page in enumerate(self.pages, 1):
            draw = ImageDraw.Draw(page.image)
            draw.line((MARGIN, PAGE_H - 58, PAGE_W - MARGIN, PAGE_H - 58), fill=LINE, width=1)
            face = font(13)
            draw.text((MARGIN, PAGE_H - 46),
                      f"SnowSection · Authorized evidence handover 交接单 · {reference or ''}"[:110],
                      font=face, fill=MUTED)
            stamp = f"Page {index} / {total}"
            width = face.getlength(stamp)
            draw.text((PAGE_W - MARGIN - width, PAGE_H - 46), stamp, font=face, fill=MUTED)
        buffer = BytesIO()
        self.pages[0].image.save(
            buffer, "PDF", resolution=150.0, save_all=True,
            append_images=[page.image for page in self.pages[1:]],
            title="SnowSection authorized handover sheet",
        )
        return buffer.getvalue()


def render_handover_preview(magnitude, common, category_masks, polygon_local=None):
    """Pure reference-crop-grid preview: heatmap of recomputed ΔE plus limit marks."""
    main = np.where(common, magnitude, np.nan)
    rgb, _interval = heatmap(main, common, {"palette": "vitrail"})
    cat_auth, cat_capture, cat_both = category_masks
    if np.any(cat_auth):
        rgb = decorate_layer(rgb, cat_auth, AMBER, fill=0.42, outline=0.85)
    if np.any(cat_capture):
        rgb = decorate_layer(rgb, cat_capture, RED, fill=0.42, outline=0.85)
    if np.any(cat_both):
        rgb = decorate_layer(rgb, cat_both, PURPLE, fill=0.5, outline=0.9)
    if polygon_local is not None and len(polygon_local) >= 3:
        image = Image.fromarray(rgb)
        draw = ImageDraw.Draw(image)
        points = [(float(x), float(y)) for x, y in polygon_local]
        line_width = max(1, round(rgb.shape[1] / 360))
        draw.line(points + [points[0]], fill=(250, 238, 199), width=line_width)
        rgb = np.asarray(image)
    return png_bytes(rgb)


def _matrix_lines(matrix):
    return ["  ".join(f"{value:9.4f}" for value in row) for row in matrix]


def render_sheet_pdf(sheet, preview_bytes):
    """Render the one authoritative handover sheet as a readable PDF."""
    doc = PdfDoc()
    identity = sheet["identity"]
    alignment = sheet["alignment"]
    scope = sheet["scope"]
    quals = sheet["review_qualification"]
    auths = sheet["authorizations"]
    capabilities = sheet["capabilities"]

    doc.text("SNOWSECTION · AUTHORIZED EVIDENCE HANDOVER", size=15, color=ACCENT, gap=2, bold=True)
    doc.text("授权证据交接单（唯一交接单）", size=33, color=TITLE, gap=4, bold=True)
    doc.text("Authorized dual-photo colour-difference record · one sheet governs acceptance",
             size=16, color=DETAIL, gap=10)
    doc.rule()
    doc.kv_table([
        ("Sheet ID / 交接单编号", sheet["sheet_id"]),
        ("Issued at / 签发时间", sheet["issued_at"]),
        ("Issuing lab / 发出方", f"{sheet['issuer_lab']} ({sheet.get('operator') or 'operator未记录'})"),
        ("Recipient lab / 接收实验室", sheet["recipient_lab"] or "（待接收方填写）"),
        ("Grant reference / 授权编号", sheet["grant_reference"] or "（未填写）"),
        ("Package schema", sheet["schema"]),
    ])

    doc.heading("1. Original record identity · 原单身份（可追溯）")
    doc.kv_table([
        ("Survey / 原调查", f"{identity['workspace_title']}  ·  {identity['workspace_id']}"),
        ("Finding / 原记录", f"{identity['operation_title']} ({identity['operation']})"),
        ("Result ID / 原单ID", identity["result_id"]),
        ("Fingerprint / 证据指纹", identity["result_fingerprint"]),
        ("Recorded at / 保存时间", identity["result_created_at"]),
        ("Original review / 原复核状态",
         f"{alignment.get('review_status', 'unreviewed')}"
         + (f" · {alignment.get('reviewer','')} · {alignment.get('reviewed_at','')}"
            if alignment.get("review_status") == "verified" else "")),
    ])

    doc.heading("2. Carried registration · 沿用原单对位与原图坐标")
    doc.text(sheet["coordinate_convention"], size=14, color=DETAIL, gap=6)
    doc.kv_table([
        ("Model / 对位模型", f"{alignment.get('model','translation')} · markers {alignment.get('marker_count', 0)}"
                             f" · RMS {alignment.get('rms_px') if alignment.get('rms_px') is not None else 'n/a (stated shift)'} px"
                             f" · inliers {alignment.get('inliers', 0)}"),
        ("Matrix maps moving→reference (original coords)", ""),
    ])
    for line in _matrix_lines(alignment["matrix"]):
        doc.text(line, size=15, color=TITLE, gap=1, x=MARGIN + 10)
    doc.text(alignment.get("qualification", ""), size=14, color=ACCENT, gap=10)

    doc.heading("3. Authorized export regions · 每照一块授权原像区域")
    rows = []
    for auth in auths:
        region = auth["region"]
        rows.append((
            f"{auth['role']} · {auth['name'][:46]}",
            f"capture {auth['capture_id'][:8]}…  original {auth['original_width']}×{auth['original_height']} px; "
            f"authorized rect [left,top,right,bottom]=[{region[0]},{region[1]},{region[2]},{region[3]}] "
            f"→ crop {auth['crop_width']}×{auth['crop_height']}; grant {auth.get('grant_id') or '—'}",
        ))
    doc.kv_table(rows, value_width_ratio=0.72, size=14)
    doc.text("Package members carry pixels only inside these rectangles; each crop and support "
             "mask is hash-bound to this sheet. 包内原图、支持面与预览只含上述授权像素。",
             size=13, color=MUTED, gap=10)

    doc.heading("4. Actually recomputable scope · 实际可复算范围与边缘记录")
    doc.kv_table([
        ("Candidate readings / 候选读数", scope["candidate_pixels"]),
        ("Recomputable from package / 落在授权证据内", scope["recomputable_pixels"]),
        ("授权范围不够 (authorization_scope_insufficient)",
         f"{scope['blocked_authorization_scope_pixels']} px — 需要借用另一张原图授权裁边外、但原片拍实的像素"),
        ("原照没拍实 (source_not_captured)",
         f"{scope['blocked_source_not_captured_pixels']} px — 另一张原照此处无有效探测器像素（空洞/画面外），与授权无关"),
        ("Both limits / 两类同时发生", scope["blocked_both_pixels"]),
        ("Reference-side unsupported / 参考片自身缺支持", scope["reference_unsupported_pixels"]),
        ("Full edge ledger / 边缘明细", "scope/edge-ledger.csv (one row per blocked reading)"),
        ("Local readings / 读数表", "readings/local-colour-readings.csv (original coordinates)"),
    ], value_width_ratio=0.66, size=14)

    preview = Image.open(BytesIO(preview_bytes)).convert("RGB")
    doc.picture(np.asarray(preview), max_height=430,
                caption="Result preview = reference authorized crop grid only. "
                        "Amber marks 授权范围不够; red marks 原照没拍实; purple both; dark checker = no evidence.")

    doc.heading("5. Operations the recipient can actually perform · 包里可分辨的操作")
    capability_rows = []
    labels = {
        "adopt_verified_alignment_recompute": "A. 采用原已核对位，只复算有证局部色差",
        "independent_registration_check": "B. 坚持独立核对对位（需对位点原像）",
        "receipt": "C. 证据不足时保留收件回执，等待可分享对位原像",
        "single_handover_sheet": "D. 仅认本份交接单作为复核资格依据",
    }
    for key, label in labels.items():
        item = capabilities.get(key, {})
        available = item.get("available", False)
        status = "AVAILABLE 可做" if available else "BLOCKED 证据不足"
        reason = item.get("reason") or item.get("reason_code") or ""
        capability_rows.append((f"{label} — {status}", reason))
    doc.kv_table(capability_rows, value_width_ratio=0.6, size=14)

    doc.heading("6. Review qualification and limits · 复核资格与边界")
    for statement in quals["statements"]:
        doc.text("• " + statement, size=15, color=TITLE, gap=6)
    doc.page.y += 6
    doc.kv_table([
        ("Issuer signature / 发出方签字", "______________________   date __________"),
        ("Recipient signature / 接收方签字", "______________________   date __________"),
    ], value_width_ratio=0.5, size=15)
    return doc.save_pdf(reference=sheet["grant_reference"] or sheet["sheet_id"][:8])


def render_receipt_pdf(receipt):
    """One-page receiver receipt (收件回执)."""
    doc = PdfDoc()
    doc.text("SNOWSECTION · HANDOVER RECEIPT", size=15, color=ACCENT, gap=2, bold=True)
    doc.text("收件回执 / Receipt of Authorized Handover", size=30, color=TITLE, gap=8, bold=True)
    doc.rule()
    doc.kv_table([
        ("Receipt ID / 回执编号", receipt["receipt_id"]),
        ("Recorded at / 回执时间", receipt["issued_at"]),
        ("Package SHA-256 / 包摘要", receipt["package_sha256"]),
        ("Handover sheet / 交接单", receipt["sheet_id"]),
        ("Original result / 原单", f"{receipt['identity']['result_id']} ({receipt['identity']['operation']})"),
        ("Original fingerprint / 原指纹", receipt["identity"]["result_fingerprint"]),
        ("Recipient lab / 接收实验室", receipt["recipient_lab"]),
        ("Recipient operator / 接收经办人", receipt.get("operator") or "—"),
        ("Recipient note / 备注", receipt.get("note") or "—"),
    ])
    doc.heading("Integrity checked at receipt · 收件时核验")
    audit = receipt.get("integrity", {})
    doc.kv_table([
        ("Checksum-verified members / 校验成员数", f"{audit.get('checked_members', 0)} files"),
        ("Single handover sheet / 唯一交接单", "yes" if audit.get("single_sheet") else "no"),
        ("Authorized pixel audit / 授权像素审计", "passed" if audit.get("pixel_audit") else "failed"),
        ("Summary recomputation consistency / 复算一致性",
         "matches" if audit.get("consistency_matches") else "not compared"),
    ])
    scope = receipt.get("scope", {})
    doc.heading("Scope visible in the package · 包内实际范围")
    doc.kv_table([
        ("Recomputable local readings", scope.get("recomputable_pixels", 0)),
        ("授权范围不够 pixels", scope.get("blocked_authorization_scope_pixels", 0)),
        ("原照没拍实 pixels", scope.get("blocked_source_not_captured_pixels", 0)),
        ("Independent alignment check",
         "available" if receipt.get("capabilities", {}).get("independent_registration_check", {}).get("available")
         else "blocked — awaiting shareable alignment images"),
    ])
    doc.heading("Meaning of this receipt · 回执效力")
    doc.text(receipt["statement"], size=15, color=TITLE, gap=8)
    doc.text(receipt.get("next_step", ""), size=15, color=ACCENT, gap=8)
    doc.page.y += 18
    doc.kv_table([
        ("Received by / 收件人签字", "______________________   date __________"),
    ], value_width_ratio=0.5, size=15)
    return doc.save_pdf(reference=receipt["receipt_id"][:8])
