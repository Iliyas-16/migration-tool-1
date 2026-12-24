import warnings

# Suppress harmless PyTorch CPU warnings before importing easyocr/torch
warnings.filterwarnings(
    "ignore",
    message=".*'pin_memory' argument is set as true but no accelerator is found.*",
    category=UserWarning,
)
warnings.filterwarnings(
    "ignore",
    message=".*torch.quantize_per_tensor.*",
    category=UserWarning,
)

import os
import re
import cv2
import numpy as np
import fitz  # PyMuPDF
import easyocr
from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel
from typing import List, Optional

app = FastAPI(title="Asariya Forum Bulk PDF Processor")

DISCLAIMER_IMAGE = "disclaimer.jpg"

# System/hidden folders to ignore during recursive scan
IGNORED_DIRS = {"lost.dir", "$recycle.bin", "system volume information", ".git", "__pycache__"}

# Initialize OCR reader once with CPU quantization enabled for faster inference
ocr_reader = easyocr.Reader(['en'], gpu=False, quantize=True)

CATEGORY_KEYWORDS = {
    "History تاریخ": ["خلافت", "تاریخ", "صحابہ", "سیرت", "معاویہ", "history", "tareekh", "seerat"],
    "Fiqh": ["احکام", "ستر", "حجاب", "عدت", "نماز", "روزہ", "زکوٰۃ", "فقہ", "fiqh", "ahkam", "masail"],
    "Adyan": ["الفرقۃ", "خارجی", "فرقے", "ادیان", "مذاہب", "adyan", "firqa"],
    "Aadab": ["نصیحتیں", "رفاہی", "اخلاق", "آداب", "بچوں", "aadab", "akhlaq", "nasihat", "wasiyat"],
    "Aqeeda": ["جادو", "مرض", "علاج", "عقیدہ", "توحید", "شرک", "aqeeda", "tawheed"],
    "Hadees": ["انکار حدیث", "حدیث", "صحیح", "بخاری", "مسلم", "hadees", "hadith"]
}


class ScanRequest(BaseModel):
    folder_path: str


class PdfItem(BaseModel):
    file_path: str
    title: str
    author: str
    publisher: str
    category: str
    relative_path: Optional[str] = ""


class ProcessRequest(BaseModel):
    output_folder: str
    base_folder: Optional[str] = ""
    items: List[PdfItem]


class DeleteRequest(BaseModel):
    file_path: str


def clean_filename_title(filename: str) -> str:
    name = os.path.splitext(filename)[0]
    name = re.sub(r'(?i)www.kitabosunnat\.com[-_\s]*', '', name)
    name = re.sub(r'[_-]20(?=[A-Za-z0-9])', ' ', name)
    name = name.replace('_', ' ').replace('-', ' ')
    return re.sub(r'\s+', ' ', name).strip()


def detect_metadata_from_pdf(file_path: str, base_folder: str = ""):
    clean_title = clean_filename_title(os.path.basename(file_path))
    folder_context = os.path.dirname(file_path)

    rel_dir = ""
    if base_folder:
        try:
            rel_path = os.path.relpath(folder_context, base_folder)
            rel_dir = "" if rel_path == "." else rel_path
        except ValueError:
            rel_dir = ""

    author, publisher, category, extracted_text = "", "", "", ""

    try:
        doc = fitz.open(file_path)
        meta = doc.metadata or {}
        if meta.get("author") and "kitabosunnat" not in meta.get("author", "").lower():
            author = meta.get("author", "").strip()
        for i in range(min(4, len(doc))):
            extracted_text += "\n" + doc[i].get_text("text")
        doc.close()
    except Exception:
        pass

    combined_text = f"{folder_context}\n{clean_title}\n{extracted_text}"

    if not author:
        m = re.search(
            r'(?:تالیف|تصنیف|مصنف|مترجم|تحقیق|Author|By)\s*[:：\-]?\s*([^\n\r]{3,55})',
            extracted_text,
            re.IGNORECASE,
        )
        if m:
            author = m.group(1).strip()

    pub_m = re.search(
        r'((?:مکتبہ|دار|ادارہ|تنظیم|عقیدہ لائبریری|مشربہ|بیت السلام|حدیبیہ)[^\n\r]{2,45})',
        extracted_text,
    )
    if pub_m:
        publisher = pub_m.group(1).strip()

    for cat_name, keywords in CATEGORY_KEYWORDS.items():
        if any(kw.lower() in combined_text.lower() for kw in keywords):
            category = cat_name
            break

    return {
        "file_path": file_path,
        "file_name": os.path.basename(file_path),
        "relative_path": rel_dir,
        "title": clean_title,
        "author": author,
        "publisher": publisher,
        "category": category,
        "detected": bool(author or publisher or category),
    }


def detect_and_mask_black_stamp(
    img_bgr: np.ndarray, mask: np.ndarray, skip_header_footer: bool = False
) -> bool:
    """
    Pure page ko first line se last line tak, alag-alag directions/angles par
    scan karke jahan bhi 'www.KitaboSunnat.com' black stamp mile, usko mask/erase
    karta hai (Urdu text ko safe rakhne ke liye fillPoly use karta hai).
    """
    h, w, _ = img_bgr.shape
    found = False

    # Fast aur accurate OCR ke liye image scale
    ocr_scale = min(1.0, 1000.0 / max(w, h))
    img_ocr = (
        cv2.resize(
            img_bgr,
            (int(w * ocr_scale), int(h * ocr_scale)),
            interpolation=cv2.INTER_AREA,
        )
        if ocr_scale < 1.0
        else img_bgr
    )

    keywords = [
        "www.kitabosunnat.com",
        "kitabo",
        "sunnat",
        "kitaho",
        "sunn",
        "wwwkit",
        "natcom",
        "kitab",
        "unnat",
        "hosun",
        "bosun",
    ]

    # Har direction cover karne ke liye (seedha, tircha, diagonal, vertical, ulta)
    angles = [0, 18, -18, 35, -35, 90, -90, 180]
    oh, ow = img_ocr.shape[:2]
    center = (ow / 2.0, oh / 2.0)

    for angle in angles:
        if angle == 0:
            rot_img = img_ocr
            M_inv = None
        else:
            M = cv2.getRotationMatrix2D(center, angle, 1.0)
            cos = abs(M[0, 0])
            sin = abs(M[0, 1])
            new_w = int((oh * sin) + (ow * cos))
            new_h = int((oh * cos) + (ow * sin))
            M[0, 2] += (new_w / 2.0) - center[0]
            M[1, 2] += (new_h / 2.0) - center[1]

            rot_img = cv2.warpAffine(
                img_ocr,
                M,
                (new_w, new_h),
                flags=cv2.INTER_LINEAR,
                borderValue=(255, 255, 255),
            )
            M_inv = cv2.invertAffineTransform(M)

        results = ocr_reader.readtext(
            rot_img,
            detail=1,
            paragraph=False,
            text_threshold=0.25,
            low_text=0.25,
        )

        angle_found = False
        for bbox, text, conf in results:
            joined = re.sub(r"[^a-z]", "", text.lower())
            if not any(k in joined for k in keywords):
                continue

            pts = np.array(bbox, dtype=np.float32)

            if M_inv is not None:
                ones = np.ones((pts.shape[0], 1), dtype=np.float32)
                pts = (M_inv @ np.hstack([pts, ones]).T).T

            pts = (pts / ocr_scale).astype(np.int32)

            if skip_header_footer:
                cy = np.mean(pts[:, 1])
                if cy < h * 0.068 or cy > h * 0.935:
                    continue

            cv2.fillPoly(mask, [pts], 255)
            angle_found = True
            found = True

        # Ek angle par sabhi matching stamps mil gaye -> baaki angles skip karein
        if angle_found:
            break

    return found


def erase_watermark_from_page_image(page: fitz.Page, is_cover: bool = False) -> bytes:
    """Fast detection & removal of KitaboSunnat banners & inner black stamps."""
    zoom = 1.8 if is_cover else 1.5
    pix = page.get_pixmap(matrix=fitz.Matrix(zoom, zoom), alpha=False)
    img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, 3).copy()
    img_bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)

    h, w, _ = img_bgr.shape
    mask = np.zeros((h, w), dtype=np.uint8)
    found_watermark = False

    if is_cover:
        # Cover page par multi-angle black stamp detection (0% se 100% full page)
        if detect_and_mask_black_stamp(img_bgr, mask, skip_header_footer=False):
            found_watermark = True

        # Yellow cover banner mask
        hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
        yellow_mask = cv2.inRange(hsv, np.array([20, 140, 140]), np.array([38, 255, 255]))
        contours, _ = cv2.findContours(yellow_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in contours:
            x, y, cw, ch = cv2.boundingRect(cnt)
            if 10 < ch < int(h * 0.08) and cw > 10:
                cv2.rectangle(
                    mask,
                    (max(0, x - 6), max(0, y - 6)),
                    (min(w, x + cw + 6), min(h, y + ch + 6)),
                    255,
                    -1,
                )
                found_watermark = True

        if found_watermark:
            mask = cv2.dilate(mask, np.ones((7, 7), np.uint8), iterations=1)
            img_bgr = cv2.inpaint(img_bgr, mask, inpaintRadius=6, flags=cv2.INPAINT_TELEA)
    else:
        # Inner pages par bhi first line se last line tak black stamp erase karein
        if detect_and_mask_black_stamp(img_bgr, mask, skip_header_footer=False):
            found_watermark = True

        if found_watermark:
            mask = cv2.dilate(mask, np.ones((5, 5), np.uint8), iterations=1)
            img_bgr[mask > 0] = (255, 255, 255)

        # Header & footer white out
        header_h = int(h * 0.068)
        footer_h = int(h * 0.065)
        img_bgr[0:header_h, :] = (255, 255, 255)
        img_bgr[h - footer_h:h, :] = (255, 255, 255)

    _, buf = cv2.imencode(".jpg", img_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
    return buf.tobytes()


def clean_and_brand_pdf(item: PdfItem, output_folder: str, base_folder: str = ""):
    src_doc = fitz.open(item.file_path)
    out_doc = fitz.open()
    total_pages = len(src_doc)

    # 1. Page 1 (Front Cover)
    if total_pages >= 1:
        p1 = src_doc[0]
        r1 = p1.rect
        clean_cover_bytes = erase_watermark_from_page_image(p1, is_cover=True)
        new_p1 = out_doc.new_page(width=r1.width, height=r1.height)
        new_p1.insert_image(new_p1.rect, stream=clean_cover_bytes)
        new_p1.insert_textbox(
            fitz.Rect(0, r1.height - 28, r1.width, r1.height - 6),
            "www.AsariyaForum.com",
            fontsize=11,
            fontname="helv",
            align=1,
            color=(0.05, 0.35, 0.2),
        )

    # 2. Page 2 (Disclaimer)
    if os.path.exists(DISCLAIMER_IMAGE):
        ref_rect = src_doc[0].rect if total_pages >= 1 else fitz.Rect(0, 0, 595, 842)
        new_p2 = out_doc.new_page(width=ref_rect.width, height=ref_rect.height)
        new_p2.insert_image(new_p2.rect, filename=DISCLAIMER_IMAGE)

    # 3. Page 3 onwards
    for idx in range(2, total_pages):
        page = src_doc[idx]
        r = page.rect
        is_back_cover = (idx == total_pages - 1)
        clean_page_bytes = erase_watermark_from_page_image(page, is_cover=is_back_cover)
        new_page = out_doc.new_page(width=r.width, height=r.height)
        new_page.insert_image(new_page.rect, stream=clean_page_bytes)

        if not is_back_cover:
            new_page.insert_textbox(
                fitz.Rect(0, 10, r.width, 30),
                "www.AsariyaForum.com",
                fontsize=10,
                fontname="helv",
                align=1,
                color=(0.1, 0.35, 0.22),
            )
        new_page.insert_textbox(
            fitz.Rect(0, r.height - 28, r.width, r.height - 8),
            "www.AsariyaForum.com",
            fontsize=10,
            fontname="helv",
            align=1,
            color=(0.1, 0.35, 0.22),
        )

    # 4. Set PDF Properties / Metadata
    out_doc.set_metadata({
        "title": item.title,
        "author": item.author,
        "subject": f"Category: {item.category} | Publisher: {item.publisher}",
        "keywords": f"{item.category}, {item.publisher}, AsariyaForum",
        "creator": "www.AsariyaForum.com",
        "producer": "Asariya Forum PDF Engine",
    })

    # 5. Preserve original nested subfolder structure inside output_folder
    rel_dir = (item.relative_path or "").strip()
    if not rel_dir and base_folder:
        try:
            computed = os.path.relpath(os.path.dirname(item.file_path), base_folder)
            rel_dir = "" if computed == "." else computed
        except ValueError:
            rel_dir = ""

    target_dir = os.path.join(output_folder, rel_dir) if rel_dir else output_folder
    os.makedirs(target_dir, exist_ok=True)
    out_path = os.path.join(target_dir, os.path.basename(item.file_path))

    out_doc.save(out_path, garbage=1, deflate=True)
    out_doc.close()
    src_doc.close()
    return out_path


@app.post("/api/scan-folder")
def scan_folder(req: ScanRequest):
    folder_path = req.folder_path.strip().strip('"').strip("'")
    if not os.path.isdir(folder_path):
        raise HTTPException(status_code=400, detail="Folder path valid nahi hai!")

    results = []
    for root, dirs, files in os.walk(folder_path):
        dirs[:] = sorted(
            d for d in dirs
            if not d.startswith(".") and d.lower() not in IGNORED_DIRS
        )
        for f in sorted(files):
            if f.lower().endswith(".pdf"):
                full_path = os.path.join(root, f)
                results.append(detect_metadata_from_pdf(full_path, base_folder=folder_path))

    return {
        "total": len(results),
        "base_folder": folder_path,
        "files": results,
    }


@app.get("/api/properties")
def get_properties(file_path: str):
    if not os.path.exists(file_path):
        raise HTTPException(status_code=404, detail="File nahi mili")
    doc = fitz.open(file_path)
    info = {
        "file_name": os.path.basename(file_path),
        "file_path": file_path,
        "size_mb": round(os.path.getsize(file_path) / (1024 * 1024), 2),
        "pages": len(doc),
        "metadata": doc.metadata,
    }
    doc.close()
    return info


@app.post("/api/delete-pdf")
def delete_pdf(req: DeleteRequest):
    if os.path.exists(req.file_path):
        os.remove(req.file_path)
        return {"status": "deleted", "file_path": req.file_path}
    raise HTTPException(status_code=404, detail="File nahi mili")


@app.post("/api/process-batch")
def process_batch(req: ProcessRequest):
    processed = 0
    errors = []
    for item in req.items:
        try:
            clean_and_brand_pdf(item, req.output_folder, base_folder=req.base_folder or "")
            processed += 1
        except Exception as e:
            errors.append({"file": item.file_path, "error": str(e)})
    return {"processed": processed, "errors": errors}


@app.get("/favicon.ico", include_in_schema=False)
def favicon():
    return Response(status_code=204)


app.mount("/static", StaticFiles(directory="static"), name="static")


@app.get("/")
def serve_home():
    return FileResponse("static/index.html")