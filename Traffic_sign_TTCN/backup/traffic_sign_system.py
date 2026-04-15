"""
╔══════════════════════════════════════════════════════════════════╗
║   HỆ THỐNG NHẬN DIỆN & PHÂN LOẠI BIỂN BÁO GIAO THÔNG VIỆT NAM  ║
║   YOLOv8 + Gradio — Full System                                  ║
║   Đáp ứng toàn bộ yêu cầu đề tài                                ║
╚══════════════════════════════════════════════════════════════════╝

Cài đặt trước khi chạy:
    pip install ultralytics gradio opencv-python pandas pillow

Chạy:
    python traffic_sign_system.py

Sau đó mở trình duyệt tại: http://localhost:7860
"""

# ══════════════════════════════════════════════════════════════════
#  IMPORT
# ══════════════════════════════════════════════════════════════════

import cv2
import numpy as np
import pandas as pd
import sqlite3
import time
import os
import tempfile
import shutil
from pathlib import Path
from datetime import datetime
from dataclasses import dataclass
from typing import Optional, Generator

import gradio as gr
from ultralytics import YOLO
from PIL import Image

# ══════════════════════════════════════════════════════════════════
#  CẤU HÌNH — THAY ĐỔI CÁC GIÁ TRỊ NÀY CHO PHÙ HỢP
# ══════════════════════════════════════════════════════════════════

MODEL_PATH   = "best.pt"
IMGSZ        = 832          # kích thước ảnh đầu vào model
CONF_DEFAULT = 0.25          # ngưỡng confidence mặc định
IOU_DEFAULT  = 0.45          # ngưỡng IoU cho NMS
DB_PATH      = "detections.db"
EXPORT_DIR   = "exports"

# Màu sắc bounding box theo nhóm biển báo (BGR)
CATEGORY_COLORS = {
    "cam":       (0,   0,   220),   # đỏ    — biển cấm
    "nguy_hiem": (0,   140, 255),   # cam   — biển nguy hiểm
    "hieu_lenh": (0,   200, 0  ),   # xanh  — biển hiệu lệnh
    "chi_dan":   (200, 100, 0  ),   # xanh đậm — biển chỉ dẫn
    "default":   (180, 130, 70 ),   # xám   — không xác định nhóm
}


# ══════════════════════════════════════════════════════════════════
#  MODULE 1 — THU NHẬN DỮ LIỆU
# ══════════════════════════════════════════════════════════════════

@dataclass
class Frame:
    image:       np.ndarray
    source:      str
    source_path: str
    frame_id:    int
    timestamp:   float
    width:       int
    height:      int

    @property
    def rgb(self):
        return cv2.cvtColor(self.image, cv2.COLOR_BGR2RGB)


class ImageSource:
    SUPPORTED_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tiff"}

    def __init__(self, path: str):
        self.path = Path(path)
        if self.path.is_dir():
            self._files = sorted([
                f for f in self.path.iterdir()
                if f.suffix.lower() in self.SUPPORTED_EXT
            ])
        else:
            self._files = [self.path]

    def read(self, index: int = 0) -> Frame:
        f = self._files[index]
        img = cv2.imread(str(f))
        h, w = img.shape[:2]
        return Frame(img, "image", str(f), 0, time.time(), w, h)

    def stream(self) -> Generator[Frame, None, None]:
        for i, f in enumerate(self._files):
            img = cv2.imread(str(f))
            if img is None:
                continue
            h, w = img.shape[:2]
            yield Frame(img, "image", str(f), i, time.time(), w, h)

    @property
    def count(self):
        return len(self._files)


class VideoSource:
    def __init__(self, path: str, skip_frames: int = 0):
        self.path = Path(path)
        self.skip_frames = skip_frames
        self._cap = cv2.VideoCapture(str(path))

    @property
    def fps(self):          return self._cap.get(cv2.CAP_PROP_FPS)
    @property
    def total_frames(self): return int(self._cap.get(cv2.CAP_PROP_FRAME_COUNT))
    @property
    def duration_sec(self): return self.total_frames / max(self.fps, 1)
    @property
    def width(self):        return int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    @property
    def height(self):       return int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    def stream(self) -> Generator[Frame, None, None]:
        self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        fid = 0
        skip = 0
        while True:
            ret, img = self._cap.read()
            if not ret:
                break
            if skip > 0:
                skip -= 1
                continue
            yield Frame(img, "video", str(self.path), fid, time.time(),
                        self.width, self.height)
            fid += 1
            skip = self.skip_frames

    def release(self):
        self._cap.release()

    def __enter__(self):  return self
    def __exit__(self, *a): self.release()


class CameraSource:
    def __init__(self, index: int = 0, width: int = 1280,
                 height: int = 720, fps: int = 30,
                 rtsp_url: Optional[str] = None):
        src = rtsp_url or index
        self._label = rtsp_url or f"camera:{index}"
        self._cap = cv2.VideoCapture(src)
        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH,  width)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self._cap.set(cv2.CAP_PROP_FPS, fps)
        self._w = int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self._h = int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    def read_one(self) -> Frame:
        ret, img = self._cap.read()
        if not ret:
            raise IOError("Không đọc được frame từ camera")
        return Frame(img, "camera", self._label, 0, time.time(),
                     self._w, self._h)

    def stream(self, max_frames: int = 0) -> Generator[Frame, None, None]:
        fid = 0
        while True:
            ret, img = self._cap.read()
            if not ret:
                break
            yield Frame(img, "camera", self._label, fid, time.time(),
                        self._w, self._h)
            fid += 1
            if max_frames and fid >= max_frames:
                break

    def release(self):
        self._cap.release()

    def __enter__(self):  return self
    def __exit__(self, *a): self.release()


# ══════════════════════════════════════════════════════════════════
#  MODULE 2 — TIỀN XỬ LÝ ẢNH
# ══════════════════════════════════════════════════════════════════

def preprocess_frame(frame: Frame, target_size: int = 1280) -> np.ndarray:
    """
    Letterbox resize + normalize về [0,1].
    YOLO tự làm bước này — hàm này dùng để demo pipeline.
    """
    img = frame.rgb.copy()
    h, w = img.shape[:2]
    scale = target_size / max(h, w)
    nw, nh = int(w * scale), int(h * scale)
    img = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((target_size, target_size, 3), 114, dtype=np.uint8)
    pt = (target_size - nh) // 2
    pl = (target_size - nw) // 2
    canvas[pt:pt+nh, pl:pl+nw] = img
    return canvas.astype(np.float32) / 255.0


def denoise(image: np.ndarray, strength: int = 3) -> np.ndarray:
    """Lọc nhiễu Gaussian nhẹ."""
    k = max(1, strength) * 2 + 1
    return cv2.GaussianBlur(image, (k, k), 0)


def enhance_contrast(image: np.ndarray) -> np.ndarray:
    """Tăng cường độ tương phản bằng CLAHE trên kênh L."""
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l = clahe.apply(l)
    return cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2BGR)

# Thêm hàm smart resize (Thêm)
def smart_resize(image: np.ndarray) -> tuple[np.ndarray, str]:
    h, w = image.shape[:2]
    long_side = max(h, w)

    if long_side < 320:
        scale  = 320 / long_side
        action = "phong-to"
    elif long_side > 1280:
        scale  = 1280 / long_side
        action = "thu-nho"
    else:
        return image, f"Giu nguyen {w}x{h}px (hop le)"

    new_w = int(w * scale)
    new_h = int(h * scale)

    # INTER_AREA cho thu nhỏ (sắc nét hơn), INTER_LINEAR cho phóng to
    interp  = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    resized = cv2.resize(image, (new_w, new_h), interpolation=interp)

    label = "Thu nho" if action == "thu-nho" else "Phong to"
    msg   = f"{label}: {w}x{h} → {new_w}x{new_h}px (x{scale:.2f})"
    return resized, msg

# ══════════════════════════════════════════════════════════════════
#  MODULE 3 — PHÁT HIỆN & PHÂN LOẠI (YOLOv8)
# ══════════════════════════════════════════════════════════════════

def get_category(label: str) -> str:
    """Phân nhóm nhãn biển báo theo tên."""
    label_lower = label.lower()
    if any(k in label_lower for k in ["cam", "no_", "no-", "stop",
                                       "cấm", "36", "40", "50", "60", "70", "80", "100"]):
        return "cam"
    if any(k in label_lower for k in ["nguy", "warning", "danger",
                                       "intersection", "curve", "children"]):
        return "nguy_hiem"
    if any(k in label_lower for k in ["hieu", "mandatory", "must",
                                       "roundabout", "straight"]):
        return "hieu_lenh"
    if any(k in label_lower for k in ["chi", "guide", "info",
                                       "hospital", "parking", "direction"]):
        return "chi_dan"
    return "default"


def get_box_color(label: str) -> tuple:
    return CATEGORY_COLORS.get(get_category(label), CATEGORY_COLORS["default"])


def draw_detections(image: np.ndarray, results,
                    show_conf: bool = True) -> np.ndarray:
    """
    Vẽ bounding box + nhãn + confidence lên ảnh.
    Trả về ảnh BGR đã annotated.
    """
    img = image.copy()
    names = results.names

    for box in results.boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        cls   = int(box.cls[0])
        conf  = float(box.conf[0])
        label = names[cls]
        color = get_box_color(label)

        # Bounding box
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)

        # Label background
        text = f"{label} {conf:.0%}" if show_conf else label
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
        cv2.rectangle(img, (x1, y1 - th - 8), (x1 + tw + 6, y1), color, -1)

        # Label text
        cv2.putText(img, text, (x1 + 3, y1 - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1,
                    cv2.LINE_AA)

    # Đếm tổng số biển
    count = len(results.boxes)
    cv2.putText(img, f"Phat hien: {count} bien bao",
                (12, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.9,
                (0, 220, 0), 2, cv2.LINE_AA)

    return img


#def run_detection(image: np.ndarray, model: YOLO,
#                 conf: float, iou: float,
#                  denoise_img: bool = False,
#                  enhance_img: bool = False):
#    """Chạy inference YOLO trên một ảnh BGR."""
#    img = image.copy()
#    if denoise_img:
#        img = denoise(img)
#    if enhance_img:
#        img = enhance_contrast(img)
#    results = model(img, imgsz=IMGSZ, conf=conf, iou=iou, verbose=False)[0]
#    return results, img
def run_detection(image: np.ndarray, model: YOLO,
                  conf: float, iou: float,
                  denoise_img: bool = False,
                  enhance_img: bool = False):
    """Chạy inference YOLO trên một ảnh BGR."""
    img = image.copy()

    # Bước 1: smart resize trước khi làm gì khác
    img, resize_msg = smart_resize(img)

    # Bước 2: tiền xử lý tuỳ chọn
    if denoise_img:
        img = denoise(img)
    if enhance_img:
        img = enhance_contrast(img)

    # Bước 3: inference — YOLO tự letterbox về đúng IMGSZ=832
    results = model(img, imgsz=IMGSZ, conf=conf, iou=iou, verbose=False)[0]
    return results, img, resize_msg

# ══════════════════════════════════════════════════════════════════
#  MODULE 4 — LƯU TRỮ & THỐNG KÊ (SQLite)
# ══════════════════════════════════════════════════════════════════

def init_db(db_path: str = DB_PATH):
    """Tạo database và bảng nếu chưa có."""
    conn = sqlite3.connect(db_path)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS detections (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp   TEXT    NOT NULL,
            source_type TEXT,
            source_path TEXT,
            frame_id    INTEGER DEFAULT 0,
            label       TEXT    NOT NULL,
            category    TEXT,
            confidence  REAL,
            x1 INTEGER, y1 INTEGER, x2 INTEGER, y2 INTEGER,
            img_width   INTEGER,
            img_height  INTEGER
        )
    """)
    conn.commit()
    conn.close()


def save_detections(results, source_type: str = "image",
                    source_path: str = "", frame_id: int = 0,
                    db_path: str = DB_PATH):
    """Lưu tất cả detection trong một frame vào DB."""
    if len(results.boxes) == 0:
        return
    conn = sqlite3.connect(db_path)
    now = datetime.now().isoformat(timespec="seconds")
    names = results.names
    h, w = results.orig_shape

    rows = []
    for box in results.boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        cls   = int(box.cls[0])
        label = names[cls]
        rows.append((
            now, source_type, source_path, frame_id,
            label, get_category(label), round(float(box.conf[0]), 4),
            x1, y1, x2, y2, w, h
        ))

    conn.executemany("""
        INSERT INTO detections
            (timestamp, source_type, source_path, frame_id,
             label, category, confidence,
             x1, y1, x2, y2, img_width, img_height)
        VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)
    """, rows)
    conn.commit()
    conn.close()


def load_history(db_path: str = DB_PATH, limit: int = 500) -> pd.DataFrame:
    """Lấy lịch sử detection từ DB."""
    if not Path(db_path).exists():
        return pd.DataFrame()
    conn = sqlite3.connect(db_path)
    df = pd.read_sql_query(
        f"SELECT * FROM detections ORDER BY id DESC LIMIT {limit}", conn)
    conn.close()
    return df


def get_statistics(db_path: str = DB_PATH) -> pd.DataFrame:
    """Thống kê số lượng biển theo nhãn và nhóm."""
    if not Path(db_path).exists():
        return pd.DataFrame()
    conn = sqlite3.connect(db_path)
    df = pd.read_sql_query("""
        SELECT
            label          AS "Nhãn biển báo",
            category       AS "Nhóm",
            COUNT(*)       AS "Số lần phát hiện",
            ROUND(AVG(confidence)*100, 1) AS "Độ tin cậy TB (%)"
        FROM detections
        GROUP BY label, category
        ORDER BY "Số lần phát hiện" DESC
    """, conn)
    conn.close()
    return df


def clear_db(db_path: str = DB_PATH):
    """Xóa toàn bộ dữ liệu trong DB."""
    if Path(db_path).exists():
        conn = sqlite3.connect(db_path)
        conn.execute("DELETE FROM detections")
        conn.commit()
        conn.close()


def export_csv(db_path: str = DB_PATH) -> str:
    """Xuất toàn bộ lịch sử ra file CSV."""
    df = load_history(db_path, limit=100000)
    if df.empty:
        return None
    os.makedirs(EXPORT_DIR, exist_ok=True)
    out = os.path.join(EXPORT_DIR,
                       f"detections_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv")
    df.to_csv(out, index=False, encoding="utf-8-sig")
    return out


# ══════════════════════════════════════════════════════════════════
#  MODULE 5 — XỬ LÝ VIDEO (ghi video output)
# ══════════════════════════════════════════════════════════════════

def process_video_file(video_path: str, model: YOLO,
                       conf: float, iou: float,
                       skip: int = 2,
                       progress_cb=None) -> str:
    """
    Chạy detection trên toàn bộ video, ghi output ra file mp4.
    Trả về đường dẫn file output.
    """
    vsrc = VideoSource(video_path, skip_frames=skip)
    out_path = os.path.join(
        tempfile.gettempdir(),
        f"output_{datetime.now().strftime('%H%M%S')}.mp4"
    )
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(
        out_path, fourcc,
        max(vsrc.fps / (skip + 1), 1),
        (vsrc.width, vsrc.height)
    )

    total = vsrc.total_frames
    processed = 0
    for frame in vsrc.stream():
        results, _ = run_detection(frame.image, model, conf, iou)
        annotated = draw_detections(frame.image, results)
        writer.write(annotated)
        save_detections(results, "video", video_path, frame.frame_id)
        processed += 1
        if progress_cb:
            pct = min(processed * (skip + 1) / max(total, 1), 1.0)
            progress_cb(pct, desc=f"Frame {processed}...")

    writer.release()
    vsrc.release()
    return out_path


# ══════════════════════════════════════════════════════════════════
#  TẢI MODEL
# ══════════════════════════════════════════════════════════════════

def load_model() -> Optional[YOLO]:
    if not Path(MODEL_PATH).exists():
        print(f"[WARN] Không tìm thấy model: {MODEL_PATH}")
        return None
    try:
        m = YOLO(MODEL_PATH)
        print(f"[OK] Đã tải model: {MODEL_PATH}")
        return m
    except Exception as e:
        print(f"[ERR] Lỗi tải model: {e}")
        return None


# ══════════════════════════════════════════════════════════════════
#  GIAO DIỆN GRADIO
# ══════════════════════════════════════════════════════════════════

def build_ui(model: Optional[YOLO]) -> gr.Blocks:

    model_ok = model is not None
    model_status = (
        f"Model: {Path(MODEL_PATH).name} — sẵn sàng"
        if model_ok
        else f"CẢNH BÁO: Không tìm thấy model tại {MODEL_PATH}"
    )

    # ── Hàm xử lý ảnh tĩnh ─────────────────────────────────────
    # def handle_image(img_pil, conf, iou, show_conf,
    #                  do_denoise, do_enhance):
    #     if img_pil is None:
    #         return None, "Vui lòng tải ảnh lên.", pd.DataFrame()
    #     if not model_ok:
    #         return None, "Model chưa được tải.", pd.DataFrame()

    #     img_bgr = cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)
    #     results, _ = run_detection(img_bgr, model, conf, iou,
    #                                do_denoise, do_enhance)
    #     annotated = draw_detections(img_bgr, results, show_conf)
    #     annotated_rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
    #     save_detections(results, "image", "uploaded")

    #     # Tạo bảng thống kê cho ảnh này
    #     names = results.names
    #     rows = [{"Nhãn": names[int(b.cls[0])],
    #              "Nhóm": get_category(names[int(b.cls[0])]),
    #              "Confidence": f"{float(b.conf[0]):.1%}"}
    #             for b in results.boxes]
    #     df = pd.DataFrame(rows) if rows else pd.DataFrame(
    #         columns=["Nhãn", "Nhóm", "Confidence"])

    #     msg = f"Phát hiện {len(results.boxes)} biển báo."
    #     return annotated_rgb, msg, df
    def handle_image(img_pil, conf, iou, show_conf,
                    do_denoise, do_enhance):
        if img_pil is None:
            return None, "Vui lòng tải ảnh lên.", pd.DataFrame()
        if not model_ok:
            return None, "Model chưa được tải.", pd.DataFrame()

        img_bgr = cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)

        # Nhận đủ 3 giá trị từ run_detection
        results, img_used, resize_msg = run_detection(img_bgr, model, conf, iou,
                                                    do_denoise, do_enhance)

        # Dùng img_used (đã qua smart_resize) để vẽ bbox
        annotated = draw_detections(img_used, results, show_conf)
        annotated_rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
        save_detections(results, "image", "uploaded")

        names = results.names
        rows = [{"Nhãn": names[int(b.cls[0])],
                "Nhóm": get_category(names[int(b.cls[0])]),
                "Confidence": f"{float(b.conf[0]):.1%}"}
                for b in results.boxes]
        df = pd.DataFrame(rows) if rows else pd.DataFrame(
            columns=["Nhãn", "Nhóm", "Confidence"])

        # Hiển thị cả thông tin resize lẫn số biển phát hiện
        msg = f"{resize_msg} | Phát hiện {len(results.boxes)} biển báo."
        return annotated_rgb, msg, df
    
    # ── Hàm xử lý video file ───────────────────────────────────
    def handle_video(video_path, conf, iou, skip, progress=gr.Progress()):
        if video_path is None:
            return None, "Vui lòng tải video lên."
        if not model_ok:
            return None, "Model chưa được tải."
        try:
            out = process_video_file(
                video_path, model, conf, iou, int(skip),
                progress_cb=lambda p, desc="": progress(p, desc=desc)
            )
            return out, f"Xử lý xong! Kết quả: {out}"
        except Exception as e:
            return None, f"Lỗi: {e}"

    # ── Hàm xử lý camera (chụp 1 frame) ───────────────────────
    def handle_camera_capture(cam_index, conf, iou):
        if not model_ok:
            return None, "Model chưa được tải."
        try:
            with CameraSource(index=int(cam_index)) as cam:
                frame = cam.read_one()
            results, _ = run_detection(frame.image, model, conf, iou)
            annotated = draw_detections(frame.image, results)
            annotated_rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
            save_detections(results, "camera", f"cam:{cam_index}")
            return annotated_rgb, f"Chụp OK — {len(results.boxes)} biển báo."
        except Exception as e:
            return None, f"Lỗi camera: {e}"

    # ── Hàm lấy thống kê ───────────────────────────────────────
    def handle_stats():
        df = get_statistics()
        total = len(load_history())
        if df.empty:
            return pd.DataFrame(), "Chưa có dữ liệu."
        msg = f"Tổng cộng {total} lần phát hiện, {len(df)} loại biển báo."
        return df, msg

    # ── Hàm xuất CSV ───────────────────────────────────────────
    def handle_export():
        path = export_csv()
        if path is None:
            return None, "Không có dữ liệu để xuất."
        return path, f"Đã xuất: {path}"

    # ── Hàm xóa lịch sử ────────────────────────────────────────
    def handle_clear():
        clear_db()
        return "Đã xóa toàn bộ lịch sử."

    # ── Hàm lấy lịch sử ────────────────────────────────────────
    def handle_history():
        df = load_history(limit=200)
        if df.empty:
            return pd.DataFrame(), "Chưa có dữ liệu."
        cols = ["id", "timestamp", "source_type", "label",
                "category", "confidence"]
        return df[cols], f"{len(df)} bản ghi gần nhất."

    # ════════════════════════════════════════════════════════════
    #  XÂY DỰNG GIAO DIỆN
    # ════════════════════════════════════════════════════════════
    css = """
    .status-ok   { color: #16a34a; font-weight: 500; }
    .status-warn { color: #dc2626; font-weight: 500; }
    footer { display: none !important; }
    """

    with gr.Blocks(
        title="Nhận diện biển báo giao thông Việt Nam",
        theme=gr.themes.Soft(primary_hue="blue"),
        css=css,
    ) as demo:

        # ── Header ──────────────────────────────────────────────
        gr.HTML("""
        <div style="text-align:center; padding:20px 0 8px;">
          <h1 style="font-size:1.8rem; font-weight:700; margin:0;">
            Hệ thống nhận diện &amp; phân loại biển báo giao thông
          </h1>
          <p style="color:#64748b; margin:6px 0 0;">
            YOLOv8m · Dữ liệu biển báo Việt Nam · Gradio UI
          </p>
        </div>
        """)

        # Trạng thái model
        status_cls = "status-ok" if model_ok else "status-warn"
        gr.HTML(f'<p class="{status_cls}" style="text-align:center;">'
                f'{model_status}</p>')

        # ── Tham số chung ────────────────────────────────────────
        with gr.Accordion("Tham số detection", open=False):
            with gr.Row():
                conf_slider = gr.Slider(0.1, 0.9, value=CONF_DEFAULT,
                    step=0.05, label="Ngưỡng Confidence",
                    info="Cao hơn = ít phát hiện nhưng chính xác hơn")
                iou_slider  = gr.Slider(0.1, 0.9, value=IOU_DEFAULT,
                    step=0.05, label="Ngưỡng IoU (NMS)",
                    info="Thấp hơn = ít bounding box chồng lên nhau")
            with gr.Row():
                show_conf_cb  = gr.Checkbox(True,  label="Hiển thị confidence trên ảnh")
                do_denoise_cb = gr.Checkbox(False, label="Lọc nhiễu trước khi detect")
                do_enhance_cb = gr.Checkbox(False, label="Tăng cường độ tương phản")

        # ════════════════════════════════════════════════════════
        #  TAB 1 — ẢNH TĨNH
        # ════════════════════════════════════════════════════════
        with gr.Tab("Nhận diện ảnh"):
            gr.Markdown("### Tải ảnh lên để nhận diện biển báo")
            with gr.Row():
                with gr.Column(scale=1):
                    img_input = gr.Image(
                        type="pil",
                        label="Ảnh đầu vào",
                        image_mode="RGB",
                        sources=["upload", "clipboard"],
                    )
                    btn_img = gr.Button("Nhận diện", variant="primary")

                with gr.Column(scale=1):
                    img_output = gr.Image(label="Kết quả nhận diện",
                                          type="numpy")
                    img_msg    = gr.Textbox(label="Thông báo",
                                            interactive=False)

            img_table = gr.Dataframe(
                label="Biển báo phát hiện được",
                interactive=False,
                wrap=True,
            )

            btn_img.click(
                handle_image,
                inputs=[img_input, conf_slider, iou_slider,
                        show_conf_cb, do_denoise_cb, do_enhance_cb],
                outputs=[img_output, img_msg, img_table],
            )

            # Ví dụ mẫu (nếu có ảnh test)
            gr.Examples(
                examples=[],
                inputs=img_input,
                label="Ảnh mẫu (kéo thả ảnh vào ô bên trái để thử)",
            )

        # ════════════════════════════════════════════════════════
        #  TAB 2 — VIDEO FILE
        # ════════════════════════════════════════════════════════
        with gr.Tab("Nhận diện video"):
            gr.Markdown("""
            ### Tải video lên để nhận diện toàn bộ
            > **Lưu ý:** Video dài sẽ mất nhiều thời gian xử lý.
            > Tăng **Skip frames** để nhanh hơn (ít chính xác hơn).
            """)
            with gr.Row():
                with gr.Column(scale=1):
                    vid_input  = gr.Video(label="Video đầu vào",
                                          sources=["upload"])
                    skip_slider = gr.Slider(0, 10, value=2, step=1,
                        label="Skip frames",
                        info="Bỏ qua N frame giữa mỗi lần detect")
                    btn_vid = gr.Button("Xử lý video", variant="primary")
                    vid_msg = gr.Textbox(label="Trạng thái",
                                         interactive=False)

                with gr.Column(scale=1):
                    vid_output = gr.Video(label="Video kết quả")

            btn_vid.click(
                handle_video,
                inputs=[vid_input, conf_slider, iou_slider, skip_slider],
                outputs=[vid_output, vid_msg],
            )

        # ════════════════════════════════════════════════════════
        #  TAB 3 — CAMERA TRỰC TIẾP
        # ════════════════════════════════════════════════════════
        with gr.Tab("Camera trực tiếp"):
            gr.Markdown("""
            ### Chụp ảnh từ webcam và nhận diện
            > **Tip:** Để xem livestream, dùng lệnh riêng:
            > `python traffic_sign_system.py --camera`
            """)
            with gr.Row():
                with gr.Column(scale=1):
                    cam_idx    = gr.Number(value=0, label="Camera index",
                                           info="0 = webcam mặc định")
                    btn_cam    = gr.Button("Chụp & nhận diện",
                                           variant="primary")
                    cam_msg    = gr.Textbox(label="Thông báo",
                                            interactive=False)

                with gr.Column(scale=1):
                    cam_output = gr.Image(label="Kết quả",
                                          type="numpy")

            btn_cam.click(
                handle_camera_capture,
                inputs=[cam_idx, conf_slider, iou_slider],
                outputs=[cam_output, cam_msg],
            )

            # Livestream với gr.Image streaming
            gr.Markdown("---")
            gr.Markdown("#### Livestream (nếu trình duyệt hỗ trợ)")
            with gr.Row():
                stream_img = gr.Image(
                    sources=["webcam"],
                    streaming=True,
                    label="Webcam stream — kết quả hiển thị bên phải",
                    type="numpy",
                )
                stream_out = gr.Image(label="Kết quả real-time",
                                      type="numpy")

            def stream_detect(frame_rgb):
                if frame_rgb is None or not model_ok:
                    return frame_rgb
                img_bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
                results, _ = run_detection(img_bgr, model,
                                           CONF_DEFAULT, IOU_DEFAULT)
                annotated = draw_detections(img_bgr, results)
                return cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)

            stream_img.stream(stream_detect,
                              inputs=stream_img,
                              outputs=stream_out)

        # ════════════════════════════════════════════════════════
        #  TAB 4 — THỐNG KÊ & LỊCH SỬ
        # ════════════════════════════════════════════════════════
        with gr.Tab("Thống kê & Lịch sử"):
            gr.Markdown("### Thống kê số lượng biển báo đã phát hiện")

            with gr.Row():
                btn_stats   = gr.Button("Cập nhật thống kê",
                                         variant="primary")
                btn_history = gr.Button("Xem lịch sử chi tiết")
                btn_export  = gr.Button("Xuất CSV")
                btn_clear   = gr.Button("Xóa lịch sử", variant="stop")

            stats_msg  = gr.Textbox(label="Thông báo", interactive=False)
            stats_table = gr.Dataframe(
                label="Thống kê theo loại biển báo",
                interactive=False,
                wrap=True,
            )
            hist_table = gr.Dataframe(
                label="Lịch sử phát hiện (200 gần nhất)",
                interactive=False,
                wrap=True,
            )
            export_file = gr.File(label="File CSV xuất ra")

            btn_stats.click(handle_stats,
                            outputs=[stats_table, stats_msg])
            btn_history.click(handle_history,
                              outputs=[hist_table, stats_msg])
            btn_export.click(handle_export,
                             outputs=[export_file, stats_msg])
            btn_clear.click(handle_clear, outputs=stats_msg)

        # ════════════════════════════════════════════════════════
        #  TAB 5 — HƯỚNG DẪN SỬ DỤNG
        # ════════════════════════════════════════════════════════
        with gr.Tab("Hướng dẫn"):
            gr.Markdown("""
## Hướng dẫn sử dụng hệ thống

### Nhận diện ảnh
1. Vào tab **Nhận diện ảnh**
2. Kéo thả hoặc bấm để tải ảnh lên
3. Điều chỉnh tham số nếu cần (mở rộng phần *Tham số detection*)
4. Bấm **Nhận diện** — kết quả hiện ngay bên phải

### Nhận diện video
1. Vào tab **Nhận diện video**
2. Tải file video lên (mp4, avi, mov...)
3. Chỉnh **Skip frames** để cân bằng tốc độ/chất lượng
4. Bấm **Xử lý video** — tiến trình hiển thị bên dưới nút

### Camera trực tiếp
- **Chụp 1 frame:** Chọn index camera → Bấm *Chụp & nhận diện*
- **Livestream:** Bật webcam trong phần Livestream — kết quả hiện real-time

### Tham số quan trọng
| Tham số | Ý nghĩa | Khuyến nghị |
|---|---|---|
| Confidence | Ngưỡng để coi là phát hiện | 0.25 – 0.5 |
| IoU | Ngưỡng loại bỏ box trùng | 0.4 – 0.6 |
| Skip frames | Bỏ qua N frame trong video | 2 – 5 |

### Màu sắc bounding box
- 🔴 Đỏ — Biển cấm
- 🟠 Cam — Biển nguy hiểm
- 🟢 Xanh lá — Biển hiệu lệnh
- 🔵 Xanh đậm — Biển chỉ dẫn

### Thống kê & xuất dữ liệu
- Mọi kết quả được tự động lưu vào `detections.db`
- Tab **Thống kê & Lịch sử** để xem tổng hợp
- Bấm **Xuất CSV** để tải file Excel-compatible
            """)

        # ── Footer ──────────────────────────────────────────────
        gr.HTML("""
        <div style="text-align:center; color:#94a3b8;
                    font-size:0.8rem; padding:16px 0;">
          Hệ thống nhận diện biển báo giao thông · YOLOv8m ·
          Xây dựng với Ultralytics + Gradio
        </div>
        """)

    return demo


# ══════════════════════════════════════════════════════════════════
#  ENTRY POINT
# ══════════════════════════════════════════════════════════════════

def run_camera_livestream(model: YOLO, cam_index: int = 0,
                          conf: float = CONF_DEFAULT,
                          iou: float = IOU_DEFAULT):
    """
    Chạy livestream camera trong terminal (không cần Gradio).
    Nhấn Q để thoát.
    """
    print(f"[Camera] Mở camera {cam_index}... Nhấn Q để thoát.")
    with CameraSource(index=cam_index) as cam:
        for frame in cam.stream():
            results, _ = run_detection(frame.image, model, conf, iou)
            annotated = draw_detections(frame.image, results)
            cv2.imshow("Nhan dien bien bao giao thong", annotated)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    cv2.destroyAllWindows()


if __name__ == "__main__":
    import sys

    # Khởi tạo database
    init_db()
    os.makedirs(EXPORT_DIR, exist_ok=True)

    # Tải model
    model = load_model()

    # Chạy livestream nếu có flag --camera
    if "--camera" in sys.argv:
        if model:
            run_camera_livestream(model)
        else:
            print("[ERR] Cần model để chạy camera mode.")
        sys.exit(0)

    # Khởi chạy Gradio
    print("\n" + "="*55)
    print("  Khởi động giao diện Gradio...")
    print("  Truy cập: http://localhost:7860")
    print("="*55 + "\n")

    demo = build_ui(model)
    demo.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=False,          # True nếu muốn link public (Colab)
        inbrowser=True,       # Tự mở trình duyệt
        show_error=True,
    )
