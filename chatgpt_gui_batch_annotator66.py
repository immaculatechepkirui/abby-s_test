# ============================================================
# chatgpt_gui_batch_annotator66.py
# Part 1 / 4  ユーティリティ・描画ラベル・解析ワーカー
# ============================================================
# -*- coding: utf-8 -*-
import sys, os, cv2, glob, time, re, shutil, platform, subprocess, math, warnings
import numpy as np
import pandas as pd
from collections import deque, defaultdict
from datetime import datetime

# PyTorch
import torch
import torch.nn as nn
import torch.utils.data as torchdata

# PyQt6
from PyQt6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QPushButton, QLabel, QFileDialog, QLineEdit, QSlider, QProgressBar,
    QGroupBox, QFormLayout, QRadioButton, QCheckBox, QTextEdit, QMessageBox,
    QSpinBox, QDoubleSpinBox, QTabWidget
)
from PyQt6.QtCore import Qt, QThread, pyqtSignal, QObject, QPoint, QRect, QPointF, QRectF
from PyQt6.QtGui import QImage, QPixmap, QPainter, QPen, QPolygon

# OpenCV: UIスレッド競合回避
try:
    cv2.setNumThreads(0)
except Exception:
    pass

# 依存
try:
    from skimage.measure import regionprops_table
    from cellpose.models import CellposeModel
    from scipy.spatial.distance import cdist
    from scipy.optimize import linear_sum_assignment
    from sklearn.ensemble import RandomForestClassifier
    import joblib
except ImportError as e:
    print(f"エラー: 必要ライブラリ未インストール: {e}")
    print('pip install "cellpose[all]" scikit-image scipy scikit-learn joblib matplotlib を実行してください。')
    sys.exit(1)

# PyTorch 高速化
try:
    torch.backends.cudnn.benchmark = True
    torch.set_float32_matmul_precision('high')
except Exception:
    pass

# matplotlib（バックエンドは Part 2/3 でも使用）
try:
    import matplotlib.pyplot as plt
except Exception as e:
    print(f"警告: matplotlib初期化に失敗: {e}")

# ---------------------------- ユーティリティ
def is_segmentation_weight(path: str) -> bool:
    if not path: return False
    base = os.path.basename(path).lower()
    ext = os.path.splitext(path)[1].lower()
    if "classifier" in base: return False
    if base.startswith("size_"): return False
    return ext in (".pth", ".npy")

def is_classifier_file(path: str) -> bool:
    if not path: return False
    return os.path.splitext(path)[1].lower() in (".joblib", ".pt", ".pkl")

def ensure_abs(p): return os.path.abspath(os.path.normpath(p))
def ensure_dir(p): os.makedirs(p, exist_ok=True); return p

def estimate_eta(elapsed_per_unit, remaining_units):
    if elapsed_per_unit <= 0: return "ETA: --:--"
    sec = int(elapsed_per_unit * max(0, remaining_units))
    m, s = divmod(sec, 60); h, m = divmod(m, 60)
    return f"ETA: {h:d}:{m:02d}:{s:02d}" if h > 0 else f"ETA: {m:02d}:{s:02d}"

# ---------------------------- カスタムQLabel（ズーム/パン/描画）
class AnnotationLabel(QLabel):
    clicked = pyqtSignal(QPoint)
    polygon_drawn = pyqtSignal(QPolygon)
    roi_drawn = pyqtSignal(QRect)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setStyleSheet("background-color: black; color: white;")
        # インスタンス属性
        self.original_pixmap: QPixmap | None = None
        self.drawing_mode: bool = False
        self.current_polygon_points = []
        self.roi_start_point: QPoint | None = None
        self.roi_end_point:   QPoint | None = None
        self.zoom_factor: float = 1.0
        self.pan_offset = QPointF(0.0, 0.0)
        self.last_pan_pos = QPoint()
        self.panning = False

    def set_pixmap(self, pixmap, *, preserve_view=False):
        if pixmap is None or (isinstance(pixmap, QPixmap) and pixmap.isNull()):
            self.original_pixmap = None
        else:
            self.original_pixmap = pixmap
        if not preserve_view:
            self.zoom_factor = 1.0
            self.pan_offset = QPointF(0.0, 0.0)
        self.update()

    def wheelEvent(self, event):
        if self.original_pixmap is None: return
        old_zoom = self.zoom_factor
        delta = event.angleDelta().y()
        self.zoom_factor *= (1.2 if delta > 0 else 1/1.2)
        self.zoom_factor = max(0.5, min(self.zoom_factor, 10.0))
        mouse_pos = event.position()
        factor = (1.0 - (self.zoom_factor / max(old_zoom, 1e-6)))
        dx = (mouse_pos.x() - self.pan_offset.x()) * factor
        dy = (mouse_pos.y() - self.pan_offset.y()) * factor
        self.pan_offset += QPointF(dx, dy)
        self.update()

    def mousePressEvent(self, event):
        if self.drawing_mode:
            if event.button() == Qt.MouseButton.LeftButton:
                self.current_polygon_points.append(event.pos()); self.update()
            elif event.button() == Qt.MouseButton.RightButton and len(self.current_polygon_points) > 2:
                self.polygon_drawn.emit(QPolygon(self.current_polygon_points))
                self.current_polygon_points = []; self.update()
        else:
            if event.button() == Qt.MouseButton.MiddleButton:
                self.panning = True; self.last_pan_pos = event.pos()
            elif event.button() == Qt.MouseButton.RightButton:
                self.roi_start_point = event.pos(); self.roi_end_point = event.pos(); self.update()
            elif event.button() == Qt.MouseButton.LeftButton and self.original_pixmap is not None:
                self.clicked.emit(event.pos())
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        if event.buttons() & Qt.MouseButton.MiddleButton and self.panning:
            delta = QPointF(event.pos() - self.last_pan_pos)
            self.pan_offset += delta; self.last_pan_pos = event.pos(); self.update()
        elif event.buttons() & Qt.MouseButton.RightButton and self.roi_start_point:
            self.roi_end_point = event.pos(); self.update()
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.MouseButton.MiddleButton:
            self.panning = False
        elif event.button() == Qt.MouseButton.RightButton and not self.drawing_mode:
            if self.roi_start_point is not None and self.roi_end_point is not None:
                rect = QRect(self.roi_start_point, self.roi_end_point).normalized()
                self.roi_drawn.emit(rect)
            self.roi_start_point = None; self.roi_end_point = None; self.update()
        super().mouseReleaseEvent(event)

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.fillRect(self.rect(), Qt.GlobalColor.black)
        if self.original_pixmap is None:
            painter.setPen(Qt.GlobalColor.white)
            painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, "ここにビデオが表示されます")
            return
        target_rect, _ = self.get_transform_details()
        painter.drawPixmap(target_rect.toRect(), self.original_pixmap)
        if self.drawing_mode and len(self.current_polygon_points) > 0:
            pen = QPen(Qt.GlobalColor.green, 2, Qt.PenStyle.SolidLine)
            painter.setPen(pen)
            painter.drawPolyline(QPolygon(self.current_polygon_points))
        elif self.roi_start_point and self.roi_end_point:
            pen = QPen(Qt.GlobalColor.green, 2, Qt.PenStyle.DashLine)
            painter.setPen(pen)
            painter.drawRect(QRect(self.roi_start_point, self.roi_end_point))

    def get_transform_details(self):
        if self.original_pixmap is None: return None, None
        widget_rect = self.contentsRect()
        pixmap_size = self.original_pixmap.size()
        scaled_pixmap = self.original_pixmap.scaled(
            widget_rect.size(),
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation
        )
        base_scaled_size = scaled_pixmap.size()
        offset_x_base = (widget_rect.width() - base_scaled_size.width()) / 2
        offset_y_base = (widget_rect.height() - base_scaled_size.height()) / 2
        final_w = base_scaled_size.width() * self.zoom_factor
        final_h = base_scaled_size.height() * self.zoom_factor
        final_x = offset_x_base + self.pan_offset.x()
        final_y = offset_y_base + self.pan_offset.y()
        return QRectF(final_x, final_y, final_w, final_h), pixmap_size

# ---------------------------- 簡易MLP
class SimpleMLP(nn.Module):
    def __init__(self, in_dim=7, hidden=(128,128), out_dim=5, dropout=0.1):
        super().__init__()
        layers=[]; last=in_dim
        for h in hidden:
            layers += [nn.Linear(last, h), nn.ReLU(), nn.Dropout(dropout)]
            last = h
        layers += [nn.Linear(last, out_dim)]
        self.net = nn.Sequential(*layers)
    def forward(self, x): return self.net(x)

# ---------------------------- 解析ワーカー
class AnalysisWorker(QObject):
    progress = pyqtSignal(int, int)         # (done, total)
    finished = pyqtSignal(object, object, object)  # frames(list[np.ndarray]), masks(dict), df(pd.DataFrame)
    log_message = pyqtSignal(str)
    new_frame = pyqtSignal(object)

    # 追加促進の定数（UIパラメータは設けない＝係数は削除）
    AREA_SIM_TOL = 0.25        # 面積「ほぼ一緒」（±25%）
    TOUCH_DILATE_ITER = 1      # 輪郭接触の膨張回数
    NEAR_RADIUS_SCALE = 1.2    # 近接判定半径（直径×1.2）

    def __init__(self, params):
        super().__init__()
        self.params = params
        self.is_running = True

        # 分類器
        self.classifier = None
        self.classifier_type = None
        self.classifier_classes = None
        self.classifier_in_dim = None

        # 追跡
        self.TRACK_ALPHA_DIST = 1.0
        self.TRACK_BETA_IOU  = 2.0
        self.TRACK_IOU_MIN   = 0.10
        self.DILATE_KERNEL   = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3,3))

        # ログ・キャッシュ
        self.LOG_EVERY = 20
        self._frame_bbox_cache = {}

    def stop(self): self.is_running = False

    # ---------- ROIユーティリティ ----------
    def _roi_from_bbox_vals(self, masks, lbl, y1, x1, y2, x2, cache, *, dilate=False):
        key = (int(lbl), 1 if dilate else 0)
        if cache is not None and key in cache:
            return cache[key]
        y1 = int(y1); x1 = int(x1); y2 = int(y2); x2 = int(x2); lbl = int(lbl)
        sub = (masks[y1:y2, x1:x2] == lbl).astype(np.uint8)
        if dilate:
            sub = cv2.dilate(sub, self.DILATE_KERNEL, iterations=1)
        data = (x1, y1, x2, y2, sub, int(sub.sum()))
        if cache is not None:
            cache[key] = data
        return data

    def _roi_prev(self, prev_masks, lbl, bbox_hint, cache, *, dilate=True):
        if bbox_hint is None:
            ys, xs = np.where(prev_masks == int(lbl))
            if ys.size == 0: return None
            y1, y2 = int(ys.min()), int(ys.max()+1)
            x1, x2 = int(xs.min()), int(xs.max()+1)
        else:
            y1, x1, y2, x2 = map(int, bbox_hint)
        return self._roi_from_bbox_vals(prev_masks, lbl, y1, x1, y2, x2, cache, dilate=dilate)

    @staticmethod
    def _iou_roi(a, b):
        if a is None or b is None: return 0.0
        ax1, ay1, ax2, ay2, am, asum = a
        bx1, by1, bx2, by2, bm, bsum = b
        ix1 = max(ax1, bx1);  iy1 = max(ay1, by1)
        ix2 = min(ax2, bx2);  iy2 = min(ay2, by2)
        if ix1 >= ix2 or iy1 >= iy2: return 0.0
        a_x1 = ix1 - ax1; a_y1 = iy1 - ay1; a_x2 = a_x1 + (ix2 - ix1); a_y2 = a_y1 + (iy2 - iy1)
        b_x1 = ix1 - bx1; b_y1 = iy1 - by1; b_x2 = b_x1 + (ix2 - ix1); b_y2 = b_y1 + (iy2 - iy1)
        a_sub = am[a_y1:a_y2, a_x1:a_x2]
        b_sub = bm[b_y1:b_y2, b_x1:b_x2]
        inter = int(np.count_nonzero(a_sub & b_sub))
        union = int(asum + bsum - inter)
        return float(inter) / float(union) if union > 0 else 0.0

    # ---------- 分類器ロード ----------
    def load_classifier_if_needed(self):
        # チェックOFFなら絶対に使わない
        if not self.params.get('use_trained_classifier', False):
            self.log_message.emit("分類器は使用しません（学習済み分類器チェックOFF）。")
            self.classifier = None; self.classifier_type = None; return

        cpath = self.params.get('classifier_path', '')
        if not cpath or not os.path.exists(cpath):
            self.log_message.emit("分類器ファイル未設定/未検出：ルールベースへフォールバックします。")
            self.params['enable_auto_classify'] = True
            self.classifier = None; self.classifier_type = None; return

        force_gpu = bool(self.params.get('force_gpu', False))
        ext = os.path.splitext(cpath)[1].lower()

        if ext == ".joblib":
            try:
                clsf = joblib.load(cpath)
                if isinstance(clsf, RandomForestClassifier):
                    self.classifier = clsf
                    self.classifier_type = "rf"
                    self.classifier_in_dim = getattr(clsf, 'n_features_in_', 7)
                    self.log_message.emit(f"RF分類器を読み込み: {cpath}")
                else:
                    raise TypeError("joblibファイルは RandomForestClassifier ではありません")
            except Exception as e:
                self.log_message.emit(f"RF分類器読み込み失敗: {e} => ルールベース")
                self.params['enable_auto_classify'] = True
                self.classifier = None; self.classifier_type = None

        elif ext in (".pt", ".pkl"):
            try:
                device = "cuda" if (force_gpu and torch.cuda.is_available()) else ("cuda" if torch.cuda.is_available() else "cpu")
                state = torch.load(cpath, map_location=device)
                if isinstance(state, dict) and "model" in state and "classes" in state:
                    in_dim = int(state.get("in_dim", 7))
                    model = SimpleMLP(in_dim=in_dim, hidden=tuple(state.get("hidden", (128,128))), out_dim=len(state["classes"]))
                    model.load_state_dict(state["model"])
                    model.to(device); model.eval()
                    self.classifier = (model, device)
                    self.classifier_type = "mlp"
                    self.classifier_classes = state["classes"]
                    self.classifier_in_dim = in_dim
                    self.log_message.emit(f"MLP分類器を読み込み: {cpath}（device={device}）")
                else:
                    raise KeyError("保存ファイルに 'model' 'classes' がありません")
            except Exception as e:
                self.log_message.emit(f"MLP分類器読み込み失敗: {e} => ルールベース")
                self.params['enable_auto_classify'] = True
                self.classifier = None; self.classifier_type = None
        else:
            self.log_message.emit("未対応の分類器拡張子 => ルールベース")
            self.params['enable_auto_classify'] = True
            self.classifier = None; self.classifier_type = None

    # ---------- 形状ゲート ----------
    @staticmethod
    def _area_window_ok(area, amin, amax):
        if amax <= 0 or amax < amin: return area >= amin
        return (area >= amin) and (area <= amax)
    def _dead_area_ok(self, area: float) -> bool:
        p = self.params
        return self._area_window_ok(area, p.get('dead_min_area', 5), p.get('dead_max_area', 0))
    def _seed_allowed_by_shape(self, props) -> bool:
        p = self.params
        area = float(props['area'])
        if not self._area_window_ok(area, p['area_seed_min'], p['area_seed_max']): return False
        if not bool(p.get('use_circularity', True)): return True
        circ = float(props.get('circularity', 0.0))
        return circ >= float(p.get('seed_circ_min', 0.85))
    def _fix_allowed_by_shape(self, props) -> bool:
        p = self.params
        area = float(props['area'])
        if not self._area_window_ok(area, p.get('fix_min_area', 30), p.get('fix_max_area', 0)): return False
        if bool(p.get('use_circularity', True)):
            circ = float(props.get('circularity', 0.0))
            if not (circ <= float(p.get('fix_circ_max', 0.85))): return False
        if bool(p.get('use_fix_ar', True)):
            ar = float(props.get('aspect_ratio', 1.0))
            if not (ar >= float(p.get('fix_ar_min', 1.5))): return False
        return True
    def _dead_allowed_by_shape(self, props) -> bool:
        p = self.params
        if bool(p.get('use_circularity', True)):
            if float(props.get('circularity', 0.0)) < float(p.get('dead_circ_min', 0.85)): return False
        if float(props.get('solidity', 1.0)) < float(p.get('dead_solidity_min', 0.90)): return False
        if not self._dead_area_ok(float(props.get('area', 0.0))): return False
        return True

    # ---------- 追加：fix→dead 促進の「凝集」判定 ----------
    def _should_promote_fix_to_dead_by_aggregation(self, current_df, idx, masks):
        """
追加要素（任意の促進）：円形（dead形状OK）で、
- 近接（中心間距離が直径×NEAR_RADIUS_SCALE 未満）、
- 輪郭が接触（膨張1px後の交差あり）、
- 周囲に面積が「ほぼ一緒」（±AREA_SIM_TOL）なセル群（fix/dead）が複数、
の兆候があれば dead 促進。
        """
        row = current_df.loc[idx]
        if not self._dead_allowed_by_shape(row):
            return False

        diam = max(1.0, float(self.params.get('cell_diameter', 30)))
        near_r = diam * self.NEAR_RADIUS_SCALE

        c0 = np.array([row['centroid-0'], row['centroid-1']], dtype=float)
        area0 = float(row['area'])
        lbl0 = int(row['label'])

        neigh_idx = current_df[(current_df.index != idx) &
                               (current_df['category'].isin(['fix','dead']))].index.tolist()
        if not neigh_idx:
            return False

        centers = current_df.loc[neigh_idx, ['centroid-0','centroid-1']].values.astype(float)
        dists = np.linalg.norm(centers - c0[None,:], axis=1)
        near_mask = dists < near_r
        if not np.any(near_mask):
            return False

        near_indices = [neigh_idx[i] for i,ok in enumerate(near_mask) if ok]
        areas = current_df.loc[near_indices, 'area'].values.astype(float)
        area_sim_mask = (areas >= area0*(1.0 - self.AREA_SIM_TOL)) & (areas <= area0*(1.0 + self.AREA_SIM_TOL))
        sim_indices = [near_indices[i] for i,ok in enumerate(area_sim_mask) if ok]

        mk = masks
        touch_count = 0
        m0 = (mk == lbl0).astype(np.uint8)
        m0 = cv2.dilate(m0, self.DILATE_KERNEL, iterations=self.TOUCH_DILATE_ITER)
        for j in sim_indices:
            lblj = int(current_df.loc[j,'label'])
            mj = (mk == lblj).astype(np.uint8)
            inter = (m0 & mj)
            if inter.any():
                touch_count += 1
        return touch_count >= 1

    # ---------- Fix維持フレーム：ヘルパ ----------
    def _in_fix_hold(self, track: dict, frame_count: int) -> bool:
        """Fix維持フレーム数の保護判定（前フレームカテゴリに依存しない）"""
        fh = int(self.params.get('fix_hold_frames', 0))
        start = track.get('fix_start_frame')
        return fh > 0 and (start is not None) and ((frame_count - start) < fh)

    # ---------- 実行 ----------
    def run(self):
        try:
            p = self.params
            self.log_message.emit("モデルを初期化しています...")

            # dead面積ログ整形
            if p['dead_max_area'] <= 0:
                dead_area_desc = f"area ≥ {p['dead_min_area']}"
            else:
                dead_area_desc = f"{p['dead_min_area']} ≤ area ≤ {p['dead_max_area']}"
            self.log_message.emit(
                "形状/面積ゲート: "
                f"seed: circ ≥ {p.get('seed_circ_min',0.85):.2f} & {p['area_seed_min']} ≤ area ≤ {p['area_seed_max']} / "
                f"fix: circ ≤ {p.get('fix_circ_max',0.85):.2f} & AR ≥ {p.get('fix_ar_min',1.5):.2f} & area ≥ {p.get('fix_min_area',30)} / "
                f"dead: circ ≥ {p.get('dead_circ_min',0.85):.2f} & sol ≥ {p.get('dead_solidity_min',0.9):.2f} & {dead_area_desc}"
            )
            self.log_message.emit("生物学ルール（厳格）: 初期は seed 固定 / seed→fix / fix→dead / seed→dead は禁止（fixへクランプ）")
            self.log_message.emit(f"Fix維持フレーム数: {p.get('fix_hold_frames',0)}（0で無効）")
            self.log_message.emit(
                "dead動態判定: 静止フレーム閾値 = "
                f"{p.get('dead_static_frames',3)}（距離しきい値: Min={p.get('dead_min_dist',0)}px / "
                f"Max={p.get('dead_max_dist',0)}px / 旧={p.get('dead_static_dist_max',2)}px）"
            )
            self.log_message.emit(
                "Dead比率ヒント(初期): "
                f"{'ON' if p.get('dead_ratio_override', True) else 'OFF'}（閾値 {p.get('dead_ratio_threshold',0.3)*100:.1f}%） "
                "※dead形状成立時のみ初期deadを許可"
            )

            seg_model_path = p.get('seg_model_path', None)
            if seg_model_path and not is_segmentation_weight(seg_model_path):
                self.log_message.emit(f"警告: セグモデルとして不適切なファイル検出 => 'modelsam' を使用: {seg_model_path}")
                seg_model_path = None

            force_gpu = bool(p.get('force_gpu', False))
            if force_gpu and not torch.cuda.is_available():
                self.log_message.emit("警告: GPU強制指定だが CUDA 未検出。CPUで継続。")

            self.log_message.emit(f"使用するモデル: {seg_model_path if seg_model_path else 'modelsam'}")
            if seg_model_path is not None and not os.path.exists(seg_model_path):
                raise FileNotFoundError(f"モデルファイルが見つかりません: {seg_model_path}")

            # Cellpose 初期化
            try:
                model = CellposeModel(gpu=True if (force_gpu or torch.cuda.is_available()) else False,
                                      pretrained_model=seg_model_path if seg_model_path else 'modelsam')
                if (force_gpu or torch.cuda.is_available()):
                    try: self.log_message.emit(f"Cellpose 推論デバイス: GPU ({torch.cuda.get_device_name(0)})")
                    except Exception: self.log_message.emit("Cellpose 推論デバイス: GPU")
                else:
                    self.log_message.emit("Cellpose 推論デバイス: CPU")
            except Exception as e:
                self.log_message.emit(f"GPU初期化失敗のためCPUで再試行: {e}")
                model = CellposeModel(gpu=False, pretrained_model=seg_model_path if seg_model_path else 'modelsam')
                self.log_message.emit("Cellpose 推論デバイス: CPU")

            # 分類器ロード
            self.load_classifier_if_needed()

            # Video
            cap = cv2.VideoCapture(p['video_path'], cv2.CAP_FFMPEG)
            if not cap.isOpened():
                cap = cv2.VideoCapture(p['video_path'])
            if not cap.isOpened():
                self.log_message.emit(f"エラー: 動画を開けません: {p['video_path']}")
                self.finished.emit([], {}, pd.DataFrame()); return

            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
            if total_frames <= 0:
                self.log_message.emit("警告: 総フレーム数を取得できません。進捗表示が不正確の可能性。")

            done_frames = 0
            all_frames, all_masks = [], {}
            active_tracks, next_track_id = [], 0

            DET_COLS = ['frame','label','area','centroid-0','centroid-1',
                        'major_axis_length','minor_axis_length','perimeter',
                        'solidity','aspect_ratio','circularity',
                        'bbox-0','bbox-1','bbox-2','bbox-3',
                        'int_mean','int_std','int_iqr','bright_core',
                        'category','track_id','movement_dist']

            per_frame_dfs = []
            past_counts = {'seed': 0, 'fix': 0, 'dead': 0}

            diameter = p['cell_diameter']
            max_link = p['max_link_dist']
            max_skip = p['max_skip_frames']

            cp_cellprob = p.get('cp_cellprob', 0.0)
            cp_flowth   = p.get('cp_flow_threshold', 0.4)
            cp_minsize  = p.get('cp_min_size', 0)

            fix_hold_frames = int(p.get('fix_hold_frames', 0))

            for frame_count in range(total_frames):
                if not self.is_running: break
                ret, frame = cap.read()
                if not ret:
                    self.log_message.emit(f"フレーム{frame_count}の読み込みに失敗。"); break

                all_frames.append(frame)
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

                # ---- セグメンテーション ----
                t0 = time.time()
                try:
                    try:
                        masks_out = model.eval(
                            gray,
                            diameter=diameter,
                            channels=[0,0],
                            cellprob_threshold=cp_cellprob,
                            flow_threshold=cp_flowth,
                            min_size=cp_minsize if cp_minsize>0 else 0
                        )
                    except TypeError:
                        masks_out = model.eval(gray, diameter=diameter, channels=[0,0])
                    masks = masks_out[0] if isinstance(masks_out, (tuple, list)) else masks_out
                    if masks is None:
                        masks = np.zeros_like(gray, dtype=np.int32)
                except Exception as e:
                    self.log_message.emit(f"[frame {frame_count}] Cellpose eval 失敗: {e}。空マスクで継続。")
                    masks = np.zeros_like(gray, dtype=np.int32)

                all_masks[frame_count] = masks

                # ---- 特徴量抽出 ----
                h, w = frame.shape[:2]
                max_allowed_area = (h * w) / 10.0
                min_allowed_area = 1

                try:
                    props = regionprops_table(
                        masks,
                        properties=('label','area','centroid','bbox',
                                    'major_axis_length','minor_axis_length','perimeter','solidity')
                    )
                except Exception as e:
                    self.log_message.emit(f"[frame {frame_count}] regionprops 失敗: {e}。スキップ。")
                    props = {'label': [], 'area': [], 'centroid-0': [], 'centroid-1': [],
                             'major_axis_length': [], 'minor_axis_length': [], 'perimeter': [], 'solidity': [],
                             'bbox-0': [], 'bbox-1': [], 'bbox-2': [], 'bbox-3': []}

                temp_df = pd.DataFrame(props)
                current = temp_df[(temp_df['area'] > min_allowed_area) & (temp_df['area'] <= max_allowed_area)].copy()

                if not current.empty:
                    current['aspect_ratio'] = np.where(current['minor_axis_length'] > 0,
                                                       current['major_axis_length'] / current['minor_axis_length'], 1.0)
                    current['circularity'] = np.where(current['perimeter'] > 0,
                                                      (4 * np.pi * current['area']) / (current['perimeter'] ** 2), 0.0)

                    # 輝度系
                    current = self._compute_intensity_features(gray, masks, current)

                    # ① 初期カテゴリ（厳格: 原則 seed / Dead比率ヒントONかつdead形状成立時のみ dead）
                    denom_prev = sum(past_counts.values())
                    dead_ratio_prev = (past_counts['dead'] / denom_prev) if denom_prev>0 else 0.0
                    current['category'] = [self._initial_category_strict(r, dead_ratio_prev) for _, r in current.iterrows()]

                    # ② 学習器/ルールによる「推定カテゴリ」（遷移判定に使用）
                    current['predicted'] = [self.classify_object(r) for _, r in current.iterrows()]

                    current['track_id'] = -1
                    current['movement_dist'] = 0.0

                    # ========= 追跡（IoU + 距離） =========
                    prev_cat_map = {t['id']: t.get('last_category') for t in active_tracks}
                    matched_track_indices = set()

                    cur_bbox_map = {int(r['label']): (int(r['bbox-0']), int(r['bbox-1']),
                                                      int(r['bbox-2']), int(r['bbox-3']))
                                    for _, r in current.iterrows()}
                    cur_roi_cache = {}
                    prev_roi_caches_by_frame = {}

                    if active_tracks:
                        detection_centroids = current[['centroid-0', 'centroid-1']].values
                        det_labels = current['label'].values.tolist()

                        T = len(active_tracks); D = len(current)
                        cost_matrix = np.full((T, D), 1e9, dtype=np.float32)

                        for ti, tr in enumerate(active_tracks):
                            prev_frame = tr.get('last_frame', frame_count-1)
                            prev_label = tr.get('last_label', None)
                            if prev_label is None or prev_frame not in all_masks:
                                continue

                            prev_mk = all_masks[prev_frame]
                            prev_bbox_map = self._frame_bbox_cache.get(prev_frame, {})
                            prev_cache = prev_roi_caches_by_frame.setdefault(prev_frame, {})
                            prev_bbox_hint = prev_bbox_map.get(int(prev_label))
                            prev_roi_d = self._roi_prev(prev_mk, int(prev_label), prev_bbox_hint, prev_cache, dilate=True)
                            if prev_roi_d is None:
                                continue

                            old_centroid = tr['centroid'].astype(np.float32)
                            prev_area_for_norm = max(1.0, float(tr.get('last_area', 1.0)))

                            for dj, det_lbl in enumerate(det_labels):
                                new_centroid = detection_centroids[dj].astype(np.float32)
                                dist = float(np.linalg.norm(new_centroid - old_centroid))
                                if dist > max_link * 2.5:
                                    continue

                                bbox = cur_bbox_map.get(int(det_lbl))
                                if bbox is None:
                                    continue
                                cur_roi = self._roi_from_bbox_vals(masks, int(det_lbl), *bbox, cur_roi_cache, dilate=False)
                                iou = self._iou_roi(prev_roi_d, cur_roi)
                                if (iou < self.TRACK_IOU_MIN) and (dist > max_link * 1.5):
                                    continue

                                dist_norm = dist / np.sqrt(prev_area_for_norm)
                                cost = self.TRACK_ALPHA_DIST * dist_norm + self.TRACK_BETA_IOU * (1.0 - iou)
                                cost_matrix[ti, dj] = cost

                        if cost_matrix.size > 0:
                            track_indices, detection_indices = linear_sum_assignment(cost_matrix)
                            for ti, di in zip(track_indices, detection_indices):
                                if cost_matrix[ti, di] >= 1e9:
                                    continue
                                track = active_tracks[ti]
                                detection_idx = current.index[di]
                                old_centroid = track['centroid']
                                new_centroid = current.loc[detection_idx, ['centroid-0','centroid-1']].values
                                distance = float(np.linalg.norm(new_centroid - old_centroid))
                                current.loc[detection_idx, 'movement_dist'] = distance

                                # ← 遷移判定は「推定カテゴリ」を使用（初期 seed は別管理）
                                new_pred = str(current.loc[detection_idx, 'predicted'])
                                last_cat_prev = prev_cat_map.get(track['id'], None)

                                # 不可逆ルールでクランプ
                                enforced = self._enforce_bio_transition(last_cat_prev, new_pred)

                                # このフレームの時点で fix なら打刻（初回のみ）
                                if enforced == 'fix' and track.get('fix_start_frame') is None:
                                    track['fix_start_frame'] = frame_count
                                    self.log_message.emit(f"[track {track['id']}] fix start @ frame {frame_count}")

                                # 通常ルートの dead を Fix維持がブロック
                                if enforced == 'dead' and self._in_fix_hold(track, frame_count):
                                    self.log_message.emit(
                                        f"[track {track['id']}] dead blocked by Fix-hold "
                                        f"({frame_count - track.get('fix_start_frame', frame_count)} < {self.params.get('fix_hold_frames',0)})"
                                    )
                                    enforced = 'fix'

                                # ----- 静止による dead 促進（Fix維持があればブロック）-----
                                if self.params.get('use_movement_dist', True):
                                    dmin = float(self.params.get('dead_min_dist', 0.0))
                                    dmax = float(self.params.get('dead_max_dist', 0.0))
                                    smax = float(self.params.get('dead_static_dist_max', 2.0))
                                    static_thresh = dmin if dmin > 0 else smax
                                    moving_reset = dmax if dmax > 0 else None

                                    if distance <= static_thresh:
                                        track['static_frames'] = track.get('static_frames', 0) + 1
                                    elif moving_reset is not None and distance >= moving_reset:
                                        track['static_frames'] = 0
                                    else:
                                        track['static_frames'] = 0

                                    if track['static_frames'] >= int(self.params.get('dead_static_frames',3)):
                                        circ_now = float(current.loc[detection_idx, 'circularity'])
                                        sol_now  = float(current.loc[detection_idx, 'solidity'])
                                        area_now = float(current.loc[detection_idx, 'area'])
                                        if (circ_now >= self.params.get('dead_circ_min',0.85) and
                                            sol_now  >= self.params.get('dead_solidity_min',0.9) and
                                            self._dead_area_ok(area_now)):
                                            if self._in_fix_hold(track, frame_count):
                                                self.log_message.emit(f"[track {track['id']}] STATIC promotion blocked by Fix-hold")
                                            else:
                                                enforced = 'dead'

                                # ----- 凝集（近接＋接触＋面積類似）による dead 促進 -----
                                if enforced != 'dead':
                                    if self._should_promote_fix_to_dead_by_aggregation(current, detection_idx, masks):
                                        if self._in_fix_hold(track, frame_count):
                                            self.log_message.emit(f"[track {track['id']}] AGGREGATION promotion blocked by Fix-hold")
                                        else:
                                            enforced = 'dead'

                                # 最終カテゴリを反映
                                track['last_category'] = enforced
                                current.loc[detection_idx, 'category'] = enforced
                                current.loc[detection_idx, 'track_id'] = track['id']
                                track['centroid'] = new_centroid
                                track['frames_since_seen'] = 0
                                track['last_frame'] = frame_count
                                track['last_label'] = int(current.loc[detection_idx, 'label'])
                                track['last_area'] = float(current.loc[detection_idx, 'area'])
                                matched_track_indices.add(ti)

                    # 未マッチのトラックの寿命
                    for i, track in enumerate(active_tracks):
                        if i not in matched_track_indices:
                            track['frames_since_seen'] = track.get('frames_since_seen', 0) + 1
                    active_tracks = [t for t in active_tracks if t.get('frames_since_seen', 0) <= max_skip]

                    # ========= ROI 救済リンク（カテゴリは維持。seedを強制deadにしない） =========
                    unmatched_track_idx = [i for i in range(len(active_tracks)) if i not in matched_track_indices]
                    unmatched_det_idx = current[current['track_id'] == -1].index.tolist()
                    if unmatched_track_idx and unmatched_det_idx:
                        tr_cent = np.array([active_tracks[i]['centroid'] for i in unmatched_track_idx], dtype=float)
                        det_cent = current.loc[unmatched_det_idx, ['centroid-0','centroid-1']].values
                        cost = cdist(tr_cent, det_cent)
                        rescue_max = max_link * 2.0  # 固定係数
                        cost[cost > rescue_max] = 1e9

                        cur_roi_cache = {}
                        cur_bbox_map = {int(r['label']): (int(r['bbox-0']), int(r['bbox-1']), int(r['bbox-2']), int(r['bbox-3']))
                                        for _, r in current.iterrows()}
                        prev_roi_caches_by_frame = {}

                        from scipy.optimize import linear_sum_assignment as lsa2
                        ti_list, dj_list = lsa2(cost)
                        for k in range(len(ti_list)):
                            kti = ti_list[k]; kdj = dj_list[k]
                            if cost[kti, kdj] >= 1e9: continue
                            track_idx = unmatched_track_idx[kti]
                            tr = active_tracks[track_idx]
                            det_idx = unmatched_det_idx[kdj]
                            new_centroid = det_cent[kdj]
                            old_centroid = tr['centroid']
                            distance = float(np.linalg.norm(new_centroid - old_centroid))

                            # リンク時はカテゴリを track に揃える
                            keep_cat = tr['last_category'] if tr.get('last_category') in ('seed','fix','dead','debris','others') else 'seed'
                            current.loc[det_idx, 'movement_dist'] = distance
                            current.loc[det_idx, 'track_id'] = tr['id']
                            current.loc[det_idx, 'category'] = keep_cat
                            tr['centroid'] = new_centroid
                            tr['frames_since_seen'] = 0
                            tr['last_frame'] = frame_count
                            tr['last_label'] = int(current.loc[det_idx, 'label'])
                            tr['last_area'] = float(current.loc[det_idx, 'area'])

                            # fix の場合、開始フレームが無ければここで刻む（レスキュー経路でも保護が効く）
                            if keep_cat == 'fix' and tr.get('fix_start_frame') is None:
                                tr['fix_start_frame'] = frame_count
                            matched_track_indices.add(track_idx)

                    # ========= 新規トラック作成（初期 seed / 条件により dead） =========
                    denom_prev = sum(past_counts.values())
                    dead_ratio_prev = (past_counts['dead'] / denom_prev) if denom_prev > 0 else 0.0
                    new_det = current[current['track_id'] == -1]
                    for _, det in new_det.iterrows():
                        init_cat = self._initial_category_strict(det, dead_ratio_prev)
                        new_track = {
                            'id': next_track_id,
                            'centroid': np.array([det['centroid-0'], det['centroid-1']], dtype=float),
                            'frames_since_seen': 0,
                            'last_category': init_cat,
                            'static_frames': 0,
                            'last_frame': frame_count,
                            'last_label': int(det['label']),
                            'last_area': float(det['area'])
                        }
                        if init_cat == 'fix':
                            new_track['fix_start_frame'] = frame_count
                        active_tracks.append(new_track)
                        current.loc[det.name, 'track_id'] = next_track_id
                        current.loc[det.name, 'category'] = init_cat
                        next_track_id += 1

                    # bboxキャッシュ
                    self._frame_bbox_cache[frame_count] = {int(r['label']): (int(r['bbox-0']), int(r['bbox-1']),
                                                                             int(r['bbox-2']), int(r['bbox-3']))
                                                           for _, r in current.iterrows()}

                    # 描画/蓄積
                    current['frame'] = frame_count
                    current = current.reindex(columns=DET_COLS, fill_value=np.nan)
                    annotated = self.draw_annotations(frame, masks, current, frame_count)
                    self.new_frame.emit(annotated)
                    per_frame_dfs.append(current)

                    vc = current['category'].value_counts()
                    past_counts['seed'] += int(vc.get('seed', 0))
                    past_counts['fix']  += int(vc.get('fix', 0))
                    past_counts['dead'] += int(vc.get('dead', 0))

                else:
                    self.new_frame.emit(frame.copy())

                done_frames += 1
                self.progress.emit(done_frames, total_frames)

                if (frame_count % self.LOG_EVERY == 0) or (frame_count == total_frames - 1):
                    dt = time.time() - t0
                    ncur = 0 if 'current' not in locals() else len(current)
                    self.log_message.emit(f"frame {frame_count+1}/{total_frames} 処理完了 ({dt:.2f}s), 検出 {ncur}")

            cap.release()
            all_detections_df = pd.concat(per_frame_dfs, ignore_index=True) if per_frame_dfs else pd.DataFrame(columns=DET_COLS)
            if 'frame' not in all_detections_df.columns:
                all_detections_df['frame'] = -1
            self.finished.emit(all_frames, all_masks, all_detections_df)

        except Exception as e:
            self.log_message.emit(f"解析エラー: {e}")
            self.finished.emit([], {}, pd.DataFrame())

    # --- 初期カテゴリ（厳格）---
    def _initial_category_strict(self, props_row, dead_ratio_prev_frame):
        """原則 seed。dead比率ヒントON かつ dead形状が成立のときだけ dead で開始"""
        p = self.params
        if p.get('dead_ratio_override', True):
            if dead_ratio_prev_frame >= float(p.get('dead_ratio_threshold', 0.30)):
                if self._dead_allowed_by_shape(props_row):
                    return 'dead'
        return 'seed'  # fix開始や seed→dead 直通は許可しない

    # --- 生物学的遷移（seed->deadは禁止／fixへクランプ）---
    @staticmethod
    def _enforce_bio_transition(last_cat: str, new_cat: str) -> str:
        if last_cat is None:
            return 'seed'     # 初回：seed固定
        if last_cat == 'dead':
            return 'dead'
        if last_cat == 'seed':
            if new_cat == 'dead': return 'fix'   # 直通禁止 → fix へクランプ
            if new_cat == 'fix':  return 'fix'
            return 'seed'
        if last_cat == 'fix':
            if new_cat == 'dead': return 'dead'
            return 'fix'
        return new_cat

    # ---- 輝度特徴 ----
    def _compute_intensity_features(self, gray, masks, current_df):
        int_mean, int_std, int_iqr, bright_core = [], [], [], []
        for _, row in current_df.iterrows():
            lbl = int(row['label']); region = (masks == lbl); vals = gray[region]
            if vals.size == 0:
                int_mean.append(0.0); int_std.append(0.0); int_iqr.append(0.0); bright_core.append(0.0); continue
            vmean = float(vals.mean()); vstd = float(vals.std())
            q25, q50, q75 = np.percentile(vals, [25, 50, 75]); iqr = float(q75 - q25)
            k = max(1, int(0.1 * vals.size)); topk_mean = float(np.sort(vals, axis=None)[-k:].mean())
            bcore = float(topk_mean - q50)
            int_mean.append(vmean); int_std.append(vstd); int_iqr.append(iqr); bright_core.append(bcore)
        current_df['int_mean'] = int_mean; current_df['int_std'] = int_std
        current_df['int_iqr'] = int_iqr; current_df['bright_core'] = bright_core
        return current_df

    # ---- 分類（形状優先の最終ゲート）----
    def classify_object(self, props):
        # 学習済み分類器
        if self.classifier is not None:
            features_full = np.array([[float(props['area']),
                                       float(props['major_axis_length']),
                                       float(props['minor_axis_length']),
                                       float(props['perimeter']),
                                       float(props['aspect_ratio']),
                                       float(props['circularity']),
                                       float(props.get('solidity', 1.0))]], dtype=np.float32)
            try:
                if self.classifier_type == "rf":
                    n = int(getattr(self.classifier, 'n_features_in_', features_full.shape[1]))
                    pred = str(self.classifier.predict(features_full[:, :n])[0])
                    return pred
                elif self.classifier_type == "mlp":
                    model, device = self.classifier
                    with torch.no_grad():
                        in_dim = int(self.classifier_in_dim or features_full.shape[1])
                        x = torch.from_numpy(features_full[:, :in_dim]).to(device)
                        logits = model(x)
                        idx = int(torch.argmax(logits, dim=1).item())
                        if self.classifier_classes and 0 <= idx < len(self.classifier_classes):
                            return self.classifier_classes[idx]
                        return 'others'
            except Exception:
                pass

        # ルールベース（形状優先）
        p = self.params
        if not p.get('enable_auto_classify', True):
            return 'others'

        if self._dead_allowed_by_shape(props): return 'dead'
        if self._seed_allowed_by_shape(props): return 'seed'

        # debris 先判定
        area = float(props['area'])
        maj  = float(props['major_axis_length'])
        if area >= p['area_debris_min'] and maj >= p['debris_major_axis_min']:
            return 'debris'

        # fix（不定形＋面積／輝度補助）
        fix_vote = False
        if p.get('use_fix_intensity', True):
            int_mean = float(props.get('int_mean', 0.0))
            int_std  = float(props.get('int_std', 0.0))
            bright_core = float(props.get('bright_core', 0.0))
            contrast_ratio = (int_std / (int_mean + 1e-6)) if int_mean > 0 else 0.0
            if (contrast_ratio >= p.get('fix_contrast_min', 0.2)) or (bright_core >= p.get('fix_brightcore_min', 20)):
                fix_vote = True

        circ = float(props['circularity'])
        ar   = float(props['aspect_ratio'])
        circ_ok_fix = (not p.get('use_circularity', True)) or (circ <= p.get('fix_circ_max',0.85))
        ar_ok_fix   = (not p.get('use_fix_ar', True)) or (ar >= p.get('fix_ar_min',1.5))
        area_ok_fix = self._area_window_ok(area, p.get('fix_min_area',30), p.get('fix_max_area',0))
        if ((p.get('use_fix_ar', True) and ar_ok_fix) or fix_vote) and area_ok_fix and circ_ok_fix:
            return 'fix'

        return 'others'

    # ---- 描画（オーバーレイ用も細線・ラベル無し）----
    def draw_annotations(self, frame, masks, df_for_this_frame, frame_idx):
        annotated = frame.copy()
        if 'frame' not in df_for_this_frame.columns: return annotated
        detections = df_for_this_frame[df_for_this_frame['frame'] == frame_idx] \
            if df_for_this_frame['frame'].nunique() > 1 else df_for_this_frame
        if detections.empty: return annotated
        unique_labels = set(np.unique(masks))
        for _, det in detections.iterrows():
            if 'label' not in det or det['label'] not in unique_labels: continue
            rgb = self.params['colors'].get(det['category'], (255, 255, 255))
            bgr = (rgb[2], rgb[1], rgb[0])
            contours, _ = cv2.findContours((masks == det['label']).astype(np.uint8),
                                           cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if contours:
                cv2.drawContours(annotated, contours, -1, bgr, 1)  # 細線
        return annotated

# ============================================================
# Part 2 / 4  再学習ワーカー・エクスポート・GPU対応RF/MLP
# ============================================================

class SummaryExportWorker(QObject):
    log_message = pyqtSignal(str)
    finished = pyqtSignal(str)
    progress = pyqtSignal(int, int)

    def __init__(self, frames, df, output_path, crop_size=64):
        super().__init__()
        self.all_frames = frames
        self.df = df if df is not None else pd.DataFrame()
        self.output_path = output_path
        self.crop_size = int(crop_size)

    def run(self):
        try:
            if self.df.empty or 'track_id' not in self.df.columns:
                self.log_message.emit("エクスポートする追跡データがありません。")
                self.finished.emit("")
                return
            track_ids = [int(t) for t in sorted(self.df['track_id'].dropna().unique().tolist())]
            if not track_ids:
                self.log_message.emit("追跡IDが見つかりません。")
                self.finished.emit("")
                return
            self.log_message.emit(f"{len(track_ids)}個の細胞サマリーを生成します...")

            # 各トラックの長さの最大でストリップ幅を合わせる
            frames_per_track = [len(self.df[self.df['track_id'] == tid]) for tid in track_ids]
            max_len = max(frames_per_track) if frames_per_track else 1

            strips = []
            Hc, Wc = self.crop_size, self.crop_size
            for i, tid in enumerate(track_ids):
                track = self.df[self.df['track_id'] == tid].sort_values('frame')
                strip = np.zeros((Hc, Wc * max_len, 3), dtype=np.uint8)
                for j, (_, cell) in enumerate(track.iterrows()):
                    frame_idx = int(cell['frame'])
                    if not (0 <= frame_idx < len(self.all_frames)):
                        continue
                    fr = self.all_frames[frame_idx]
                    h, w, _ = fr.shape
                    cy = int(cell.get('centroid-0', h//2))
                    cx = int(cell.get('centroid-1', w//2))
                    y1 = max(0, cy - Hc // 2); y2 = min(h, y1 + Hc)
                    x1 = max(0, cx - Wc // 2); x2 = min(w, x1 + Wc)
                    crop = fr[y1:y2, x1:x2]
                    ch, cw = crop.shape[:2]
                    px = j * Wc
                    strip[0:ch, px:px + cw] = crop
                strips.append(strip)
                self.progress.emit(i + 1, len(track_ids))

            if not strips:
                self.log_message.emit("サマリーに貼る画像が生成できませんでした。")
                self.finished.emit("")
                return

            summary = cv2.vconcat(strips)
            ok = cv2.imwrite(self.output_path, summary)
            if not ok:
                self.log_message.emit(f"サマリー画像の保存に失敗: {self.output_path}")
                self.finished.emit("")
                return
            self.log_message.emit(f"サマリー画像を保存: {self.output_path}")
            self.finished.emit(self.output_path)
        except Exception as e:
            self.log_message.emit(f"サマリー生成エラー: {e}")
            self.finished.emit("")


class OverlayVideoExportWorker(QObject):
    log_message = pyqtSignal(str)
    finished = pyqtSignal(str)
    progress = pyqtSignal(int, int)

    def __init__(self, frames, masks, df, colors, output_path, fps=10):
        super().__init__()
        self.frames = frames or []
        self.masks = masks or {}
        self.df = df if df is not None else pd.DataFrame()
        self.colors = colors or {}
        self.output_path = output_path
        self.fps = int(max(1, fps))

    def run(self):
        try:
            if not self.frames:
                self.log_message.emit("動画エクスポート: フレームがありません。")
                self.finished.emit("")
                return
            h, w = self.frames[0].shape[:2]
            fourcc = cv2.VideoWriter_fourcc(*('mp4v' if self.output_path.lower().endswith('.mp4') else 'XVID'))
            writer = cv2.VideoWriter(self.output_path, fourcc, self.fps, (w, h))
            total = len(self.frames)
            for i in range(total):
                fr = self.frames[i]
                annotated = fr.copy()
                mk = self.masks.get(i, None)
                if mk is not None and not self.df.empty and 'frame' in self.df.columns:
                    det = self.df[self.df['frame'] == i]
                    if not det.empty:
                        uniq = set(np.unique(mk))
                        for _, row in det.iterrows():
                            if 'label' in row and row['label'] in uniq:
                                rgb = self.colors.get(row['category'], (255, 255, 255))
                                bgr = (rgb[2], rgb[1], rgb[0])
                                contours, _ = cv2.findContours((mk == row['label']).astype(np.uint8),
                                                               cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                                if contours:
                                    cv2.drawContours(annotated, contours, -1, bgr, 1)  # 細線、テキスト無し
                writer.write(annotated)
                self.progress.emit(i + 1, total)
            writer.release()
            self.log_message.emit(f"オーバーレイ動画を保存: {self.output_path}")
            self.finished.emit(self.output_path)
        except Exception as e:
            self.log_message.emit(f"動画エクスポート中エラー: {e}")
            self.finished.emit("")


class MetricsExportWorker(QObject):
    log_message = pyqtSignal(str)
    finished = pyqtSignal(str)
    new_data = pyqtSignal(object, object)  # counts_df, areas_df（UIで即時表示したい場合）

    def __init__(self, df, output_dir, categories):
        super().__init__()
        self.df = df if df is not None else pd.DataFrame()
        self.output_dir = output_dir
        self.categories = categories or ['seed', 'fix', 'dead', 'debris', 'others']

    def run(self):
        try:
            if self.df.empty or 'frame' not in self.df.columns or 'category' not in self.df.columns:
                self.log_message.emit("メトリクス出力: 必要なデータがありません。")
                self.finished.emit("")
                return
            os.makedirs(self.output_dir, exist_ok=True)
            counts = (self.df.groupby(['frame', 'category'])
                      .size()
                      .unstack(fill_value=0)
                      .reindex(columns=self.categories, fill_value=0))
            counts_path = os.path.join(self.output_dir, "counts_by_frame.csv")
            counts.to_csv(counts_path)

            if 'area' in self.df.columns:
                areas = (self.df.groupby(['frame', 'category'])['area']
                         .sum()
                         .unstack(fill_value=0)
                         .reindex(columns=self.categories, fill_value=0))
                areas_path = os.path.join(self.output_dir, "area_by_frame.csv")
                areas.to_csv(areas_path)
            else:
                areas = pd.DataFrame(index=counts.index, columns=self.categories, data=0.0)
                areas_path = ""

            # 図の保存（UI側には new_data も通知）
            try:
                # counts
                if not counts.empty:
                    plt.figure(figsize=(10, 4))
                    for c in self.categories:
                        if c in counts.columns:
                            plt.plot(counts.index, counts[c], label=c)
                    plt.xlabel("frame"); plt.ylabel("count"); plt.legend(); plt.tight_layout()
                    plt.savefig(os.path.join(self.output_dir, "counts_by_frame.png"), dpi=150)
                    plt.close()

                # areas
                if not areas.empty:
                    plt.figure(figsize=(10, 4))
                    for c in self.categories:
                        if c in areas.columns:
                            plt.plot(areas.index, areas[c], label=c)
                    plt.xlabel("frame"); plt.ylabel("total area"); plt.legend(); plt.tight_layout()
                    plt.savefig(os.path.join(self.output_dir, "area_by_frame.png"), dpi=150)
                    plt.close()
            except Exception as e:
                self.log_message.emit(f"メトリクス図の保存エラー: {e}")

            self.new_data.emit(counts, areas)
            msg = f"メトリクスCSV: {counts_path}" + (f", {areas_path}" if areas_path else "")
            self.log_message.emit(msg)
            self.finished.emit(self.output_dir)
        except Exception as e:
            self.log_message.emit(f"メトリクス出力エラー: {e}")
            self.finished.emit("")


class LoopLearningWorker(QObject):
    """
セグメント（Cellpose CLI）と分類器（RF/MLP）を反復学習するワーカー。
- Cellpose: GPU ありなら --use_gpu を付与
- RF: scikit-learn（CPU）
- MLP: PyTorch（GPU/MPS/CPU：自動選択 or force_gpu）
    """
    log_message = pyqtSignal(str)
    finished = pyqtSignal(str, str)  # (seg_model_path, classifier_path)

    def __init__(self, base_pretrained, train_tmp_models_dir, csv_path,
                 want_mlp, mlp_params, seg_loops=1, clf_loops=1, run_dir=None,
                 video_name="dataset", allowed_frames=None, apply_bio_rules_on_training=True,
                 use_circularity=True, seed_circ_min=0.85, fix_circ_max=0.85, dead_circ_min=0.85,
                 use_fix_ar=True, fix_ar_min=1.5, fix_min_area=30, fix_max_area=0,
                 dead_min_area=5, dead_max_area=0, area_seed_min=10, area_seed_max=120,
                 dead_solidity_min=0.90, force_gpu=False):
        super().__init__()
        self.base_pretrained = base_pretrained
        self.csv_path = csv_path
        self.train_tmp_models_dir = train_tmp_models_dir
        self.want_mlp = bool(want_mlp)
        self.mlp_params = mlp_params or {"max_epochs": 20000, "patience": 1500, "batch_size": 512, "lr": 1e-3, "wd": 1e-4}
        self.seg_loops = max(1, int(seg_loops))
        self.clf_loops = max(1, int(clf_loops))
        self.video_name = video_name
        self.allowed_frames = set(allowed_frames) if allowed_frames else None
        self.apply_bio_rules_on_training = bool(apply_bio_rules_on_training)

        self.use_cir = bool(use_circularity)
        self.seed_circ_min = float(seed_circ_min)
        self.fix_circ_max = float(fix_circ_max)
        self.dead_circ_min = float(dead_circ_min)
        self.use_fix_ar = bool(use_fix_ar)
        self.fix_ar_min = float(fix_ar_min)
        self.fix_min_area = float(fix_min_area)
        self.fix_max_area = float(fix_max_area)
        self.dead_min_area = float(dead_min_area)
        self.dead_max_area = float(dead_max_area)
        self.seed_min_area = float(area_seed_min)
        self.seed_max_area = float(area_seed_max)
        self.dead_solidity_min = float(dead_solidity_min)

        self.force_gpu = bool(force_gpu)

        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.run_dir = ensure_dir(run_dir if run_dir else os.path.join("retraining_runs", video_name, ts))
        self.seg_out_dir = ensure_dir(os.path.join(self.run_dir, "seg"))
        self.clf_out_dir = ensure_dir(os.path.join(self.run_dir, "clf"))

    # ---- 補助
    def _area_window_ok(self, series, amin, amax):
        if amax <= 0 or amax < amin: return series >= amin
        return (series >= amin) & (series <= amax)

    # ---- メイン
    def run(self):
        seg_model_found = None
        clf_model_found = None

        # --- セグメンテーション再学習（Cellpose CLI） ---
        seg_times = deque(maxlen=10)
        prev_pretrained = self.base_pretrained if self.base_pretrained else "modelsam"

        # 学習用ディレクトリは self.train_tmp_models_dir の親に png と *_masks.png を置く前提
        data_root = ensure_abs(os.path.dirname(self.train_tmp_models_dir))
        if not os.path.isdir(data_root):
            self.log_message.emit(f"警告: 学習データディレクトリが見つかりません: {data_root}")

        for i in range(1, self.seg_loops + 1):
            model_out = f"CP_{self.video_name}_R{i}"
            seg_command = [
                sys.executable, "-m", "cellpose",
                "--train",
                "--dir", data_root,
                "--pretrained_model", prev_pretrained,
                "--model_name_out", model_out,
                "--n_epochs", "2000",
                "--nimg_per_epoch", "400",
                "--train_batch_size", "8",
                "--learning_rate", "0.001",
                "--mask_filter", "_masks",
                "--save_every", "25",
                "--verbose"
            ]
            if self.force_gpu or torch.cuda.is_available():
                seg_command.append("--use_gpu")
                try:
                    self.log_message.emit(f"Cellpose 学習デバイス: GPU ({torch.cuda.get_device_name(0)})")
                except Exception:
                    self.log_message.emit("Cellpose 学習デバイス: GPU")
            else:
                self.log_message.emit("Cellpose 学習デバイス: CPU")

            self.log_message.emit(f"--- セグメンテーション学習 R{i}/{self.seg_loops} ---")
            self.log_message.emit(f"Cellpose: {' '.join(seg_command)}")
            try:
                creation_flags = subprocess.CREATE_NO_WINDOW if platform.system() == 'Windows' else 0
                process = subprocess.Popen(
                    seg_command,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    encoding=sys.stdout.encoding or 'utf-8',
                    errors='replace',
                    bufsize=1,
                    creationflags=creation_flags
                )
                start_t = time.time()
                loss_rows = []
                for line in iter(process.stdout.readline, ''):
                    s = line.rstrip("\n")
                    if s:
                        self.log_message.emit(s)
                        m = re.search(r'loss[^0-9]*([0-9]*\.?[0-9]+)', s, re.IGNORECASE)
                        if m:
                            try:
                                loss_rows.append(float(m.group(1)))
                            except Exception:
                                pass
                process.stdout.close()
                return_code = process.wait()
                elapsed = time.time() - start_t
                seg_times.append(elapsed)
                eta = estimate_eta(np.mean(seg_times) if len(seg_times) else 0, self.seg_loops - i)
                if return_code != 0:
                    self.log_message.emit(f"[seg R{i}] 失敗（code={return_code}）  {eta}")
                else:
                    self.log_message.emit(f"[seg R{i}] 完了 ({int(elapsed)} 秒)  {eta}")
                    if loss_rows:
                        try:
                            df_loss = pd.DataFrame({'iter': np.arange(1, len(loss_rows)+1), 'loss': loss_rows})
                            csv_path = os.path.join(self.seg_out_dir, f"seg_loss_R{i}.csv")
                            png_path = os.path.join(self.seg_out_dir, f"seg_loss_R{i}.png")
                            df_loss.to_csv(csv_path, index=False)
                            plt.figure(figsize=(8,3))
                            plt.plot(df_loss['iter'], df_loss['loss'])
                            plt.xlabel("iteration"); plt.ylabel("loss"); plt.tight_layout()
                            plt.savefig(png_path, dpi=150); plt.close()
                            self.log_message.emit(f"[seg R{i}] 損失曲線: {csv_path}, {png_path}")
                        except Exception as e:
                            self.log_message.emit(f"[seg R{i}] 損失曲線保存失敗: {e}")
            except Exception as e:
                self.log_message.emit(f"[seg R{i}] 例外: {e}")

            latest = self.find_latest_seg_model()
            if latest:
                dst = os.path.join(self.seg_out_dir, f"{model_out}.pth") if latest.lower().endswith(".pth") \
                    else os.path.join(self.seg_out_dir, os.path.basename(latest))
                try:
                    shutil.copy2(latest, dst)
                    self.log_message.emit(f"[seg R{i}] 最新モデル保存: {dst}")
                    seg_model_found = dst
                    prev_pretrained = dst
                except Exception as e:
                    self.log_message.emit(f"[seg R{i}] モデル保存失敗: {e}  => {latest}")
                    prev_pretrained = latest
            else:
                self.log_message.emit(f"[seg R{i}] 学習済みセグモデルが見つかりません。")

        # --- 分類器再学習（RF/MLP） ---
        try:
            df = pd.read_csv(self.csv_path)
        except Exception as e:
            self.log_message.emit(f"分類器学習: CSV読み込み失敗: {e}")
            df = pd.DataFrame()

        # frame フィルタ
        if self.allowed_frames and 'frame' in df.columns:
            before = len(df)
            frames_int = pd.to_numeric(df['frame'], errors='coerce').astype('Int64')
            df = df[frames_int.isin(self.allowed_frames)].copy()
            self.log_message.emit(f"分類器学習: 指定 {len(self.allowed_frames)} フレームのみ使用（{before} → {len(df)} 行）")
        elif self.allowed_frames:
            self.log_message.emit("警告: CSVに 'frame' 列がなく、フレームフィルタ不可。全行使用。")

        # 欠損特徴を補う
        if not df.empty:
            if 'aspect_ratio' not in df.columns and {'major_axis_length','minor_axis_length'}.issubset(df.columns):
                maj = pd.to_numeric(df['major_axis_length'], errors='coerce')
                mino = pd.to_numeric(df['minor_axis_length'], errors='coerce')
                df['aspect_ratio'] = np.where(mino > 0, maj / mino, 1.0)
            if 'circularity' not in df.columns and {'area','perimeter'}.issubset(df.columns):
                area = pd.to_numeric(df['area'], errors='coerce')
                peri = pd.to_numeric(df['perimeter'], errors='coerce')
                df['circularity'] = np.where(peri > 0, (4 * np.pi * area) / (peri ** 2), 0.0)

        # 生物学ルール（seed固定、seed->fix->dead 単調）を学習CSVにも適用
        if self.apply_bio_rules_on_training and not df.empty and {'track_id','frame','category'}.issubset(df.columns):
            df = self.apply_bio_rules_to_df(df)

        # 形状ルールでラベル整合（fix->dead形状、seed形状外など）
        if not df.empty:
            df = self.apply_shape_rules_to_df(df)

        features = ['area','major_axis_length','minor_axis_length','perimeter','aspect_ratio','circularity','solidity']
        target = 'category'
        if df.empty or not all(f in df.columns for f in features) or target not in df.columns:
            self.log_message.emit("分類器学習をスキップ（CSVが空か、必要列が不足）")
        else:
            drop_mask = df[features].isnull().any(axis=1)
            n_drop = int(drop_mask.sum())
            if n_drop > 0:
                self.log_message.emit(f"警告: 特徴量欠損のため {n_drop} 行を除外（'solidity'欠損など）。")
                df = df[~drop_mask].copy()

            # RF/MLP ループ
            clf_times = deque(maxlen=10)
            for j in range(1, self.clf_loops + 1):
                t0 = time.time()
                try:
                    rf = RandomForestClassifier(n_estimators=300, random_state=42)
                    rf.fit(df[features].values, df[target].values)
                    ensure_dir(self.clf_out_dir)
                    rf_path = os.path.join(self.clf_out_dir, f"classifier_rf_R{j}.joblib")
                    joblib.dump(rf, rf_path)
                    self.log_message.emit(f"[clf R{j}] RF保存: {rf_path}")
                    clf_model_found = rf_path
                except Exception as e:
                    self.log_message.emit(f"[clf R{j}] RF学習エラー: {e}")

                if self.want_mlp:
                    mlp_path = self.train_mlp(df, features, loop_index=j)
                    if mlp_path:
                        clf_model_found = mlp_path

                elapsed = time.time() - t0
                clf_times.append(elapsed)
                eta = estimate_eta(np.mean(clf_times) if len(clf_times) else 0, self.clf_loops - j)
                self.log_message.emit(f"[clf R{j}] 完了 ({int(elapsed)} 秒)  {eta}")

        if seg_model_found:
            self.log_message.emit(f"学習済みセグメントモデル: {seg_model_found}")
        else:
            self.log_message.emit("警告: 学習済みセグモデルが検出できませんでした。'modelsam' を継続使用します。")
        if clf_model_found:
            self.log_message.emit(f"学習済み分類器: {clf_model_found}")

        self.log_message.emit(f"★ ループ学習の成果物は {self.run_dir} に保存されました。")
        self.finished.emit(seg_model_found if seg_model_found else "", clf_model_found if clf_model_found else "")

    # --- ルール適用（学習データ側） ---
    def apply_bio_rules_to_df(self, df: pd.DataFrame) -> pd.DataFrame:
        """不可逆（seed→fix→dead）。初期は seed 固定（学習CSV上も）。"""
        df = df.copy()

        def step(last_cat, new_cat):
            if last_cat is None:
                return 'seed'  # 初期 seed 固定
            if last_cat == 'dead':
                return 'dead'
            if last_cat == 'seed':
                if new_cat == 'dead': return 'fix'
                if new_cat == 'fix':  return 'fix'
                return 'seed'
            if last_cat == 'fix':
                if new_cat == 'dead': return 'dead'
                return 'fix'
            return new_cat

        out_rows = []
        for _, g in df.sort_values(['track_id','frame']).groupby('track_id', sort=False):
            last = None
            for _, r in g.iterrows():
                r = r.copy()
                new = str(r['category'])
                enforced = step(last, new)
                r['category'] = enforced
                out_rows.append(r)
                last = enforced
        return pd.DataFrame(out_rows, columns=df.columns)

    def apply_shape_rules_to_df(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        c   = pd.to_numeric(df.get('circularity', np.nan), errors='coerce')
        ar  = pd.to_numeric(df.get('aspect_ratio', np.nan), errors='coerce')
        area= pd.to_numeric(df.get('area', np.nan), errors='coerce')
        sol = pd.to_numeric(df.get('solidity', np.nan), errors='coerce')

        seed_area_ok = self._area_window_ok(area, self.seed_min_area, self.seed_max_area)
        seed_circ_ok = (c >= self.seed_circ_min) if self.use_cir else pd.Series(True, index=df.index)
        seed_shape   = (seed_area_ok & seed_circ_ok)

        circ_ok_fix = (c <= self.fix_circ_max) if self.use_cir else pd.Series(True, index=df.index)
        ar_ok_fix   = (ar >= self.fix_ar_min) if self.use_fix_ar else pd.Series(True, index=df.index)
        area_ok_fix = self._area_window_ok(area, self.fix_min_area, self.fix_max_area)
        fix_shape   = (circ_ok_fix & ar_ok_fix & area_ok_fix)

        area_ok_dead = self._area_window_ok(area, self.dead_min_area, self.dead_max_area)
        circ_ok_dead = (c >= self.dead_circ_min) if self.use_cir else pd.Series(True, index=df.index)
        sol_ok_dead  = (sol >= self.dead_solidity_min) | (sol.isna())
        dead_shape   = (area_ok_dead & circ_ok_dead & sol_ok_dead)

        # fix だが dead 形状を満たすものは dead に寄せる
        mask_fix_to_dead = (df['category'].astype(str) == 'fix') & dead_shape
        n_fix_to_dead = int(mask_fix_to_dead.sum())
        if n_fix_to_dead:
            df.loc[mask_fix_to_dead, 'category'] = 'dead'

        # seed/fix/dead だが各形状を満たさないものは others
        mask_seed_bad = (df['category'].astype(str) == 'seed') & ~seed_shape
        mask_fix_bad  = (df['category'].astype(str) == 'fix')  & ~fix_shape
        mask_dead_bad = (df['category'].astype(str) == 'dead') & ~dead_shape

        n_seed_bad = int(mask_seed_bad.sum())
        n_fix_bad  = int(mask_fix_bad.sum())
        n_dead_bad = int(mask_dead_bad.sum())
        if n_seed_bad or n_fix_bad or n_dead_bad:
            df.loc[mask_seed_bad, 'category'] = 'others'
            df.loc[mask_fix_bad,  'category'] = 'others'
            df.loc[mask_dead_bad, 'category'] = 'others'
            self.log_message.emit(
                "形状/面積ルール適用: "
                f"fix→dead {n_fix_to_dead}件, seed→others {n_seed_bad}件, fix→others {n_fix_bad}件, dead→others {n_dead_bad}件"
            )
        else:
            self.log_message.emit(f"形状/面積ルール適用: 修正なし (fix→dead {n_fix_to_dead})")
        return df

    # --- MLP 学習（GPU対応） ---
    def train_mlp(self, df, features, loop_index=1):
        try:
            # デバイス選択
            if self.force_gpu and torch.cuda.is_available():
                device = "cuda"
            elif torch.cuda.is_available():
                device = "cuda"
            elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                device = "mps"
            else:
                device = "cpu"

            X = df[features].astype(np.float32).values
            classes = sorted(df['category'].astype(str).unique().tolist())
            y_idx = df['category'].astype(str).apply(lambda c: classes.index(c)).values.astype(np.int64)

            dataset = torchdata.TensorDataset(torch.from_numpy(X), torch.from_numpy(y_idx))
            n = len(dataset)
            if n < 40:
                self.log_message.emit("[MLP] データ不足のためスキップ")
                return None

            val_n = max(1, int(n * 0.2))
            train_n = n - val_n
            train_set, val_set = torchdata.random_split(
                dataset,
                [train_n, val_n],
                generator=torch.Generator().manual_seed(42)
            )

            in_dim = X.shape[1]
            model = SimpleMLP(in_dim=in_dim, hidden=(128,128), out_dim=len(classes), dropout=0.1)
            model = model.to(device)

            train_loader = torchdata.DataLoader(train_set, batch_size=int(self.mlp_params['batch_size']), shuffle=True, drop_last=False)
            val_loader   = torchdata.DataLoader(val_set,   batch_size=int(self.mlp_params['batch_size']), shuffle=False, drop_last=False)

            opt = torch.optim.Adam(model.parameters(), lr=float(self.mlp_params['lr']), weight_decay=float(self.mlp_params['wd']))
            criterion = nn.CrossEntropyLoss()

            max_epochs = int(self.mlp_params['max_epochs'])
            patience   = int(self.mlp_params['patience'])

            best_val = float('inf')
            best_state = None
            no_improve = 0
            tick = time.time()
            times = deque(maxlen=50)
            self.log_message.emit(f"[MLP] device={device}, in_dim={in_dim}, epochs={max_epochs}, "
                                  f"batch={self.mlp_params['batch_size']}, lr={self.mlp_params['lr']}, "
                                  f"wd={self.mlp_params['wd']}, patience={patience} (R{loop_index})")
            hist = {'epoch': [], 'train_loss': [], 'val_loss': []}

            for ep in range(1, max_epochs + 1):
                model.train(); train_loss = 0.0
                for xb, yb in train_loader:
                    xb, yb = xb.to(device), yb.to(device)
                    opt.zero_grad()
                    logits = model(xb)
                    loss = criterion(logits, yb)
                    loss.backward()
                    opt.step()
                    train_loss += loss.item() * xb.size(0)
                train_loss /= len(train_loader.dataset)

                model.eval(); val_loss = 0.0
                with torch.no_grad():
                    for xb, yb in val_loader:
                        xb, yb = xb.to(device), yb.to(device)
                        logits = model(xb)
                        loss = criterion(logits, yb)
                        val_loss += loss.item() * xb.size(0)
                val_loss /= len(val_loader.dataset)

                hist['epoch'].append(ep); hist['train_loss'].append(train_loss); hist['val_loss'].append(val_loss)

                now = time.time(); times.append(now - tick); tick = now
                if ep % 50 == 0 or ep == 1:
                    avg_ep = sum(times) / len(times) if len(times) > 0 else 0
                    eta_str = estimate_eta(avg_ep, max_epochs - ep)
                    self.log_message.emit(f"[MLP R{loop_index}] epoch {ep}/{max_epochs}  train={train_loss:.4f}  val={val_loss:.4f}  {eta_str}")

                if val_loss < best_val - 1e-6:
                    best_val = val_loss
                    best_state = model.state_dict()
                    no_improve = 0
                else:
                    no_improve += 1
                    if no_improve >= patience:
                        self.log_message.emit(f"[MLP R{loop_index}] early-stop at epoch {ep} (best val={best_val:.4f})")
                        break

            ensure_dir(self.clf_out_dir)
            save_path = os.path.join(self.clf_out_dir, f"classifier_mlp_R{loop_index}.pt")
            torch.save({
                "model": best_state if best_state is not None else model.state_dict(),
                "classes": classes, "hidden": (128,128), "in_dim": in_dim, "features": features
            }, save_path)
            self.log_message.emit(f"[MLP R{loop_index}] 保存: {save_path}")

            try:
                hist_df = pd.DataFrame(hist)
                csv_path = os.path.join(self.clf_out_dir, f"mlp_loss_R{loop_index}.csv")
                png_path = os.path.join(self.clf_out_dir, f"mlp_loss_R{loop_index}.png")
                hist_df.to_csv(csv_path, index=False)
                plt.figure(figsize=(8,3))
                plt.plot(hist_df['epoch'], hist_df['train_loss'], label="train")
                plt.plot(hist_df['epoch'], hist_df['val_loss'], label="val")
                plt.xlabel("epoch"); plt.ylabel("loss"); plt.legend(); plt.tight_layout()
                plt.savefig(png_path, dpi=150); plt.close()
                self.log_message.emit(f"[MLP R{loop_index}] 損失曲線: {csv_path}, {png_path}")
            except Exception as e:
                self.log_message.emit(f"[MLP R{loop_index}] 損失曲線保存失敗: {e}")

            return save_path
        except Exception as e:
            self.log_message.emit(f"[MLP] 学習エラー: {e}")
            return None

    def find_latest_seg_model(self):
        candidates = []
        dirs = [
            self.train_tmp_models_dir,
            os.path.expanduser("~/.cellpose/models"),
            os.path.join(os.getcwd(), "retraining_data"),
            os.path.join(self.run_dir, "seg"),
        ]
        self.log_message.emit("モデル探索開始:")
        for d in dirs:
            self.log_message.emit(f" - 探索: {d}")
            if not os.path.isdir(d):
                continue
            for root, _dirs, files in os.walk(d):
                for fn in files:
                    p = os.path.join(root, fn)
                    if is_segmentation_weight(p):
                        candidates.append(p)
        self.log_message.emit(f"候補ファイル数: {len(candidates)}")
        if not candidates:
            return None

        def score(pth):
            ext = os.path.splitext(pth)[1].lower()
            t = os.path.getmtime(pth)
            ext_rank = 0 if ext in (".pth", ".npy") else 1
            return (ext_rank, -t)

        candidates.sort(key=score)
        top = candidates[0]
        for i, pth in enumerate(candidates[:5]):
            self.log_message.emit(f"  cand{i+1}: {pth}")
        return top

# ============================================================
# Part 3 / 4  メインウィンドウ：UI・イベント処理
# ============================================================

class MainWindow(QMainWindow):
    CATEGORY_COLORS = {
        "seed":   (0, 0, 255),     # 青
        "fix":    (255, 255, 0),   # 黄
        "dead":   (255, 0, 0),     # 赤
        "debris": (168, 78, 168),  # 紫
        "others": (255, 255, 255)  # 白
    }

    def __init__(self):
        super().__init__()
        self.setWindowTitle("細胞動態追跡GUI（不可逆ルール厳格 / GPU 対応 / メトリクス内蔵）")
        self.setGeometry(50, 50, 1350, 860)

        # 状態
        self.all_frames, self.all_masks, self.df = [], {}, pd.DataFrame()
        self.current_frame_index = 0
        self.app_state = "IDLE"
        self.current_brush_category = "seed"
        self.retraining_frame_indices = set()
        self.video_path = None

        # モデルファイル
        self.seg_model_path = None
        self.classifier_path = None

        # スレッド
        self.worker = None; self.thread = None
        self.loop_learn_worker = None; self.loop_learn_thread = None
        self.summary_worker = None; self.summary_thread = None
        self.overlay_worker = None; self.overlay_thread = None
        self.metrics_worker = None; self.metrics_thread = None

        # UI参照
        self.video_label: AnnotationLabel | None = None
        self.log_display: QTextEdit | None = None
        self.progress_bar: QProgressBar | None = None

        # メトリクスUI
        self.counts_plot_label: QLabel | None = None
        self.areas_plot_label:  QLabel | None = None

        self.init_ui()
        self.update_ui_state()
        self.log_message("ブラシを 'seed' に変更しました。")
        self.log_message(f"現在の色設定(RGB): {self.CATEGORY_COLORS}")

    # ---------------- UI 構築 ----------------
    def init_ui(self):
        central = QWidget(self)
        root_layout = QHBoxLayout(central)
        self.setCentralWidget(central)

        # 左パネル
        left_panel = QWidget(); left_layout = QVBoxLayout(left_panel)
        left_panel.setMinimumWidth(560)
        tabs = QTabWidget()

        # ---- 1) ファイル/モデル
        self.file_tab = QWidget(); file_layout = QVBoxLayout(self.file_tab)

        file_box = QGroupBox("1. ファイル選択"); fb = QVBoxLayout(file_box)
        self.btn_select_video = QPushButton("動画ファイルを選択")
        self.btn_select_video.clicked.connect(self.select_video_file)
        self.lbl_video_path = QLabel("ファイルが選択されていません")
        fb.addWidget(self.btn_select_video); fb.addWidget(self.lbl_video_path)

        model_box = QGroupBox("2. モデル管理（セグメンテーション / 分類器）"); mb = QVBoxLayout(model_box)
        # セグメント
        seg_row = QHBoxLayout()
        self.btn_load_seg = QPushButton("セグメントモデル（.pth/.npy）を選択")
        self.btn_load_seg.clicked.connect(self.select_seg_model_file)
        self.lbl_seg_model = QLabel("セグ: デフォルト（modelsam）")
        seg_row.addWidget(self.btn_load_seg)
        mb.addLayout(seg_row); mb.addWidget(self.lbl_seg_model)
        # 分類器
        clf_row = QHBoxLayout()
        self.btn_load_clf = QPushButton("分類器（.joblib/.pt）を選択")
        self.btn_load_clf.clicked.connect(self.select_classifier_file)
        self.lbl_clf_model = QLabel("分類器: ルールベース")
        clf_row.addWidget(self.btn_load_clf)
        mb.addLayout(clf_row); mb.addWidget(self.lbl_clf_model)

        self.btn_scan_models = QPushButton("学習済みモデルを自動検出して適用（retraining_runs も探索）")
        self.btn_scan_models.clicked.connect(self.scan_and_apply_models)
        mb.addWidget(self.btn_scan_models)

        file_layout.addWidget(file_box); file_layout.addWidget(model_box); file_layout.addStretch(1)
        tabs.addTab(self.file_tab, "ファイル/モデル")

        # ---- 2) 解析パラメータ
        self.params_tab = QWidget(); params_layout = QFormLayout(self.params_tab)

        # 分類器の使用可否（OFFなら絶対に使わない）
        self.use_trained_classifier_checkbox = QCheckBox("学習済み分類器を使用（RF/MLP）")
        self.use_trained_classifier_checkbox.setChecked(False)
        self.use_trained_classifier_checkbox.toggled.connect(self.toggle_classifier_usage)
        params_layout.addRow(self.use_trained_classifier_checkbox)

        # ルールベース分類のON/OFF（学習器OFF時の既定はON）
        self.enable_auto_classify_checkbox = QCheckBox("ルールベースの自動分類を使用")
        self.enable_auto_classify_checkbox.setChecked(True)
        params_layout.addRow(self.enable_auto_classify_checkbox)

        # GPU 強制
        self.force_gpu_checkbox = QCheckBox("GPU(CUDA/MPS)を強制使用する（利用可能なら）")
        self.force_gpu_checkbox.setChecked(True)
        params_layout.addRow(self.force_gpu_checkbox)

        # セル直径・リンク距離・スキップ許容
        self.cell_diameter_input = self.create_slider_input(30, 5, 200)
        self.max_link_dist_input = self.create_slider_input(30, 5, 200)
        params_layout.addRow("細胞の直径(px):", self.cell_diameter_input["layout"])
        params_layout.addRow("最大追跡距離(px):", self.max_link_dist_input["layout"])

        # 面積（Seed/Fix/Dead）
        self.area_seed_min_input = self.create_slider_input(10, 1, 300)
        self.area_seed_max_input = self.create_slider_input(30, 10, 2000)
        self.fix_min_area_input  = self.create_slider_input(30, 1, 10000)
        self.fix_max_area_input  = self.create_slider_input(0, 0, 10000)
        self.dead_min_area_input = self.create_slider_input(15, 1, 2000)
        self.dead_max_area_input = self.create_slider_input(60, 0, 2000)
        params_layout.addRow("Seed最小面積:", self.area_seed_min_input["layout"])
        params_layout.addRow("Seed最大面積:", self.area_seed_max_input["layout"])
        params_layout.addRow("Fix最小面積:",  self.fix_min_area_input["layout"])
        params_layout.addRow("Fix最大面積(0=無制限):",  self.fix_max_area_input["layout"])
        params_layout.addRow("Dead最小面積:", self.dead_min_area_input["layout"])
        params_layout.addRow("Dead最大面積(0=無制限):", self.dead_max_area_input["layout"])

        # debris
        self.area_debris_min_input = self.create_slider_input(121, 50, 20000)
        self.debris_major_axis_min_input = self.create_slider_input(100, 20, 10000)
        params_layout.addRow("デブリ最小面積:", self.area_debris_min_input["layout"])
        params_layout.addRow("デブリ最小長径:", self.debris_major_axis_min_input["layout"])

        # Fix AR
        self.use_fix_ar_checkbox, self.fix_ar_input = self.create_param_checkbox("Fix不定形度(AR)しきい値(>1.0):", 160, 100, 500, is_float=True)

        # 真円度（Seed/Fix/Dead 個別）
        self.use_circularity_checkbox = QCheckBox("真円度ゲートを使用（Seed:下限、Fix:上限、Dead:下限）")
        self.use_circularity_checkbox.setChecked(True)
        params_layout.addRow(self.use_circularity_checkbox)
        self.seed_circ_input = self.create_slider_input(95, 10, 100, is_float=True)
        self.fix_circ_input  = self.create_slider_input(95, 10, 100, is_float=True)
        self.dead_circ_input = self.create_slider_input(92, 10, 100, is_float=True)
        def _toggle_circ(chk):
            for x in [self.seed_circ_input, self.fix_circ_input, self.dead_circ_input]:
                x["slider"].setEnabled(chk); x["input"].setEnabled(chk)
        self.use_circularity_checkbox.toggled.connect(_toggle_circ); _toggle_circ(True)

        # Dead ソリディティ
        self.dead_solidity_input = self.create_slider_input(90, 50, 100, is_float=True)
        params_layout.addRow("Deadソリディティ下限(>=):", self.dead_solidity_input["layout"])

        # fix 輝度補助
        self.use_fix_intensity_checkbox = QCheckBox("fix補助: コントラスト/核の明るさを使用")
        self.use_fix_intensity_checkbox.setChecked(True)
        params_layout.addRow(self.use_fix_intensity_checkbox)
        self.fix_contrast_input = self.create_slider_input(20, 0, 100, is_float=True)  # 0.20
        self.fix_brightcore_input = self.create_slider_input(20, 0, 255, is_float=False)
        params_layout.addRow("fixコントラスト比(>=):", self.fix_contrast_input["layout"])
        params_layout.addRow("fix核の明るさΔ(>=):", self.fix_brightcore_input["layout"])
        def _toggle_fix_intensity(chk):
            for w in [self.fix_contrast_input["slider"], self.fix_contrast_input["input"],
                      self.fix_brightcore_input["slider"], self.fix_brightcore_input["input"]]:
                w.setEnabled(chk)
        self.use_fix_intensity_checkbox.toggled.connect(_toggle_fix_intensity); _toggle_fix_intensity(True)

        # AR/真円度/ソリディティ
        params_layout.addRow(self.use_fix_ar_checkbox, self.fix_ar_input["layout"])
        params_layout.addRow("Seed真円度下限(>=):", self.seed_circ_input["layout"])
        params_layout.addRow("Fix真円度上限(<=):",  self.fix_circ_input["layout"])
        params_layout.addRow("Dead真円度下限(>=):", self.dead_circ_input["layout"])

        # Dead by movement（静止促進）
        self.movement_dist_checkbox, self.movement_dist_layout = self.create_movement_param_checkbox("移動距離でDead判定（Fixが静止で促進）:", 1, 50)
        params_layout.addRow(self.movement_dist_checkbox, self.movement_dist_layout)
        self.dead_static_dist_input = self.create_slider_input(10, 0, 50)   # 旧UI互換
        self.dead_static_frames_input = self.create_slider_input(3, 1, 50)
        params_layout.addRow("Dead静止距離（旧UI）最大(px):", self.dead_static_dist_input["layout"])
        params_layout.addRow("Dead静止判定連続フレーム(>=):", self.dead_static_frames_input["layout"])
        def _toggle_static_controls(chk):
            for w in [self.dead_static_dist_input["slider"], self.dead_static_dist_input["input"],
                      self.dead_static_frames_input["slider"], self.dead_static_frames_input["input"]]:
                w.setEnabled(chk)
        self.movement_dist_checkbox.toggled.connect(_toggle_static_controls); _toggle_static_controls(self.movement_dist_checkbox.isChecked())

        # Fix維持フレーム数（dead昇格を抑止する保持期間）
        self.fix_hold_frames_input = self.create_slider_input(40, 0, 200)  # 0:無効
        params_layout.addRow("Fix維持フレーム数（deadへの昇格を一定フレーム阻止）:", self.fix_hold_frames_input["layout"])

        # Dead比率ヒント（初期のみ）
        self.dead_ratio_override_checkbox = QCheckBox("Dead比率ヒント（初期カテゴリに使用 / dead形状成立時のみ）")
        self.dead_ratio_override_checkbox.setChecked(True)
        self.dead_ratio_threshold_input = self.create_slider_input(30, 5, 95, is_float=True)  # 30%
        def _toggle_dead_override(chk):
            self.dead_ratio_threshold_input["slider"].setEnabled(chk)
            self.dead_ratio_threshold_input["input"].setEnabled(chk)
        self.dead_ratio_override_checkbox.toggled.connect(_toggle_dead_override); _toggle_dead_override(True)
        params_layout.addRow(self.dead_ratio_override_checkbox, self.dead_ratio_threshold_input["layout"])

        tabs.addTab(self.params_tab, "解析パラメータ")

        # ---- 3) 実行
        self.run_tab = QWidget(); run_layout = QHBoxLayout(self.run_tab)
        self.start_btn = QPushButton("自動解析 開始"); self.start_btn.clicked.connect(self.start_analysis)
        self.stop_btn = QPushButton("停止"); self.stop_btn.clicked.connect(self.stop_analysis)
        run_layout.addWidget(self.start_btn); run_layout.addWidget(self.stop_btn)
        tabs.addTab(self.run_tab, "実行")

        # ---- 4) 手動修正
        self.annotation_tab = QWidget(); ann_layout = QVBoxLayout(self.annotation_tab)
        brush_layout = QHBoxLayout(); self.brushes = {}
        for cat in ["seed","dead","debris","fix","others","描画","削除"]:
            self.brushes[cat] = QRadioButton(cat); self.brushes[cat].toggled.connect(self.on_brush_changed)
            brush_layout.addWidget(self.brushes[cat])
        self.brushes["seed"].setChecked(True)

        nav_layout = QHBoxLayout()
        self.prev_btn = QPushButton("<< 前へ"); self.prev_btn.clicked.connect(self.prev_frame)
        self.next_btn = QPushButton("次へ >>"); self.next_btn.clicked.connect(self.next_frame)
        self.frame_label = QLabel("フレーム: 0 / 0")
        nav_layout.addWidget(self.prev_btn); nav_layout.addWidget(self.next_btn); nav_layout.addWidget(self.frame_label)

        self.frame_slider = QSlider(Qt.Orientation.Horizontal); self.frame_slider.valueChanged.connect(self.go_to_frame)

        retrain_select_layout = QHBoxLayout()
        self.add_frame_btn = QPushButton("このフレームを再学習に追加"); self.add_frame_btn.clicked.connect(self.add_frame_for_retraining)
        self.clear_frames_btn = QPushButton("選択をクリア"); self.clear_frames_btn.clicked.connect(self.clear_retraining_selection)
        retrain_select_layout.addWidget(self.add_frame_btn); retrain_select_layout.addWidget(self.clear_frames_btn)

        self.retraining_frames_label = QLabel("再学習フレーム: なし (全フレームが対象)"); self.retraining_frames_label.setWordWrap(True)

        self.save_btn = QPushButton("変更をCSVに保存"); self.save_btn.clicked.connect(self.save_changes)

        ann_layout.addWidget(QLabel("修正ブラシ選択:")); ann_layout.addLayout(brush_layout)
        ann_layout.addSpacing(8); ann_layout.addLayout(nav_layout); ann_layout.addWidget(self.frame_slider)
        ann_layout.addSpacing(8); ann_layout.addLayout(retrain_select_layout); ann_layout.addWidget(self.retraining_frames_label)
        ann_layout.addSpacing(8); ann_layout.addWidget(self.save_btn)
        tabs.addTab(self.annotation_tab, "手動修正")

        # ---- 5) ループ学習/出力
        self.loop_tab = QWidget(); loop_layout = QVBoxLayout(self.loop_tab)

        export_row = QHBoxLayout()
        self.export_btn = QPushButton("再学習用にエクスポート（画像+マスク）"); self.export_btn.clicked.connect(self.export_for_retraining)
        self.export_summary_btn = QPushButton("個体追跡サマリー画像を生成"); self.export_summary_btn.clicked.connect(self.export_summary_image)
        export_row.addWidget(self.export_btn); export_row.addWidget(self.export_summary_btn)

        overlay_row = QHBoxLayout()
        self.btn_export_overlay = QPushButton("オーバーレイ動画をエクスポート（細線・ラベル無し）")
        self.btn_export_overlay.clicked.connect(self.export_overlay_video)
        overlay_row.addWidget(self.btn_export_overlay)

        metrics_row = QHBoxLayout()
        self.btn_export_metrics = QPushButton("分類別 指標（個数/面積）をエクスポート＆UI表示")
        self.btn_export_metrics.clicked.connect(self.export_metrics)
        metrics_row.addWidget(self.btn_export_metrics)

        retrain_box = QGroupBox("ループ学習（Cellpose セグメント + 分類 RF/MLP）"); rb = QVBoxLayout(retrain_box)
        loops_row = QHBoxLayout()
        self.spin_seg_loops = QSpinBox(); self.spin_seg_loops.setRange(1,50); self.spin_seg_loops.setValue(1)
        self.spin_clf_loops = QSpinBox(); self.spin_clf_loops.setRange(1,50); self.spin_clf_loops.setValue(1)
        loops_row.addWidget(QLabel("セグ学習ループ回数")); loops_row.addWidget(self.spin_seg_loops); loops_row.addSpacing(12)
        loops_row.addWidget(QLabel("分類学習ループ回数")); loops_row.addWidget(self.spin_clf_loops)
        rb.addLayout(loops_row)

        mlp_row = QHBoxLayout()
        self.chk_train_mlp = QCheckBox("MLP分類器も学習して損失曲線を保存（GPU対応）")
        self.chk_train_mlp.setChecked(True)
        mlp_row.addWidget(self.chk_train_mlp)
        rb.addLayout(mlp_row)

        grid = QHBoxLayout()
        self.spin_mlp_epochs = QSpinBox(); self.spin_mlp_epochs.setRange(100, 200000); self.spin_mlp_epochs.setValue(20000)
        self.spin_mlp_patience = QSpinBox(); self.spin_mlp_patience.setRange(10, 50000); self.spin_mlp_patience.setValue(1500)
        self.spin_mlp_batch = QSpinBox(); self.spin_mlp_batch.setRange(8, 4096); self.spin_mlp_batch.setValue(512)
        self.dspin_mlp_lr = QDoubleSpinBox(); self.dspin_mlp_lr.setDecimals(6); self.dspin_mlp_lr.setRange(1e-6, 1.0); self.dspin_mlp_lr.setSingleStep(1e-4); self.dspin_mlp_lr.setValue(1e-3)
        self.dspin_mlp_wd = QDoubleSpinBox(); self.dspin_mlp_wd.setDecimals(6); self.dspin_mlp_wd.setRange(0.0, 1.0); self.dspin_mlp_wd.setSingleStep(1e-4); self.dspin_mlp_wd.setValue(1e-4)
        grid.addWidget(QLabel("max_epochs")); grid.addWidget(self.spin_mlp_epochs)
        grid.addWidget(QLabel("patience")); grid.addWidget(self.spin_mlp_patience)
        grid.addWidget(QLabel("batch")); grid.addWidget(self.spin_mlp_batch)
        grid.addWidget(QLabel("lr")); grid.addWidget(self.dspin_mlp_lr)
        grid.addWidget(QLabel("wd")); grid.addWidget(self.dspin_mlp_wd)
        rb.addLayout(grid)

        self.loop_learn_btn = QPushButton("ループ学習を開始（日時フォルダに保存）")
        self.loop_learn_btn.clicked.connect(self.start_loop_learning)
        rb.addWidget(self.loop_learn_btn)

        loop_layout.addLayout(export_row)
        loop_layout.addLayout(overlay_row)
        loop_layout.addLayout(metrics_row)
        loop_layout.addWidget(retrain_box)
        tabs.addTab(self.loop_tab, "ループ学習/出力")

        # ---- 6) メトリクス表示タブ（ビデオとは別領域）
        self.metrics_tab = QWidget(); mt_layout = QVBoxLayout(self.metrics_tab)
        self.counts_plot_label = QLabel("解析後に個数ヒストグラムを表示"); self.counts_plot_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.areas_plot_label  = QLabel("解析後に総面積ヒストグラムを表示"); self.areas_plot_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        mt_layout.addWidget(self.counts_plot_label)
        mt_layout.addWidget(self.areas_plot_label)
        tabs.addTab(self.metrics_tab, "メトリクス")

        # ---- ログ
        log_group = QGroupBox("ログ")
        log_layout = QVBoxLayout(log_group)
        self.log_display = QTextEdit(); self.log_display.setReadOnly(True)
        self.progress_bar = QProgressBar()
        log_layout.addWidget(self.log_display); log_layout.addWidget(self.progress_bar)

        left_layout.addWidget(tabs); left_layout.addWidget(log_group)

        # 右パネル：動画表示（メトリクスと独立に常に表示）
        right_panel = QWidget(); right_layout = QVBoxLayout(right_panel)
        self.video_label = AnnotationLabel()
        self.video_label.clicked.connect(self.handle_annotation_click)
        self.video_label.polygon_drawn.connect(self.handle_polygon_drawn)
        self.video_label.roi_drawn.connect(self.handle_roi_drawn)
        help_label = QLabel("マウスホイール:ズーム / 中クリック:パン / 右ドラッグ:ROI / 右クリック確定（描画モード）")
        help_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        right_layout.addWidget(self.video_label, 1)
        right_layout.addWidget(help_label)

        root_layout.addWidget(left_panel, 1)
        root_layout.addWidget(right_panel, 3)

    def update_ui_state(self):
        is_idle = self.app_state == "IDLE"
        is_analyzing = self.app_state == "ANALYZING"
        is_annotating = self.app_state == "ANNOTATING"

        self.btn_select_video.setEnabled(is_idle or is_annotating)
        self.btn_load_seg.setEnabled(is_idle or is_annotating)
        self.btn_load_clf.setEnabled(is_idle or is_annotating)
        self.btn_scan_models.setEnabled(is_idle or is_annotating)
        self.start_btn.setEnabled((is_idle or is_annotating) and (self.video_path is not None))
        self.stop_btn.setEnabled(is_analyzing)

        # タブ可否
        self.annotation_tab.setEnabled(is_annotating)
        self.loop_tab.setEnabled(is_idle or is_annotating)
        self.metrics_tab.setEnabled(True)  # メトリクスは常に閲覧可

    # ---------------- ファイル/モデル ----------------
    def select_video_file(self):
        file_path, _ = QFileDialog.getOpenFileName(self, "動画ファイルを選択", "", "Video Files (*.avi *.mp4 *.mov)")
        if file_path:
            self.video_path = file_path
            self.lbl_video_path.setText(os.path.basename(file_path))
            self.log_message(f"ファイル選択: {file_path}")
            self.update_ui_state()

    def select_seg_model_file(self):
        file_path, _ = QFileDialog.getOpenFileName(self, "セグメントモデル（.pth/.npy）", "", "Model Files (*.pth *.npy)")
        if file_path:
            if is_segmentation_weight(file_path):
                self.seg_model_path = file_path
                self.lbl_seg_model.setText(f"セグ: {os.path.basename(file_path)}")
                self.log_message(f"セグメントモデル選択: {file_path}")
            else:
                QMessageBox.warning(self, "警告", "選択されたファイルはセグメント用の重みではありません。")

    def select_classifier_file(self):
        file_path, _ = QFileDialog.getOpenFileName(self, "分類器（.joblib/.pt）", "", "Classifier Files (*.joblib *.pt *.pkl)")
        if file_path:
            if is_classifier_file(file_path):
                self.classifier_path = file_path
                self.lbl_clf_model.setText(f"分類器: {os.path.basename(file_path)}")
                # 明示的に「使用」に切り替え
                self.use_trained_classifier_checkbox.setChecked(True)
                self.log_message(f"分類器モデル選択: {file_path}")
            else:
                QMessageBox.warning(self, "警告", "選択されたファイルは分類器モデルではありません。")

    def scan_and_apply_models(self):
        self.log_message("学習済みモデルの自動検出を開始します...")
        search_dirs = [
            os.path.join(os.getcwd(), "retraining_runs"),
            os.path.join(os.getcwd(), "retraining_data"),
            os.path.expanduser("~/.cellpose/models"),
        ]
        seg_cands, clf_cands = [], []
        for d in search_dirs:
            if not os.path.isdir(d): continue
            for root, _dirs, files in os.walk(d):
                for fn in files:
                    p = os.path.join(root, fn)
                    if is_segmentation_weight(p): seg_cands.append(p)
                    if is_classifier_file(p): clf_cands.append(p)

        if seg_cands:
            seg_cands.sort(key=lambda p: (-os.path.getmtime(p)))
            seg_found = seg_cands[0]
            if (self.seg_model_path is None) or (os.path.getmtime(seg_found) > (os.path.getmtime(self.seg_model_path) if self.seg_model_path and os.path.exists(self.seg_model_path) else 0)):
                self.seg_model_path = seg_found
                self.lbl_seg_model.setText(f"セグ: {os.path.basename(seg_found)}")
                self.log_message(f"学習済みセグメントモデルを検出: {seg_found}")
        else:
            self.log_message("セグメントモデルは検出できませんでした。")

        if clf_cands:
            clf_cands.sort(key=lambda p: (-os.path.getmtime(p)))
            clf_found = clf_cands[0]
            if (self.classifier_path is None) or (os.path.getmtime(clf_found) > (os.path.getmtime(self.classifier_path) if self.classifier_path and os.path.exists(self.classifier_path) else 0)):
                self.classifier_path = clf_found
                self.lbl_clf_model.setText(f"分類器: {os.path.basename(clf_found)}")
                self.use_trained_classifier_checkbox.setChecked(True)
                self.log_message(f"学習済み分類器を検出: {clf_found}")
        else:
            self.log_message("分類器は検出できませんでした。")

        if (self.seg_model_path is None) and (self.classifier_path is None):
            self.log_message("検出できる学習済みモデルがありませんでした。")

    # ---------------- 解析 ----------------
    def start_analysis(self):
        if not self.video_path:
            QMessageBox.warning(self, "警告", "先に動画ファイルを選択してください。")
            return
        self.app_state = "ANALYZING"; self.update_ui_state()
        self.log_message("自動解析を開始します...")

        self.thread = QThread()
        self.worker = AnalysisWorker(self.get_params())
        self.worker.moveToThread(self.thread)

        # スレッド接続
        self.thread.started.connect(self.worker.run)
        self.worker.finished.connect(self.on_analysis_finished)
        self.worker.progress.connect(lambda c, t: self.progress_bar.setValue(int(100 * c / max(1, t))))
        self.worker.log_message.connect(self.log_message)
        self.worker.new_frame.connect(self.update_frame_display)
        self.thread.start()

    def stop_analysis(self):
        # 解析スレッド停止（右側のプレビューは保持）
        try:
            if self.worker:
                self.worker.stop()
            if self.thread:
                self.thread.quit(); self.thread.wait()
        except Exception:
            pass
        self.worker = None; self.thread = None

        # 状態とUIを維持（右側は常に映像ラベルで、メトリクスに専有されない）
        self.app_state = "IDLE"
        self.update_ui_state()
        self.log_message("処理が停止されました。")

    def on_analysis_finished(self, frames, masks, df):
        try:
            if self.thread:
                self.thread.quit(); self.thread.wait()
                self.worker.deleteLater(); self.thread.deleteLater()
        except Exception:
            pass
        self.worker = None; self.thread = None

        if not frames:
            self.log_message("解析が失敗または中断したため、修正モードに移行できません。")
            self.app_state = "IDLE"; self.update_ui_state(); return

        self.all_frames, self.all_masks, self.df = frames, masks, (df if df is not None else pd.DataFrame())
        self.app_state = "ANNOTATING"; self.update_ui_state()
        self.log_message("自動解析完了。手動修正モードに移行します。")

        self.frame_slider.setRange(0, len(self.all_frames) - 1)
        self.go_to_frame(0)

        # 自動でメトリクスも作成・UIに表示
        self.export_metrics(auto_only=True)

    # ---------------- 手動修正 ----------------
    def on_brush_changed(self):
        for cat, btn in self.brushes.items():
            if btn.isChecked():
                self.current_brush_category = cat
                if self.video_label is not None:
                    self.video_label.drawing_mode = (cat == "描画")
                self.log_message(f"ブラシを '{cat}' に変更しました。")
                break

    def prev_frame(self): self.go_to_frame(self.current_frame_index - 1)
    def next_frame(self): self.go_to_frame(self.current_frame_index + 1)

    def go_to_frame(self, idx):
        if 0 <= idx < len(self.all_frames):
            self.current_frame_index = idx
            self.frame_slider.blockSignals(True); self.frame_slider.setValue(idx); self.frame_slider.blockSignals(False)
            self.frame_label.setText(f"フレーム: {idx + 1} / {len(self.all_frames)}")
            self.redraw_current_frame()

    def handle_annotation_click(self, pos):
        if self.app_state != "ANNOTATING" or self.current_brush_category in ["描画"]:
            return
        coords = self.widget_to_image_coords(pos)
        if coords is None:
            return
        img_x, img_y = coords
        mask = self.all_masks.get(self.current_frame_index, None)
        if mask is None: return
        clicked_label = int(mask[img_y, img_x])
        if clicked_label <= 0:
            return

        target_mask = (self.df["frame"] == self.current_frame_index) & (self.df["label"] == clicked_label) if not self.df.empty else None
        target_row = self.df[target_mask] if target_mask is not None else pd.DataFrame()
        if not target_row.empty:
            if self.current_brush_category == "削除":
                tid = int(target_row.iloc[0].get("track_id", -1))
                self.df.drop(target_row.index, inplace=True)
                self.all_masks[self.current_frame_index][mask == clicked_label] = 0
                self.log_message(f"フレーム {self.current_frame_index + 1} の ラベル {clicked_label} (track_id={tid}) を削除しました。")
            else:
                tid = int(target_row.iloc[0].get("track_id", -1))
                requested = self.current_brush_category
                enforced = self._enforce_irreversible_manual(tid, self.current_frame_index, requested)
                if enforced != requested:
                    self.log_message(f"生物学ルールにより '{requested}' → '{enforced}' に変更（track_id={tid}）")
                self.df.loc[target_row.index[0], "category"] = enforced
                self.log_message(f"フレーム {self.current_frame_index + 1} の ラベル {clicked_label} を '{enforced}' に変更しました。")
            self.redraw_current_frame()

    def handle_polygon_drawn(self, polygon_qpoints):
        if self.app_state != "ANNOTATING": return
        points = []
        for qpt in polygon_qpoints:
            coords = self.widget_to_image_coords(qpt)
            if coords is not None: points.append(coords)
        if len(points) < 3: return
        mask = self.all_masks.get(self.current_frame_index, None)
        if mask is None: return

        new_label = int(mask.max() + 1)
        cv2.fillPoly(mask, [np.array(points, dtype=np.int32)], int(new_label))
        props = regionprops_table(mask, properties=("label","area","centroid","major_axis_length","minor_axis_length","perimeter","solidity"))
        dfp = pd.DataFrame(props)
        new_cell = dfp[dfp["label"] == new_label].iloc[0].to_dict()

        # track_id の採番
        if not self.df.empty and "track_id" in self.df.columns and pd.notna(self.df["track_id"]).any():
            new_cell["track_id"] = int(pd.to_numeric(self.df["track_id"], errors="coerce").max() + 1)
        else:
            new_cell["track_id"] = 0

        new_cell["frame"] = self.current_frame_index
        new_cell["movement_dist"] = 0.0
        new_cell["aspect_ratio"] = new_cell["major_axis_length"] / new_cell["minor_axis_length"] if new_cell["minor_axis_length"] > 0 else 1.0
        new_cell["circularity"] = (4 * np.pi * new_cell["area"]) / (new_cell["perimeter"] ** 2) if new_cell["perimeter"] > 0 else 0.0

        gray = cv2.cvtColor(self.all_frames[self.current_frame_index], cv2.COLOR_BGR2GRAY)
        vals = gray[(mask == new_label)]
        if vals.size > 0:
            new_cell["int_mean"] = float(vals.mean()); new_cell["int_std"] = float(vals.std())
            q25, q50, q75 = np.percentile(vals, [25, 50, 75]); k = max(1, int(0.1 * vals.size))
            topk_mean = float(np.sort(vals, axis=None)[-k:].mean())
            new_cell["int_iqr"] = float(q75 - q25); new_cell["bright_core"] = float(topk_mean - q50)
        else:
            new_cell["int_mean"] = 0.0; new_cell["int_std"] = 0.0; new_cell["int_iqr"] = 0.0; new_cell["bright_core"] = 0.0

        # 追加セル初期カテゴリは seed 固定（厳格ルール）
        new_cell["category"] = "seed"

        # 主要列揃え
        cols = [
            "frame","label","area","centroid-0","centroid-1","major_axis_length","minor_axis_length",
            "perimeter","solidity","aspect_ratio","circularity",
            "bbox-0","bbox-1","bbox-2","bbox-3",
            "int_mean","int_std","int_iqr","bright_core",
            "category","track_id","movement_dist"
        ]
        for c in cols:
            if c not in new_cell:
                new_cell[c] = np.nan
        self.df = pd.concat([self.df, pd.DataFrame([new_cell])], ignore_index=True)
        self.log_message(f"新しい細胞 (ラベル: {new_label}, track_id: {new_cell['track_id']}) を追加しました。")
        self.redraw_current_frame()

    def handle_roi_drawn(self, rect):
        if self.app_state != "ANNOTATING" or self.current_brush_category in ["描画","削除"]: return
        tl = self.widget_to_image_coords(rect.topLeft()); br = self.widget_to_image_coords(rect.bottomRight())
        if tl is None or br is None: return
        tl_x, tl_y = tl; br_x, br_y = br
        mask = self.all_masks.get(self.current_frame_index, None)
        if mask is None: return
        roi_slice = mask[tl_y:br_y, tl_x:br_x]
        labels_in_roi = np.unique(roi_slice[roi_slice > 0])
        if len(labels_in_roi) > 0:
            df_mask = (self.df["frame"] == self.current_frame_index) & (self.df["label"].isin(labels_in_roi))
            cnt = 0
            for idx in self.df[df_mask].index.tolist():
                tid = int(self.df.at[idx, "track_id"]) if "track_id" in self.df.columns else -1
                requested = self.current_brush_category
                enforced = self._enforce_irreversible_manual(tid, self.current_frame_index, requested)
                if enforced != requested:
                    self.log_message(f"生物学ルールにより一部 '{requested}' → '{enforced}' に変更（track_id={tid}）")
                self.df.at[idx, "category"] = enforced; cnt += 1
            self.log_message(f"{cnt}個の細胞を'{self.current_brush_category}'（生物学ルール適用）に一括変更しました。")
            self.redraw_current_frame()

    def save_changes(self):
        if self.df.empty:
            self.log_message("保存するデータがありません。"); return
        output_dir = self.get_params()["output_dir"]; os.makedirs(output_dir, exist_ok=True)
        video_filename = os.path.basename(self.video_path) if self.video_path else "result"
        csv_path = os.path.join(output_dir, os.path.splitext(video_filename)[0] + "_manual_summary.csv")
        self.df.to_csv(csv_path, index=False); self.log_message(f"修正を保存しました: {csv_path}")

    # ---------------- 出力 ----------------
    def export_for_retraining(self):
        if not self.all_frames:
            self.log_message("エクスポートするデータがありません。"); return
        frames_to_export = sorted(list(self.retraining_frame_indices)) or range(len(self.all_frames))
        if not self.retraining_frame_indices:
            self.log_message("再学習フレームが選択されていないため、全フレームをエクスポートします。")
        base = os.path.splitext(os.path.basename(self.video_path))[0] if self.video_path else "dataset"
        out_dir = os.path.join("retraining_data", base); os.makedirs(out_dir, exist_ok=True)
        self.log_message(f"'{out_dir}' に{len(list(frames_to_export))}フレームを再学習用としてエクスポートしています...")
        for i, fidx in enumerate(frames_to_export):
            fr = self.all_frames[fidx]; mk = self.all_masks.get(fidx, np.zeros(fr.shape[:2], np.int32))
            name = f"frame_{i:04d}"
            cv2.imwrite(os.path.join(out_dir, f"{name}.png"), fr)
            cv2.imwrite(os.path.join(out_dir, f"{name}_masks.png"), mk.astype(np.uint16))
        self.log_message("エクスポートが完了しました。")

    def export_summary_image(self):
        if not self.all_frames:
            self.log_message("エクスポートするデータがありません。"); return
        output_dir = self.get_params()["output_dir"]; os.makedirs(output_dir, exist_ok=True)
        base = os.path.splitext(os.path.basename(self.video_path))[0] if self.video_path else "result"
        out_path = os.path.join(output_dir, base + "_tracking_summary.png")
        self.app_state = "EXPORTING"; self.update_ui_state(); self.log_message("個体追跡サマリーを生成しています...")
        self.summary_thread = QThread(); self.summary_worker = SummaryExportWorker(self.all_frames, self.df, out_path)
        self.summary_worker.moveToThread(self.summary_thread)
        self.summary_thread.started.connect(self.summary_worker.run)
        self.summary_worker.finished.connect(self.on_summary_finished)
        self.summary_worker.progress.connect(lambda c, t: self.progress_bar.setValue(int(100 * c / max(1, t))))
        self.summary_worker.log_message.connect(self.log_message)
        self.summary_thread.start()

    def on_summary_finished(self, out_path):
        if out_path: self.log_message(f"サマリー画像を保存しました: {out_path}")
        if self.summary_thread:
            self.summary_thread.quit(); self.summary_thread.wait()
        self.app_state = "ANNOTATING"; self.update_ui_state()

    def export_overlay_video(self):
        if not self.all_frames:
            self.log_message("動画を出力できる解析データがありません。"); return
        out_path, _ = QFileDialog.getSaveFileName(self, "オーバーレイ動画の保存先", "", "Video (*.mp4 *.avi)")
        if not out_path: return
        fps = 10
        try:
            cap = cv2.VideoCapture(self.video_path) if self.video_path else None
            if cap is not None and cap.isOpened():
                vfps = cap.get(cv2.CAP_PROP_FPS)
                fps = vfps if vfps and vfps > 0 else fps
                cap.release()
        except Exception:
            pass
        self.app_state = "EXPORTING"; self.update_ui_state(); self.log_message("オーバーレイ動画を書き出しています...")
        self.overlay_thread = QThread()
        self.overlay_worker = OverlayVideoExportWorker(self.all_frames, self.all_masks, self.df, dict(self.CATEGORY_COLORS), out_path, fps=int(fps))
        self.overlay_worker.moveToThread(self.overlay_thread)
        self.overlay_thread.started.connect(self.overlay_worker.run)
        self.overlay_worker.finished.connect(self.on_overlay_finished)
        self.overlay_worker.progress.connect(lambda c, t: self.progress_bar.setValue(int(100 * c / max(1, t))))
        self.overlay_worker.log_message.connect(self.log_message)
        self.overlay_thread.start()

    def on_overlay_finished(self, out_path):
        if out_path: self.log_message(f"オーバーレイ動画を保存しました: {out_path}")
        if self.overlay_thread:
            self.overlay_thread.quit(); self.overlay_thread.wait()
        self.app_state = "ANNOTATING"; self.update_ui_state()

    def export_metrics(self, auto_only=False):
        if self.df.empty:
            if not auto_only:
                self.log_message("メトリクス出力: データが空です。")
            return
        out_dir = os.path.join(self.get_params()["output_dir"], "metrics")
        self.metrics_thread = QThread()
        cats = ["seed","fix","dead","debris","others"]
        self.metrics_worker = MetricsExportWorker(self.df.copy(), out_dir, cats)
        self.metrics_worker.moveToThread(self.metrics_thread)
        self.metrics_thread.started.connect(self.metrics_worker.run)
        self.metrics_worker.finished.connect(self.on_metrics_finished)
        self.metrics_worker.new_data.connect(self.on_metrics_new_data)
        self.metrics_worker.log_message.connect(self.log_message)
        self.metrics_thread.start()

    def on_metrics_finished(self, out_dir):
        if out_dir:
            self.log_message(f"メトリクスを出力しました: {out_dir}")
        if self.metrics_thread:
            self.metrics_thread.quit(); self.metrics_thread.wait()

        # 出力済みPNGがあればタブにも読み込む（保険）
        try:
            counts_png = os.path.join(out_dir, "counts_by_frame.png")
            if os.path.exists(counts_png):
                pix = QPixmap(counts_png)
                if not pix.isNull() and self.counts_plot_label:
                    self.counts_plot_label.setPixmap(pix.scaledToWidth(520, Qt.TransformationMode.SmoothTransformation))
            areas_png = os.path.join(out_dir, "area_by_frame.png")
            if os.path.exists(areas_png):
                pix = QPixmap(areas_png)
                if not pix.isNull() and self.areas_plot_label:
                    self.areas_plot_label.setPixmap(pix.scaledToWidth(520, Qt.TransformationMode.SmoothTransformation))
        except Exception as e:
            self.log_message(f"メトリクス画像読込エラー: {e}")

    def on_metrics_new_data(self, counts_df, areas_df):
        # UIに即時描画（ビデオパネルとは別タブ）
        try:
            if counts_df is not None and not counts_df.empty:
                fig = plt.figure(figsize=(7.0, 3.0))
                for c in counts_df.columns:
                    plt.plot(counts_df.index, counts_df[c], label=c)
                plt.xlabel("frame"); plt.ylabel("count"); plt.legend(); plt.tight_layout()
                canvas = self._mpl_to_qpixmap(fig)
                plt.close(fig)
                if self.counts_plot_label and canvas is not None:
                    self.counts_plot_label.setPixmap(canvas)
            if areas_df is not None and not areas_df.empty:
                fig2 = plt.figure(figsize=(7.0, 3.0))
                for c in areas_df.columns:
                    plt.plot(areas_df.index, areas_df[c], label=c)
                plt.xlabel("frame"); plt.ylabel("total area"); plt.legend(); plt.tight_layout()
                canvas2 = self._mpl_to_qpixmap(fig2)
                plt.close(fig2)
                if self.areas_plot_label and canvas2 is not None:
                    self.areas_plot_label.setPixmap(canvas2)
        except Exception as e:
            self.log_message(f"メトリクスUI描画エラー: {e}")

    # ---------------- ループ学習 ----------------
    def start_loop_learning(self):
        params = self.get_params()
        output_dir = params["output_dir"]
        base = os.path.splitext(os.path.basename(self.video_path))[0] if self.video_path else "dataset"
        csv_path = os.path.join(output_dir, base + "_manual_summary.csv")
        if not os.path.exists(csv_path):
            self.log_message(f"エラー: CSVが見つかりません。先に『変更をCSVに保存』してください: {csv_path}"); return

        data_root = os.path.join("retraining_data", base)
        if not os.path.isdir(data_root):
            self.log_message("エラー: 'retraining_data/<video_name>' が見つかりません。先に『再学習用にエクスポート』してください。"); return

        self.app_state = "RETRAINING"; self.update_ui_state()

        # 一時学習ディレクトリ
        tmp_root = os.path.join(os.path.expanduser("~"), "AppData", "Local", "Temp") if platform.system() == "Windows" else "/tmp"
        train_dir = os.path.join(tmp_root, "cellpose_train", base)
        models_dir = os.path.join(train_dir, "models"); os.makedirs(models_dir, exist_ok=True)

        imgs = sorted(glob.glob(os.path.join(data_root, "*_masks.png")))
        if not imgs: self.log_message("エラー: 再学習用マスクが見つかりません。"); return

        # クリーンコピー
        for f in glob.glob(os.path.join(train_dir, "*.png")):
            try: os.remove(f)
            except: pass
        for src_mask in imgs:
            src_img = src_mask.replace("_masks.png", ".png")
            if os.path.exists(src_img):
                shutil.copy2(src_img, os.path.join(train_dir, os.path.basename(src_img)))
                shutil.copy2(src_mask, os.path.join(train_dir, os.path.basename(src_mask)))
        self.log_message(f"学習前チェック: {len(imgs)}枚の画像 + マスクを確認しました。")

        mlp_params = {
            "max_epochs": self.spin_mlp_epochs.value(),
            "patience": self.spin_mlp_patience.value(),
            "batch_size": self.spin_mlp_batch.value(),
            "lr": self.dspin_mlp_lr.value(),
            "wd": self.dspin_mlp_wd.value()
        }

        seg_loops = self.spin_seg_loops.value(); clf_loops = self.spin_clf_loops.value()
        base_pretrained = self.seg_model_path if (self.seg_model_path and is_segmentation_weight(self.seg_model_path)) else "modelsam"

        run_root = ensure_dir(os.path.join("retraining_runs", base, datetime.now().strftime("%Y%m%d_%H%M%S")))
        allowed_frames = sorted(self.retraining_frame_indices) if self.retraining_frame_indices else None

        self.loop_learn_thread = QThread()
        self.loop_learn_worker = LoopLearningWorker(
            base_pretrained=base_pretrained,
            train_tmp_models_dir=models_dir,
            csv_path=csv_path,
            want_mlp=self.chk_train_mlp.isChecked(),
            mlp_params=mlp_params,
            seg_loops=seg_loops,
            clf_loops=clf_loops,
            run_dir=run_root,
            video_name=base,
            allowed_frames=allowed_frames,
            apply_bio_rules_on_training=True,
            use_circularity=params["use_circularity"],
            seed_circ_min=params["seed_circ_min"],
            fix_circ_max=params["fix_circ_max"],
            dead_circ_min=params["dead_circ_min"],
            use_fix_ar=params["use_fix_ar"],
            fix_ar_min=params["fix_ar_min"],
            fix_min_area=params["fix_min_area"],
            fix_max_area=params["fix_max_area"],
            dead_min_area=params["dead_min_area"],
            dead_max_area=params["dead_max_area"],
            area_seed_min=params["area_seed_min"],
            area_seed_max=params["area_seed_max"],
            dead_solidity_min=params["dead_solidity_min"],
            force_gpu=params["force_gpu"]
        )
        self.loop_learn_worker.moveToThread(self.loop_learn_thread)
        self.loop_learn_thread.started.connect(self.loop_learn_worker.run)
        self.loop_learn_worker.log_message.connect(self.log_message)
        self.loop_learn_worker.finished.connect(self.on_loop_learning_finished)
        self.loop_learn_thread.start()

    def on_loop_learning_finished(self, seg_model_path, classifier_path):
        if self.loop_learn_thread:
            self.loop_learn_thread.quit(); self.loop_learn_thread.wait()
            self.loop_learn_worker.deleteLater()
        if seg_model_path:
            self.seg_model_path = seg_model_path; self.lbl_seg_model.setText(f"セグ: {os.path.basename(seg_model_path)}")
        if classifier_path:
            self.classifier_path = classifier_path; self.lbl_clf_model.setText(f"分類器: {os.path.basename(classifier_path)}")
            self.use_trained_classifier_checkbox.setChecked(True)
        self.log_message("ループ学習完了。最新モデル/分類器を適用して再解析を開始します。")
        self.start_analysis()

    # ---------------- ヘルパ ----------------
    def widget_to_image_coords(self, pos):
        if self.video_label.original_pixmap is None: return None
        td = self.video_label.get_transform_details()
        if td is None: return None
        target_rect, pixmap_size = td
        if target_rect is None: return None
        if not target_rect.contains(pos.x(), pos.y()): return None
        rx = pos.x() - target_rect.left(); ry = pos.y() - target_rect.top()
        img_x = int((rx / target_rect.width()) * pixmap_size.width())
        img_y = int((ry / target_rect.height()) * pixmap_size.height())
        if 0 <= img_x < pixmap_size.width() and 0 <= img_y < pixmap_size.height(): return img_x, img_y
        return None

    def _enforce_irreversible_manual(self, track_id, frame_idx, new_cat):
        """
手動変更にも不可逆ルールを適用。
- seed→dead の直通は禁止（fix へクランプ）
- fix→dead は許可
- dead は固定
        """
        if track_id is None or track_id < 0:  # トラック不明なら新規と同等
            return "seed" if new_cat != "seed" else "seed"
        hist = self.df[(self.df["track_id"] == track_id) & (self.df["frame"] < frame_idx)].sort_values("frame")
        if hist.empty:  # 初回は seed 固定
            return "seed"
        last_cat = str(hist.iloc[-1]["category"])
        if last_cat == "dead": return "dead"
        if last_cat == "seed":
            if new_cat == "dead": return "fix"
            if new_cat == "fix":  return "fix"
            return "seed"
        if last_cat == "fix":
            if new_cat == "dead": return "dead"
            return "fix"
        return new_cat

    def redraw_current_frame(self):
        if not self.all_frames: return
        frame = self.all_frames[self.current_frame_index]
        masks = self.all_masks.get(self.current_frame_index, None)
        df = self.df if not self.df.empty else pd.DataFrame(columns=["frame"])
        annotated = frame.copy()
        if masks is not None and "frame" in df.columns:
            det = df[df["frame"] == self.current_frame_index]
            if not det.empty:
                uniq = set(np.unique(masks))
                for _, row in det.iterrows():
                    if "label" in row and row["label"] in uniq:
                        rgb = self.get_params()["colors"].get(row["category"], (255,255,255))
                        bgr = (rgb[2], rgb[1], rgb[0])
                        contours, _ = cv2.findContours((masks == row["label"]).astype(np.uint8),
                                                       cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                        if contours: cv2.drawContours(annotated, contours, -1, bgr, 1)  # 細線（ラベル描画無し）
        self.update_frame_display(annotated)

    def update_frame_display(self, frame_img):
        if frame_img is None: return
        if not frame_img.flags["C_CONTIGUOUS"]:
            frame_img = np.ascontiguousarray(frame_img)
        h, w, ch = frame_img.shape
        bytes_per_line = int(frame_img.strides[0])
        qt_img = QImage(frame_img.data, w, h, bytes_per_line, QImage.Format.Format_BGR888)
        self.video_label.set_pixmap(QPixmap.fromImage(qt_img), preserve_view=True)

    # 各種UI部品生成
    def create_slider_input(self, default_val, min_val, max_val, is_float=False):
        layout = QHBoxLayout()
        slider = QSlider(Qt.Orientation.Horizontal); slider.setRange(min_val, max_val); slider.setValue(default_val)
        edit = QLineEdit(str(default_val / 100.0) if is_float else str(default_val)); edit.setFixedWidth(70)
        if is_float:
            def on_slider(val): edit.setText(f"{val / 100.0:.2f}")
            def on_edit(text):
                try:
                    v = float(text)
                    v = max(min_val / 100.0, min(v, max_val / 100.0))
                    slider.setValue(int(v * 100))
                except Exception:
                    pass
        else:
            def on_slider(val): edit.setText(str(val))
            def on_edit(text):
                t = text.strip()
                if t.lstrip("-").isdigit():
                    v = int(t); v = max(min_val, min(v, max_val)); slider.setValue(v)
        slider.valueChanged.connect(on_slider); edit.textChanged.connect(on_edit)
        layout.addWidget(slider); layout.addWidget(edit)
        return {"layout": layout, "slider": slider, "input": edit}

    def create_param_checkbox(self, label, default_val, min_val, max_val, is_float=False):
        checkbox = QCheckBox(label); checkbox.setChecked(True)
        slider_input = self.create_slider_input(default_val, min_val, max_val, is_float)
        def set_enabled(chk):
            w0 = slider_input["layout"].itemAt(0).widget(); w1 = slider_input["layout"].itemAt(1).widget()
            w0.setEnabled(chk); w1.setEnabled(chk)
        checkbox.toggled.connect(set_enabled); set_enabled(True)
        return checkbox, slider_input

    def create_movement_param_checkbox(self, label, min_default, max_default):
        checkbox = QCheckBox(label); checkbox.setChecked(True)
        layout = QHBoxLayout()
        self.dead_min_dist_input = self.create_slider_input(min_default, 0, 50)
        self.dead_max_dist_input = self.create_slider_input(max_default, 10, 500)
        layout.addWidget(QLabel("Min:")); layout.addLayout(self.dead_min_dist_input["layout"])
        layout.addWidget(QLabel("Max:")); layout.addLayout(self.dead_max_dist_input["layout"])
        def set_enabled(chk):
            for w in [self.dead_min_dist_input["slider"], self.dead_min_dist_input["input"],
                      self.dead_max_dist_input["slider"], self.dead_max_dist_input["input"]]:
                w.setEnabled(chk)
        checkbox.toggled.connect(set_enabled); set_enabled(True)
        return checkbox, layout

    def _mpl_to_qpixmap(self, fig):
        try:
            import io
            buf = io.BytesIO()
            fig.canvas.draw()
            fig.savefig(buf, format="png", dpi=150, bbox_inches="tight")
            buf.seek(0)
            img_array = np.frombuffer(buf.getvalue(), dtype=np.uint8)
            img = cv2.imdecode(img_array, cv2.IMREAD_COLOR)
            if img is None:
                return None
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            h, w, ch = img.shape
            bytes_per_line = ch * w
            qimg = QImage(img.data, w, h, bytes_per_line, QImage.Format.Format_RGB888)
            return QPixmap.fromImage(qimg).scaledToWidth(520, Qt.TransformationMode.SmoothTransformation)
        except Exception:
            return None

    def log_message(self, msg):
        if self.log_display is not None:
            self.log_display.append(msg)
        print(msg)

    def toggle_classifier_usage(self, checked: bool):
        # 学習器を使うかどうかのUI。AnalysisWorker内でも「絶対使わない」フラグで尊重。
        # OFF の場合は enable_auto_classify（ルール）を自動ON推奨
        if not checked:
            if self.enable_auto_classify_checkbox is not None:
                self.enable_auto_classify_checkbox.setChecked(True)

    def get_params(self):
        return {
            "video_path": self.video_path,
            "output_dir": "manual_annotation_results",
            "seg_model_path": self.seg_model_path,
            "classifier_path": self.classifier_path,

            # 分類の使用可否
            "enable_auto_classify": self.enable_auto_classify_checkbox.isChecked(),
            "use_trained_classifier": self.use_trained_classifier_checkbox.isChecked(),

            "force_gpu": self.force_gpu_checkbox.isChecked(),

            "cell_diameter": self.cell_diameter_input["slider"].value(),
            "max_link_dist": self.max_link_dist_input["slider"].value(),
            "max_skip_frames": 3,

            # 形状/面積ゲート
            "use_circularity": self.use_circularity_checkbox.isChecked(),
            "seed_circ_min": self.seed_circ_input["slider"].value() / 100.0,
            "fix_circ_max":  self.fix_circ_input["slider"].value() / 100.0,
            "dead_circ_min": self.dead_circ_input["slider"].value() / 100.0,
            "dead_solidity_min": self.dead_solidity_input["slider"].value() / 100.0,
            "use_fix_ar": self.use_fix_ar_checkbox.isChecked(),
            "fix_ar_min": self.fix_ar_input["slider"].value() / 100.0,

            # 面積ウィンドウ
            "area_seed_min": self.area_seed_min_input["slider"].value(),
            "area_seed_max": self.area_seed_max_input["slider"].value(),
            "fix_min_area":  self.fix_min_area_input["slider"].value(),
            "fix_max_area":  self.fix_max_area_input["slider"].value(),
            "dead_min_area": self.dead_min_area_input["slider"].value(),
            "dead_max_area": self.dead_max_area_input["slider"].value(),

            # debris
            "area_debris_min": self.area_debris_min_input["slider"].value(),
            "debris_major_axis_min": self.debris_major_axis_min_input["slider"].value(),

            # Dead by movement（Fix静止促進）
            "use_movement_dist": self.movement_dist_checkbox.isChecked(),
            "dead_min_dist": self.dead_min_dist_input["slider"].value(),
            "dead_max_dist": self.dead_max_dist_input["slider"].value(),
            "dead_static_dist_max": self.dead_static_dist_input["slider"].value(),
            "dead_static_frames": self.dead_static_frames_input["slider"].value(),

            # Fix維持（ここが重要：AnalysisWorker が dead 昇格を抑止するのに使う）
            "fix_hold_frames": self.fix_hold_frames_input["slider"].value(),

            # Dead比率ヒント（初期のみ）
            "dead_ratio_override": self.dead_ratio_override_checkbox.isChecked(),
            "dead_ratio_threshold": self.dead_ratio_threshold_input["slider"].value() / 100.0,

            # fix 輝度補助
            "use_fix_intensity": self.use_fix_intensity_checkbox.isChecked(),
            "fix_contrast_min": self.fix_contrast_input["slider"].value() / 100.0,
            "fix_brightcore_min": self.fix_brightcore_input["slider"].value(),

            # 色
            "colors": dict(self.CATEGORY_COLORS),

            # Cellpose 詳細パラメータ（必要に応じて）
            "cp_cellprob": 0.0,
            "cp_flow_threshold": 0.4,
            "cp_min_size": 0
        }

    def add_frame_for_retraining(self):
        if self.all_frames:
            self.retraining_frame_indices.add(self.current_frame_index)
            self.update_retraining_frames_label()

    def clear_retraining_selection(self):
        self.retraining_frame_indices.clear(); self.update_retraining_frames_label()

    def update_retraining_frames_label(self):
        if not self.retraining_frame_indices:
            self.retraining_frames_label.setText("再学習フレーム: なし (全フレームが対象)")
        else:
            sorted_indices = sorted([i + 1 for i in self.retraining_frame_indices])
            self.retraining_frames_label.setText(f"再学習フレーム: {', '.join(map(str, sorted_indices))}")

    def closeEvent(self, event):
        try:
            self.stop_analysis()
            if self.loop_learn_thread and self.loop_learn_thread.isRunning():
                self.loop_learn_thread.quit(); self.loop_learn_thread.wait()
        except Exception:
            pass
        event.accept()

# ============================================================
# Part 4 / 4  エントリポイント
# ============================================================

def main():
    # 高DPI対応（PyQt6）
    try:
        from PyQt6.QtCore import QCoreApplication, Qt
        QCoreApplication.setAttribute(Qt.ApplicationAttribute.AA_EnableHighDpiScaling, True)
        QCoreApplication.setAttribute(Qt.ApplicationAttribute.AA_UseHighDpiPixmaps, True)
    except Exception:
        pass

    app = QApplication(sys.argv)

    # 例外ハンドラ（GUI上に表示）
    def _excepthook(exc_type, exc_value, exc_traceback):
        import traceback
        tb = ''.join(traceback.format_exception(exc_type, exc_value, exc_traceback))
        print(tb)
        try:
            QMessageBox.critical(None, "未処理のエラー", tb[:4000])
        except Exception:
            pass
        # 既定のハンドラにも渡す
        sys.__excepthook__(exc_type, exc_value, exc_traceback)

    sys.excepthook = _excepthook

    # ウェルカム表示
    try:
        print("\nWelcome to CellposeSAM")
        if torch.cuda.is_available():
            try:
                dev_name = torch.cuda.get_device_name(0)
                print(f"PyTorch device: GPU ({dev_name})")
            except Exception:
                print("PyTorch device: GPU")
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            print("PyTorch device: MPS (Apple Silicon)")
        else:
            print("PyTorch device: CPU")
    except Exception:
        pass

    window = MainWindow()
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
    