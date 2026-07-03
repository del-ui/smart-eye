import cv2
import numpy as np
import os
import sys
from datetime import datetime
from pathlib import Path

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../../")))
from config.settings import (
    FACE_DETECTION_THRESHOLD,
    FACES_DIR,
    FRAME_SKIP
)


class FaceDetector:
    """
    Face detection engine using InsightFace RetinaFace model.
    Detects faces in frames, draws bounding boxes,
    and saves cropped face images to disk.
    """

    def __init__(self, confidence_threshold: float = FACE_DETECTION_THRESHOLD):
        self.confidence_threshold = confidence_threshold
        self.model = None
        self.frame_count = 0
        self._load_model()

    def _load_model(self):
        """Load InsightFace detection model."""
        try:
            from insightface.app import FaceAnalysis

            print("⏳ Loading face detection model...")
            self.model = FaceAnalysis(
                name="buffalo_sc",
                allowed_modules=["detection"],
                providers=["CPUExecutionProvider"]
            )
            # 640x640 — good for webcam / close-up faces
            self.model.prepare(ctx_id=0, det_size=(640, 640))

            # Second instance for large/group photos
            self.model_large = FaceAnalysis(
                name="buffalo_sc",
                allowed_modules=["detection"],
                providers=["CPUExecutionProvider"]
            )
            # 1280x1280 — catches small faces in wide shots
            self.model_large.prepare(ctx_id=0, det_size=(1280, 1280))

            print("✅ Face detection model loaded successfully.")
        except Exception as e:
            print(f"❌ Failed to load detection model: {e}")
            raise

    def detect(self, frame: np.ndarray) -> list:
        """
        Detect faces in a single frame.
        """
        if frame is None or frame.size == 0:
            return []

        try:
            faces = self.model.get(frame)
            detections = []

            for face in faces:
                confidence = float(face.det_score)
                if confidence < self.confidence_threshold:
                    continue

                bbox = face.bbox.astype(int).tolist()
                landmarks = (
                    face.kps.astype(int).tolist()
                    if face.kps is not None else []
                )

                detections.append({
                    "bbox": bbox,
                    "confidence": round(confidence, 4),
                    "landmarks": landmarks
                })

            return detections

        except Exception as e:
            print(f"⚠️ Detection error: {e}")
            return []
        
    
    def detect_webcam(self, frame: np.ndarray) -> list:

        if frame is None or frame.size == 0:
            return []

        try:
            faces = self.model.get(frame)
            detections = []

            for face in faces:
                confidence = float(face.det_score)

                # Lower bar for webcam — catches faces at angles/distance
                if confidence < 0.40:
                    continue

                bbox      = face.bbox.astype(int).tolist()
                landmarks = face.kps.astype(int).tolist() \
                            if face.kps is not None else []

                detections.append({
                    "bbox":       bbox,
                    "confidence": round(confidence, 4),
                    "landmarks":  landmarks
                })

            return detections

        except Exception as e:
            print(f"⚠️  Webcam detection error: {e}")
            return []
    

    def detect_image(self, frame: np.ndarray,
                     low_threshold: float = 0.40) -> list:
        """
        Detection optimized for static images and group photos.
        """
        if frame is None or frame.size == 0:
            return []

        h, w = frame.shape[:2]
        print(f"🔍 Image size: {w}x{h}px")

        max_dim = 1920
        scale = 1.0

        if max(h, w) > max_dim:
            scale = max_dim / max(h, w)
            new_w = int(w * scale)
            new_h = int(h * scale)
            frame = cv2.resize(frame, (new_w, new_h))
            print(f"📐 Resized to {new_w}x{new_h} for detection")

        all_detections = []
        seen_boxes = []

        for model_name, model in [
            ("640", self.model),
            ("1280", self.model_large)
        ]:
            try:
                faces = model.get(frame)
                count = 0

                for face in faces:
                    conf = float(face.det_score)

                    if conf < low_threshold:
                        continue

                    bbox = face.bbox.astype(int).tolist()

                    is_duplicate = False

                    for seen in seen_boxes:
                        if self._boxes_overlap(bbox, seen):
                            is_duplicate = True
                            break

                    if is_duplicate:
                        continue

                    if scale != 1.0:
                        bbox = [int(v / scale) for v in bbox]

                    landmarks = []

                    if face.kps is not None:
                        lm = face.kps.astype(int).tolist()

                        if scale != 1.0:
                            landmarks = [
                                [int(p[0] / scale), int(p[1] / scale)]
                                for p in lm
                            ]
                        else:
                            landmarks = lm

                    all_detections.append({
                        "bbox": bbox,
                        "confidence": round(conf, 4),
                        "landmarks": landmarks
                    })

                    seen_boxes.append(bbox)
                    count += 1

                print(f"Model {model_name}: {count} face(s)")

            except Exception as e:
                print(f"⚠️ Model {model_name} error: {e}")

        print(f"✅ Total faces found: {len(all_detections)}")
        return all_detections

    def _boxes_overlap(self, box1, box2, threshold=0.5):
        """
        Compute IoU between two boxes.
        """
        x1 = max(box1[0], box2[0])
        y1 = max(box1[1], box2[1])
        x2 = min(box1[2], box2[2])
        y2 = min(box1[3], box2[3])

        intersection = max(0, x2 - x1) * max(0, y2 - y1)

        if intersection == 0:
            return False

        area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
        area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])

        union = area1 + area2 - intersection

        if union <= 0:
            return False

        return (intersection / union) > threshold
        


    def draw_detections(self, frame: np.ndarray, detections: list,
                        label: str = None) -> np.ndarray:
        """
        Draw bounding boxes and confidence scores on frame.

        Args:
            frame:      original BGR frame
            detections: output from detect()
            label:      optional name to show (for recognized faces)

        Returns:
            Annotated frame
        """
        output = frame.copy()

        for det in detections:
            x1, y1, x2, y2 = det["bbox"]
            confidence = det["confidence"]
            landmarks = det.get("landmarks", [])

            # ── Bounding box ─────────────────────────
            color = (0, 255, 0)   # green
            cv2.rectangle(output, (x1, y1), (x2, y2), color, 2)

            # ── Confidence label ─────────────────────
            display_label = label if label else f"{confidence:.2%}"
            label_bg_y = y1 - 10 if y1 - 10 > 10 else y1 + 20
            cv2.putText(
                output, display_label,
                (x1, label_bg_y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                color, 2
            )

            # ── Landmarks (5 keypoints) ───────────────
            for point in landmarks:
                cv2.circle(output, tuple(point), 2, (0, 0, 255), -1)

        # ── Frame info overlay ────────────────────────
        face_count = len(detections)
        timestamp  = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        cv2.putText(output, f"Faces: {face_count}", (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
        cv2.putText(output, timestamp, (10, 55),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

        return output

    def crop_face(self, frame: np.ndarray, bbox: list,
                  padding: int = 20) -> np.ndarray:
        """
        Crop a single face from the frame with padding.

        Args:
            frame:   full BGR frame
            bbox:    [x1, y1, x2, y2]
            padding: pixels to expand around the face box

        Returns:
            Cropped face image or None
        """
        h, w = frame.shape[:2]
        x1, y1, x2, y2 = bbox

        # Apply padding (clamped to frame boundaries)
        x1 = max(0, x1 - padding)
        y1 = max(0, y1 - padding)
        x2 = min(w, x2 + padding)
        y2 = min(h, y2 + padding)

        crop = frame[y1:y2, x1:x2]
        return crop if crop.size > 0 else None

    def save_face_crop(self, crop: np.ndarray,
                       person_id: str = "unknown",
                       camera_id: str = "cam0") -> str:
        """
        Save a cropped face image to disk.

        Returns:
            File path of saved image
        """
        if crop is None:
            return None

        # Build save path: data/faces/<person_id>/
        save_dir = Path(FACES_DIR) / person_id
        save_dir.mkdir(parents=True, exist_ok=True)

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        filename  = f"{camera_id}_{timestamp}.jpg"
        filepath  = save_dir / filename

        cv2.imwrite(str(filepath), crop)
        return str(filepath)

    def should_process_frame(self) -> bool:
        """
        Frame skip logic — only process every Nth frame
        to reduce CPU/GPU load on live streams.
        """
        self.frame_count += 1
        return (self.frame_count % FRAME_SKIP) == 0