import cv2
import time
import threading
import os
import sys
import numpy as np
from datetime import datetime

sys.path.append(os.path.abspath(
    os.path.join(os.path.dirname(__file__), "../../")))

from src.detection.camera_stream import CameraStream
from src.detection.face_detector import FaceDetector
from src.recognition.face_recognizer import FaceRecognizer
from src.database.connection import SessionLocal
from src.database import crud


class MultiCameraProcessor:
    """
    Processes multiple camera streams simultaneously.
    Each camera runs detection + recognition in its own thread.
    Sightings are logged to the database automatically.
    """

    def __init__(self, recognition_interval: float = 0.5,
                 sighting_cooldown: int = 30):
        """
        Args:
            recognition_interval: seconds between recognition runs per camera
            sighting_cooldown:    seconds before re-logging same person
                                  on same camera (avoid DB spam)
        """
        self.recognition_interval = recognition_interval
        self.sighting_cooldown    = sighting_cooldown

        self.detector   = FaceDetector(confidence_threshold=0.45)
        self.recognizer = FaceRecognizer()

        self.streams    = {}       # camera_id → CameraStream
        self.results    = {}       # camera_id → latest detections+labels
        self.locks      = {}       # camera_id → threading.Lock
        self.threads    = {}       # camera_id → processing thread
        self.running    = False

        # Track last sighting time per (person_id, camera_id)
        self.last_sighting = {}

        # Load registered embeddings once
        self._reload_embeddings()

    def _reload_embeddings(self):
        """Load all registered face embeddings from DB."""
        db = SessionLocal()
        try:
            self.registered = self.recognizer.load_all_embeddings_from_db(db)
            print(f"👥 Loaded {len(self.registered)} registered person(s).")
        finally:
            db.close()

    def add_camera(self, camera_id: str, stream_source,
                   camera_name: str = "Camera") -> bool:
        """
        Add and start a camera stream.

        Args:
            camera_id:     DB camera UUID or any unique string
            stream_source: webcam index (0,1) or RTSP URL
            camera_name:   display label
        """
        stream = CameraStream(camera_id, stream_source, camera_name)
        if not stream.start():
            return False

        self.streams[camera_id] = stream
        self.results[camera_id] = {"detections": [], "labels": []}
        self.locks[camera_id]   = threading.Lock()
        return True

    def start(self):
        """Start processing threads for all cameras."""
        if not self.streams:
            print("❌ No cameras added.")
            return

        self.running = True
        for camera_id in self.streams:
            t = threading.Thread(
                target=self._process_camera,
                args=(camera_id,),
                daemon=True,
                name=f"proc_{camera_id}"
            )
            self.threads[camera_id] = t
            t.start()
            print(f"🚀 Processing started: "
                  f"{self.streams[camera_id].camera_name}")

    def _process_camera(self, camera_id: str):
        """
        Per-camera processing loop running in its own thread.
        Runs detection + recognition at set interval.
        """
        stream    = self.streams[camera_id]
        last_time = 0

        while self.running:
            ret, frame = stream.read()
            if not ret or frame is None:
                time.sleep(0.05)
                continue

            now = time.time()
            if (now - last_time) < self.recognition_interval:
                time.sleep(0.01)
                continue

            last_time  = now
            detections = self.detector.detect(frame)
            labels     = []

            for det in detections:
                embedding = self.recognizer.get_embedding(
                    frame, bbox=det["bbox"]
                )
                result = self.recognizer.match(embedding, self.registered)

                if result and result["matched"]:
                    label = (f"{result['full_name']} "
                             f"{result['similarity']:.0%}")
                    color = (0, 255, 0)

                    # Log sighting to DB (with cooldown)
                    self._log_sighting(
                        person_id=result["person_id"],
                        camera_id=camera_id,
                        confidence=result["similarity"],
                        frame=frame,
                        bbox=det["bbox"]
                    )
                else:
                    sim   = result["similarity"] if result else 0.0
                    label = f"Unknown {sim:.0%}"
                    color = (0, 0, 255)

                labels.append({"label": label, "color": color})

            # Thread-safe result update
            with self.locks[camera_id]:
                self.results[camera_id] = {
                    "detections": detections,
                    "labels":     labels,
                    "frame":      frame,
                    "timestamp":  datetime.now().strftime("%H:%M:%S"),
                    "fps":        stream.fps
                }

    def _log_sighting(self, person_id: str, camera_id: str,
                      confidence: float, frame: np.ndarray,
                      bbox: list):
        """Log a sighting to DB, respecting cooldown period."""
        key     = f"{person_id}_{camera_id}"
        now     = time.time()
        last    = self.last_sighting.get(key, 0)

        if (now - last) < self.sighting_cooldown:
            return   # too soon — skip

        self.last_sighting[key] = now

        # Save face snapshot
        crop     = self.detector.crop_face(frame, bbox)
        snapshot = self.detector.save_face_crop(
            crop, person_id=person_id, camera_id=camera_id
        )

        # Write to DB in background to not block processing
        def _write():
            db = SessionLocal()
            try:
                crud.create_sighting(
                    db,
                    person_id=person_id,
                    camera_id=camera_id,
                    confidence_score=confidence,
                    snapshot_path=snapshot
                )
            finally:
                db.close()

        threading.Thread(target=_write, daemon=True).start()
        print(f"📍 Sighting logged — person: {person_id[:8]}... "
              f"cam: {camera_id[:8]}... conf: {confidence:.0%}")

    def get_display_frame(self, camera_id: str) -> np.ndarray:
        """
        Get annotated frame for a specific camera.
        Draws boxes, labels, camera name, FPS overlay.
        """
        with self.locks[camera_id]:
            data = self.results.get(camera_id, {})

        if not data or "frame" not in data:
            # Return a black placeholder frame
            placeholder = np.zeros((360, 640, 3), dtype=np.uint8)
            cv2.putText(placeholder, "No Signal",
                        (220, 180), cv2.FONT_HERSHEY_SIMPLEX,
                        1.0, (100, 100, 100), 2)
            return placeholder

        frame      = data["frame"].copy()
        detections = data.get("detections", [])
        labels     = data.get("labels", [])
        timestamp  = data.get("timestamp", "")
        fps        = data.get("fps", 0)
        cam_name   = self.streams[camera_id].camera_name

        # Draw detections
        for det, lbl in zip(detections, labels):
            x1, y1, x2, y2 = det["bbox"]
            color = lbl["color"]
            label = lbl["label"]

            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

            # Smart label placement
            fh, fw = frame.shape[:2]
            label_x = max(5, min(x1, fw - 200))
            label_y = y2 + 30 if y2 + 40 < fh else y1 - 10

            (tw, th), _ = cv2.getTextSize(
                label, cv2.FONT_HERSHEY_SIMPLEX, 0.65, 2
            )
            cv2.rectangle(frame,
                          (label_x - 2, label_y - th - 4),
                          (label_x + tw + 4, label_y + 4),
                          (0, 0, 0), -1)
            cv2.putText(frame, label,
                        (label_x, label_y),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.65, color, 2)

        # Camera info bar at top
        bar_h = 35
        cv2.rectangle(frame, (0, 0), (frame.shape[1], bar_h),
                      (30, 30, 30), -1)
        cv2.putText(frame, f"{cam_name}  |  {timestamp}  |  FPS:{fps}",
                    (8, 24), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, (255, 255, 255), 1)

        return frame

    def stop(self):
        """Stop all streams and processing threads."""
        print("\n🛑 Stopping all cameras...")
        self.running = False
        for stream in self.streams.values():
            stream.stop()
        print("✅ All cameras stopped.")