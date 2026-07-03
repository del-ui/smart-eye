import sys, os
sys.path.append(os.path.abspath("."))

import cv2
import time
import numpy as np
from src.detection.face_detector import FaceDetector
from src.recognition.face_recognizer import FaceRecognizer
from src.database.connection import SessionLocal


def run_recognition_test():
    detector   = FaceDetector(confidence_threshold=0.45)
    recognizer = FaceRecognizer()

    # ── Step 1: Load embeddings from DB ──────────────────
    db = SessionLocal()
    registered = recognizer.load_all_embeddings_from_db(db)
    db.close()

    print(f"\n📋 Registered persons loaded: {len(registered)}")
    for r in registered:
        print(f"   → {r['full_name']} | ID: {r['person_id']} | "
              f"Embedding shape: {r['embedding'].shape}")

    if not registered:
        print("❌ No registered persons — run register_person.py first")
        return

    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    cap.set(cv2.CAP_PROP_BUFFERSIZE,   1)

    last_detections = []
    last_labels     = []
    last_time       = 0
    interval        = 0.15
    frame_num       = 0

    print("\n✅ Running — press Q to quit\n")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_num += 1
        now = time.time()

        if (now - last_time) >= interval:
            detections = detector.detect(frame)
            labels     = []

            print(f"[Frame {frame_num}] Faces detected: {len(detections)}")

            for i, det in enumerate(detections):
                # ── Crop ─────────────────────────────────
                crop = detector.crop_face(frame, det["bbox"], padding=10)
                print(f"  Face {i+1}: bbox={det['bbox']} "
                      f"crop_shape={crop.shape if crop is not None else 'NONE'}")

                if crop is None or crop.size == 0:
                    print(f"  ⚠️  Empty crop — skipping")
                    labels.append({"label": "Bad Crop", "color": (0, 165, 255)})
                    continue

                # ── Embedding ─────────────────────────────
                # Pass full frame + bbox so recognizer crops with proper padding
                embedding = recognizer.get_embedding(frame, bbox=det["bbox"])
                print(f"  Embedding: {'shape=' + str(embedding.shape) if embedding is not None else 'NONE'}")

                if embedding is None:
                    print(f"  ⚠️  No embedding generated")
                    labels.append({"label": "No Embed", "color": (0, 165, 255)})
                    continue

                # ── Match ─────────────────────────────────
                result = recognizer.match(embedding, registered)
                print(f"  Match result: {result}")

                if result and result["matched"]:
                    label = f"{result['full_name']} {result['similarity']:.0%}"
                    color = (0, 255, 0)
                else:
                    sim   = result['similarity'] if result else 0
                    label = f"Unknown {sim:.0%}"
                    color = (0, 0, 255)

                print(f"  Label: '{label}'\n")
                labels.append({"label": label, "color": color})

            last_detections = detections
            last_labels     = labels
            last_time       = now

        # ── Draw ──────────────────────────────────────────
        output = frame.copy()

        for det, lbl in zip(last_detections, last_labels):
            x1, y1, x2, y2 = det["bbox"]
            color = lbl["color"]
            label = lbl["label"]

            # Box
            cv2.rectangle(output, (x1, y1), (x2, y2), color, 2)

            # Label position — below box to guarantee visibility
            label_x = max(5, x1)
            label_y = y2 + 30   # always BELOW the face box

            # Black background
            (tw, th), _ = cv2.getTextSize(
                label, cv2.FONT_HERSHEY_SIMPLEX, 0.75, 2
            )

            # Clamp label position inside frame boundaries
            frame_h, frame_w = output.shape[:2]
            label_x = max(5, min(label_x, frame_w - tw - 10))
            label_y = max(th + 10, min(label_y, frame_h - 10))

            cv2.rectangle(output,
                          (label_x - 2, label_y - th - 5),
                          (label_x + tw + 5, label_y + 5),
                          (0, 0, 0), -1)

            cv2.putText(output, label,
                        (label_x, label_y),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.75, color, 2)

        cv2.imshow("Smart Eye — Debug Recognition", output)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    run_recognition_test()