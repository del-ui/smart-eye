import sys, os
sys.path.append(os.path.abspath("."))

import cv2
from src.detection.face_detector import FaceDetector


def run_webcam_test():
    """
    Live webcam face detection test.
    Press Q to quit, S to save a face crop.
    """
    print("🎥 Starting webcam face detection test...")
    print("   Controls: [Q] Quit  |  [S] Save face crop")

    detector = FaceDetector()
    cap = cv2.VideoCapture(0)   # 0 = default webcam

    if not cap.isOpened():
        print("❌ Cannot open webcam. Check your camera connection.")
        return

    # Set resolution
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    saved_count = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            print("⚠️  Failed to read frame.")
            break

        # Run detection on every Nth frame (frame skipping)
        detections = []
        if detector.should_process_frame():
            detections = detector.detect(frame)

        # Draw results on every frame (smooth display)
        annotated = detector.draw_detections(frame, detections)

        # Show FPS hint
        cv2.putText(annotated, "Press S to save | Q to quit",
                    (10, annotated.shape[0] - 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 180, 180), 1)

        cv2.imshow("Smart Eye — Face Detection", annotated)

        key = cv2.waitKey(1) & 0xFF

        # Q — quit
        if key == ord("q"):
            print("👋 Quitting detection test.")
            break

        # S — save face crops for all detected faces
        if key == ord("s") and detections:
            for i, det in enumerate(detections):
                crop = detector.crop_face(frame, det["bbox"])
                path = detector.save_face_crop(
                    crop,
                    person_id="test_person",
                    camera_id="webcam_0"
                )
                if path:
                    saved_count += 1
                    print(f"💾 Saved face crop #{saved_count}: {path}")

    cap.release()
    cv2.destroyAllWindows()
    print(f"\n✅ Detection test complete. Total crops saved: {saved_count}")


if __name__ == "__main__":
    run_webcam_test()