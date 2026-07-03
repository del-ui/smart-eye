import sys, os
sys.path.append(os.path.abspath("."))

import cv2
from src.detection.face_detector import FaceDetector


def test_on_image(image_path: str):
    if not os.path.exists(image_path):
        print(f"❌ Image not found: {image_path}")
        return

    print(f"\n🖼️  Testing image: {image_path}")
    detector = FaceDetector()

    frame = cv2.imread(image_path)
    if frame is None:
        print("❌ Could not read image. Check the file path/format.")
        return

    # Use detect_image() instead of detect() for static photos
    detections = detector.detect_image(frame, low_threshold=0.40)

    print(f"\n📊 Results:")
    print(f"   Faces detected: {len(detections)}")

    for i, det in enumerate(detections):
        print(f"   Face {i+1}: confidence={det['confidence']:.2%}  bbox={det['bbox']}")
        crop = detector.crop_face(frame, det["bbox"])
        path = detector.save_face_crop(
            crop,
            person_id="image_test",
            camera_id="static"
        )
        print(f"   Saved: {path}")

    # Draw and show result
    annotated = detector.draw_detections(frame, detections)

    # Resize window if image is too large to fit screen
    h, w = annotated.shape[:2]
    if w > 1400:
        scale     = 1400 / w
        annotated = cv2.resize(annotated, (1400, int(h * scale)))

    cv2.imshow(f"Detection — {len(detections)} face(s) found", annotated)
    print("\n⌨️  Press any key in the image window to close.")
    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else "data/samples/test.jpg"
    test_on_image(path)