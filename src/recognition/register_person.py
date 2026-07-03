import sys, os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../../")))

import cv2
from src.recognition.face_recognizer import FaceRecognizer
from src.database.connection import SessionLocal
from src.database import crud


def register_from_webcam(full_name: str, role: str = "student",
                         student_number: str = None,
                         staff_number: str   = None,
                         department: str     = None):
    """
    Register a new person using the webcam.
    Captures 5 face samples, averages embeddings for robustness,
    saves to database and disk.
    """
    print(f"\n👤 Registering: {full_name}")
    print("   Look at the camera. Press SPACE to capture | Q to cancel\n")

    recognizer = FaceRecognizer()
    cap        = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("❌ Cannot open webcam.")
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    samples       = []   # collected embeddings
    required      = 5    # samples needed
    saved_path    = None

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Live detection feedback
        faces = recognizer.model.get(frame)
        display = frame.copy()

        for face in faces:
            bbox = face.bbox.astype(int)
            cv2.rectangle(display,
                          (bbox[0], bbox[1]),
                          (bbox[2], bbox[3]),
                          (0, 255, 0), 2)

        # Progress bar
        progress = f"Samples: {len(samples)}/{required}"
        cv2.putText(display, progress,
                    (10, 40), cv2.FONT_HERSHEY_SIMPLEX,
                    1.0, (0, 255, 255), 2)
        cv2.putText(display, "SPACE = Capture  |  Q = Cancel",
                    (10, display.shape[0] - 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                    (180, 180, 180), 1)
        cv2.putText(display, f"Registering: {full_name}",
                    (10, 80), cv2.FONT_HERSHEY_SIMPLEX,
                    0.8, (255, 255, 0), 2)

        cv2.imshow("Smart Eye — Register Person", display)
        key = cv2.waitKey(1) & 0xFF

        # Q — cancel
        if key == ord("q"):
            print("❌ Registration cancelled.")
            cap.release()
            cv2.destroyAllWindows()
            return

        # SPACE — capture sample
        if key == ord(" "):
            # Get the bbox from the detected face
            detected_faces = recognizer.model.get(frame)
            if detected_faces:
                best = max(detected_faces, key=lambda f: f.det_score)
                bbox = best.bbox.astype(int).tolist()
                embedding = recognizer.get_embedding(frame, bbox=bbox)
            else:
                embedding = None
            if embedding is not None:
                samples.append(embedding)
                print(f"📸 Sample {len(samples)}/{required} captured")

                # Flash green border feedback
                green_border = display.copy()
                cv2.rectangle(green_border, (0, 0),
                              (display.shape[1], display.shape[0]),
                              (0, 255, 0), 15)
                cv2.imshow("Smart Eye — Register Person", green_border)
                cv2.waitKey(200)
            else:
                print("⚠️  No face detected — try again")

            # Save a photo on first capture
            if len(samples) == 1:
                from src.detection.face_detector import FaceDetector
                detector   = FaceDetector()
                detections = detector.detect(frame)
                if detections:
                    crop = detector.crop_face(frame, detections[0]["bbox"])
                    saved_path = detector.save_face_crop(
                        crop,
                        person_id=full_name.replace(" ", "_").lower(),
                        camera_id="registration"
                    )

        # Done — save to DB
        if len(samples) >= required:
            print(f"\n✅ {required} samples collected — saving to database...")
            break

    cap.release()
    cv2.destroyAllWindows()

    if len(samples) < required:
        print("❌ Not enough samples collected.")
        return

    # Average all embeddings for a robust representation
    import numpy as np
    avg_embedding = np.mean(samples, axis=0)
    avg_embedding = avg_embedding / np.linalg.norm(avg_embedding)

    # Save to database
    db = SessionLocal()
    try:
        # Create person record
        person = crud.create_person(
            db,
            full_name=full_name,
            role=role,
            student_number=student_number,
            staff_number=staff_number,
            department=department,
            photograph_path=saved_path
        )
        print(f"✅ Person created: {person.person_id}")

        # Save embedding to DB
        recognizer.save_embedding_to_db(
            db,
            person_id=person.person_id,
            embedding=avg_embedding,
            quality_score=0.95
        )

        # Also save to disk as cache
        recognizer.save_embedding_to_file(avg_embedding, person.person_id)

        print(f"\n🎉 {full_name} registered successfully!")
        print(f"   Person ID : {person.person_id}")
        print(f"   Photo     : {saved_path}")
        print(f"   Embedding : 512-dim vector saved to DB + disk")

    finally:
        db.close()


if __name__ == "__main__":
    # Edit these details before running
    register_from_webcam(
        full_name      = "Your Name Here",
        role           = "student",
        student_number = "STU003",
        department     = "Computer Science"
    )