import sys, os
sys.path.append(os.path.abspath("."))

from src.database.connection import SessionLocal, init_db
from src.database import crud

def seed():
    db = SessionLocal()
    
    print("🌱 Seeding test data...")

    # Add test persons
    p1 = crud.create_person(db, full_name="Alice Mwangi", role="student",
                             student_number="STU001", department="Computer Science")
    p2 = crud.create_person(db, full_name="Brian Otieno", role="staff",
                             staff_number="STF001", department="Security")
    p3 = crud.create_person(db, full_name="Carol Njeri", role="student",
                             student_number="STU002", department="Engineering")

    # Add test cameras
    c1 = crud.create_camera(db, camera_name="Main Gate CAM-01",
                             building="Gate House", floor="G",
                             stream_url="0",
                             location_desc="Main entrance facing inward")
    c2 = crud.create_camera(db, camera_name="Library CAM-01",
                             building="Library Block", floor="1",
                             stream_url="rtsp://192.168.1.10:554/stream1",
                             location_desc="Library entrance")

    print(f"✅ Added persons: {p1.full_name}, {p2.full_name}, {p3.full_name}")
    print(f"✅ Added cameras: {c1.camera_name}, {c2.camera_name}")

    # Test a sighting log
    s1 = crud.create_sighting(db, person_id=p1.person_id,
                               camera_id=c1.camera_id,
                               confidence_score=0.97,
                               is_alert=False)
    print(f"✅ Logged sighting: {s1.sighting_id}")

    # Test audit log
    crud.log_action(db, action="SEED_TEST", success=True)
    print("✅ Audit log entry created")

    # Test search
    results = crud.get_person_by_name(db, "alice")
    print(f"✅ Search 'alice' returned: {[r.full_name for r in results]}")

    last = crud.get_last_seen(db, p1.person_id)
    print(f"✅ Last seen Alice: Camera={last.camera_id}, Score={last.confidence_score}")

    db.close()
    print("\n🎉 Database seeding complete!")

if __name__ == "__main__":
    seed()