from sqlalchemy.orm import Session
from sqlalchemy import desc
from src.database.models import Person, FaceEmbedding, Camera, Sighting, AccessLog, SystemUser
from datetime import datetime


# ── PERSONS ──────────────────────────────

def create_person(db: Session, full_name: str, role: str = "student",
                  student_number: str = None, staff_number: str = None,
                  department: str = None, email: str = None,
                  photograph_path: str = None, notes: str = None):
    person = Person(
        full_name=full_name,
        role=role,
        student_number=student_number,
        staff_number=staff_number,
        department=department,
        email=email,
        photograph_path=photograph_path,
        notes=notes
    )
    db.add(person)
    db.commit()
    db.refresh(person)
    return person


def get_person_by_id(db: Session, person_id: str):
    return db.query(Person).filter(Person.person_id == person_id).first()


def get_person_by_name(db: Session, name: str):
    return db.query(Person).filter(
        Person.full_name.ilike(f"%{name}%"),
        Person.is_active == True
    ).all()


def get_all_persons(db: Session, limit: int = 100):
    return db.query(Person).filter(Person.is_active == True).limit(limit).all()


# ── CAMERAS ──────────────────────────────

def create_camera(db: Session, camera_name: str, building: str = None,
                  stream_url: str = None, floor: str = None,
                  location_desc: str = None, gps_lat: float = None,
                  gps_lng: float = None):
    camera = Camera(
        camera_name=camera_name,
        building=building,
        floor=floor,
        location_desc=location_desc,
        stream_url=stream_url,
        gps_lat=gps_lat,
        gps_lng=gps_lng
    )
    db.add(camera)
    db.commit()
    db.refresh(camera)
    return camera


def get_all_cameras(db: Session):
    return db.query(Camera).filter(Camera.is_active == True).all()


def get_camera_by_id(db: Session, camera_id: str):
    return db.query(Camera).filter(Camera.camera_id == camera_id).first()


# ── SIGHTINGS ─────────────────────────────

def create_sighting(db: Session, person_id: str, camera_id: str,
                    confidence_score: float, snapshot_path: str = None,
                    is_alert: bool = False):
    sighting = Sighting(
        person_id=person_id,
        camera_id=camera_id,
        confidence_score=confidence_score,
        snapshot_path=snapshot_path,
        is_alert=is_alert
    )
    db.add(sighting)
    db.commit()
    db.refresh(sighting)
    return sighting


def get_sightings_by_person(db: Session, person_id: str, limit: int = 50):
    return db.query(Sighting).filter(
        Sighting.person_id == person_id
    ).order_by(desc(Sighting.timestamp)).limit(limit).all()


def get_last_seen(db: Session, person_id: str):
    return db.query(Sighting).filter(
        Sighting.person_id == person_id
    ).order_by(desc(Sighting.timestamp)).first()


# ── ACCESS LOGS ───────────────────────────

def log_action(db: Session, action: str, user_id: str = None,
               search_query: str = None, target_person_id: str = None,
               ip_address: str = None, success: bool = True):
    log = AccessLog(
        user_id=user_id,
        action_performed=action,
        search_query=search_query,
        target_person_id=target_person_id,
        ip_address=ip_address,
        success=success
    )
    db.add(log)
    db.commit()
    return log