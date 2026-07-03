from sqlalchemy import (
    Column, String, Integer, Float, DateTime, 
    ForeignKey, Text, LargeBinary, Boolean
)
from sqlalchemy.orm import declarative_base, relationship
from sqlalchemy.dialects.postgresql import ARRAY
from datetime import datetime
import uuid

Base = declarative_base()

def generate_uuid():
    return str(uuid.uuid4())


# ─────────────────────────────────────────
# PERSONS TABLE
# Stores all registered identities
# ─────────────────────────────────────────
class Person(Base):
    __tablename__ = "persons"

    person_id       = Column(String, primary_key=True, default=generate_uuid)
    full_name       = Column(String(100), nullable=False)
    student_number  = Column(String(50), unique=True, nullable=True)
    staff_number    = Column(String(50), unique=True, nullable=True)
    department      = Column(String(100), nullable=True)
    email           = Column(String(100), nullable=True)
    role            = Column(String(20), default="student")  # student | staff | visitor
    photograph_path = Column(String(255), nullable=True)
    is_active       = Column(Boolean, default=True)
    registration_date = Column(DateTime, default=datetime.utcnow)
    notes           = Column(Text, nullable=True)

    # Relationships
    embeddings = relationship("FaceEmbedding", back_populates="person", cascade="all, delete")
    sightings  = relationship("Sighting", back_populates="person", cascade="all, delete")

    def __repr__(self):
        return f"<Person {self.full_name} ({self.role})>"


# ─────────────────────────────────────────
# FACE EMBEDDINGS TABLE
# Stores biometric vectors per person
# ─────────────────────────────────────────
class FaceEmbedding(Base):
    __tablename__ = "face_embeddings"

    embedding_id    = Column(String, primary_key=True, default=generate_uuid)
    person_id       = Column(String, ForeignKey("persons.person_id"), nullable=False)
    embedding_vector = Column(Text, nullable=False)   # stored as JSON string
    quality_score   = Column(Float, default=0.0)
    model_used      = Column(String(50), default="insightface")
    created_at      = Column(DateTime, default=datetime.utcnow)

    # Relationship
    person = relationship("Person", back_populates="embeddings")

    def __repr__(self):
        return f"<FaceEmbedding person={self.person_id} quality={self.quality_score}>"


# ─────────────────────────────────────────
# CAMERAS TABLE
# Stores camera metadata and locations
# ─────────────────────────────────────────
class Camera(Base):
    __tablename__ = "cameras"

    camera_id    = Column(String, primary_key=True, default=generate_uuid)
    camera_name  = Column(String(100), nullable=False)
    building     = Column(String(100), nullable=True)
    floor        = Column(String(20), nullable=True)
    location_desc = Column(String(200), nullable=True)
    gps_lat      = Column(Float, nullable=True)
    gps_lng      = Column(Float, nullable=True)
    stream_url   = Column(String(255), nullable=True)   # RTSP URL or 0 for webcam
    is_active    = Column(Boolean, default=True)
    added_at     = Column(DateTime, default=datetime.utcnow)

    # Relationship
    sightings = relationship("Sighting", back_populates="camera")

    def __repr__(self):
        return f"<Camera {self.camera_name} @ {self.building}>"


# ─────────────────────────────────────────
# SIGHTINGS TABLE
# Every time a person is detected on a camera
# ─────────────────────────────────────────
class Sighting(Base):
    __tablename__ = "sightings"

    sighting_id      = Column(String, primary_key=True, default=generate_uuid)
    person_id        = Column(String, ForeignKey("persons.person_id"), nullable=False)
    camera_id        = Column(String, ForeignKey("cameras.camera_id"), nullable=False)
    timestamp        = Column(DateTime, default=datetime.utcnow)
    confidence_score = Column(Float, nullable=False)
    snapshot_path    = Column(String(255), nullable=True)  # saved face crop image
    is_alert         = Column(Boolean, default=False)      # flagged sighting

    # Relationships
    person = relationship("Person", back_populates="sightings")
    camera = relationship("Camera", back_populates="sightings")

    def __repr__(self):
        return f"<Sighting person={self.person_id} cam={self.camera_id} @ {self.timestamp}>"


# ─────────────────────────────────────────
# USERS TABLE
# Operators who log into the dashboard
# ─────────────────────────────────────────
class SystemUser(Base):
    __tablename__ = "system_users"

    user_id      = Column(String, primary_key=True, default=generate_uuid)
    username     = Column(String(50), unique=True, nullable=False)
    password_hash = Column(String(255), nullable=False)
    full_name    = Column(String(100), nullable=True)
    role         = Column(String(20), default="operator")  # admin | operator | viewer
    is_active    = Column(Boolean, default=True)
    created_at   = Column(DateTime, default=datetime.utcnow)
    last_login   = Column(DateTime, nullable=True)

    # Relationship
    access_logs = relationship("AccessLog", back_populates="user")

    def __repr__(self):
        return f"<SystemUser {self.username} ({self.role})>"


# ─────────────────────────────────────────
# ACCESS LOGS TABLE
# Audit trail of all operator actions
# ─────────────────────────────────────────
class AccessLog(Base):
    __tablename__ = "access_logs"

    log_id          = Column(String, primary_key=True, default=generate_uuid)
    user_id         = Column(String, ForeignKey("system_users.user_id"), nullable=True)
    action_performed = Column(String(100), nullable=False)
    search_query    = Column(String(255), nullable=True)
    target_person_id = Column(String, nullable=True)
    ip_address      = Column(String(50), nullable=True)
    timestamp       = Column(DateTime, default=datetime.utcnow)
    success         = Column(Boolean, default=True)

    # Relationship
    user = relationship("SystemUser", back_populates="access_logs")

    def __repr__(self):
        return f"<AccessLog {self.action_performed} by user={self.user_id}>"