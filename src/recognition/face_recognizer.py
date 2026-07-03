import os
import sys
import json
import numpy as np
from pathlib import Path
from datetime import datetime
import cv2

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../../")))
from config.settings import (
    FACE_RECOGNITION_THRESHOLD,
    EMBEDDINGS_DIR
)


class FaceRecognizer:
    """
    Face recognition engine using InsightFace ArcFace model.
    Generates 512-dimensional embeddings from face crops,
    stores them, and matches against registered persons.
    """

    def __init__(self, threshold: float = FACE_RECOGNITION_THRESHOLD):
        self.threshold  = threshold
        self.model      = None
        self._load_model()

    def _load_model(self):
        """Load InsightFace ArcFace recognition model."""
        try:
            from insightface.app import FaceAnalysis

            print("⏳ Loading face recognition model...")
            self.model = FaceAnalysis(
                name="buffalo_sc",
                allowed_modules=["detection", "recognition"],
                providers=["CPUExecutionProvider"]
            )
            self.model.prepare(ctx_id=0, det_size=(640, 640))
            print("✅ Face recognition model loaded.")
        except Exception as e:
            print(f"❌ Failed to load recognition model: {e}")
            raise

    # ─────────────────────────────────────────────────────
    # EMBEDDING GENERATION
    # ─────────────────────────────────────────────────────

    def get_embedding(self, frame: np.ndarray,
                  bbox: list = None) -> np.ndarray:
    
        if frame is None or frame.size == 0:
            return None

        try:
            # ── If bbox given, crop with generous padding ──
            # InsightFace needs face context (forehead, chin)
            # A too-tight crop causes detection to fail inside
            if bbox is not None:
                h, w = frame.shape[:2]
                x1, y1, x2, y2 = bbox
                face_h = y2 - y1
                face_w = x2 - x1

                # Add 40% padding around the face
                pad_x = int(face_w * 0.4)
                pad_y = int(face_h * 0.4)

                x1 = max(0, x1 - pad_x)
                y1 = max(0, y1 - pad_y)
                x2 = min(w, x2 + pad_x)
                y2 = min(h, y2 + pad_y)

                region = frame[y1:y2, x1:x2]
            else:
                region = frame

            if region is None or region.size == 0:
                return None

            # Minimum size check — model needs at least 80x80
            rh, rw = region.shape[:2]
            if rh < 80 or rw < 80:
                region = cv2.resize(region, (max(rw, 112), max(rh, 112)))

            faces = self.model.get(region)
            if not faces:
                # Last resort — resize up and retry once
                region = cv2.resize(region, (224, 224))
                faces  = self.model.get(region)

            if not faces:
                return None

            best_face = max(faces, key=lambda f: f.det_score)

            if best_face.embedding is None:
                return None

            embedding = best_face.embedding
            embedding = embedding / np.linalg.norm(embedding)
            return embedding

        except Exception as e:
            print(f"⚠️  Embedding error: {e}")
            return None

    def get_embedding_from_image_path(self, image_path: str) -> np.ndarray:
        """Load an image from disk and return its embedding."""
        import cv2
        if not os.path.exists(image_path):
            print(f"❌ Image not found: {image_path}")
            return None

        frame = cv2.imread(image_path)
        return self.get_embedding(frame)

    # ─────────────────────────────────────────────────────
    # SIMILARITY & MATCHING
    # ─────────────────────────────────────────────────────

    def cosine_similarity(self, emb1: np.ndarray,
                          emb2: np.ndarray) -> float:
        """
        Compute cosine similarity between two embeddings.
        Returns value between -1 and 1 (higher = more similar).
        1.0 = identical, 0.0 = unrelated, <0 = opposite
        """
        if emb1 is None or emb2 is None:
            return 0.0
        return float(np.dot(emb1, emb2))

    def match(self, query_embedding: np.ndarray,
              registered_embeddings: list) -> dict:
        """
        Match a query embedding against a list of registered embeddings.

        Args:
            query_embedding:      embedding of the face to identify
            registered_embeddings: list of dicts:
                {
                  "person_id":   str,
                  "full_name":   str,
                  "embedding":   np.ndarray
                }

        Returns:
            Best match dict with keys:
                person_id, full_name, similarity, matched (bool)
            or None if no match above threshold
        """
        if query_embedding is None or not registered_embeddings:
            return None

        best_similarity = -1.0
        best_match      = None

        for entry in registered_embeddings:
            sim = self.cosine_similarity(
                query_embedding,
                entry["embedding"]
            )
            if sim > best_similarity:
                best_similarity = sim
                best_match      = entry

        if best_match and best_similarity >= self.threshold:
            return {
                "person_id":  best_match["person_id"],
                "full_name":  best_match["full_name"],
                "similarity": round(best_similarity, 4),
                "matched":    True
            }

        return {
            "person_id":  None,
            "full_name":  "Unknown",
            "similarity": round(best_similarity, 4),
            "matched":    False
        }

    # ─────────────────────────────────────────────────────
    # SAVE & LOAD EMBEDDINGS (file-based cache)
    # ─────────────────────────────────────────────────────

    def save_embedding_to_file(self, embedding: np.ndarray,
                                person_id: str) -> str:
        """
        Save embedding as .npy file for fast loading.
        Path: data/embeddings/<person_id>.npy
        """
        save_dir = Path(EMBEDDINGS_DIR)
        save_dir.mkdir(parents=True, exist_ok=True)

        path = save_dir / f"{person_id}.npy"
        np.save(str(path), embedding)
        print(f"💾 Embedding saved: {path}")
        return str(path)

    def load_embedding_from_file(self, person_id: str) -> np.ndarray:
        """Load a saved embedding from disk."""
        path = Path(EMBEDDINGS_DIR) / f"{person_id}.npy"
        if not path.exists():
            return None
        return np.load(str(path))

    def embedding_to_json(self, embedding: np.ndarray) -> str:
        """Convert embedding to JSON string for database storage."""
        return json.dumps(embedding.tolist())

    def embedding_from_json(self, json_str: str) -> np.ndarray:
        """Restore embedding from JSON string retrieved from database."""
        return np.array(json.loads(json_str), dtype=np.float32)

    # ─────────────────────────────────────────────────────
    # DATABASE INTEGRATION
    # ─────────────────────────────────────────────────────

    def load_all_embeddings_from_db(self, db) -> list:
        """
        Load all registered face embeddings from the database.
        Returns a list ready to pass into match().

        Args:
            db: SQLAlchemy session

        Returns:
            List of dicts: {person_id, full_name, embedding}
        """
        from src.database.models import FaceEmbedding, Person

        results = (
            db.query(FaceEmbedding, Person)
            .join(Person, FaceEmbedding.person_id == Person.person_id)
            .filter(Person.is_active == True)
            .all()
        )

        embeddings = []
        for emb_row, person_row in results:
            try:
                vector = self.embedding_from_json(emb_row.embedding_vector)
                embeddings.append({
                    "person_id": person_row.person_id,
                    "full_name": person_row.full_name,
                    "embedding": vector
                })
            except Exception as e:
                print(f"⚠️  Skipping bad embedding for {person_row.full_name}: {e}")

        print(f"📂 Loaded {len(embeddings)} embedding(s) from database.")
        return embeddings

    def save_embedding_to_db(self, db, person_id: str,
                             embedding: np.ndarray,
                             quality_score: float = 0.0) -> bool:
        """
        Save a face embedding to the database for a registered person.

        Args:
            db:            SQLAlchemy session
            person_id:     ID of the person
            embedding:     numpy array (512,)
            quality_score: optional quality rating 0.0–1.0

        Returns:
            True if saved successfully
        """
        from src.database.models import FaceEmbedding
        import uuid

        try:
            emb_record = FaceEmbedding(
                embedding_id=str(uuid.uuid4()),
                person_id=person_id,
                embedding_vector=self.embedding_to_json(embedding),
                quality_score=quality_score,
                model_used="insightface_arcface"
            )
            db.add(emb_record)
            db.commit()
            print(f"✅ Embedding saved to DB for person: {person_id}")
            return True
        except Exception as e:
            print(f"❌ Failed to save embedding to DB: {e}")
            db.rollback()
            return False