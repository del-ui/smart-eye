import os
from dotenv import load_dotenv

load_dotenv()

# Database
DB_HOST = os.getenv("DB_HOST", "localhost")
DB_PORT = os.getenv("DB_PORT", "5432")
DB_NAME = os.getenv("DB_NAME", "smarteye")
DB_USER = os.getenv("DB_USER", "postgres")
DB_PASS = os.getenv("DB_PASS", "yourpassword")

DATABASE_URL = f"postgresql://{DB_USER}:{DB_PASS}@{DB_HOST}:{DB_PORT}/{DB_NAME}"

# AI Settings
FACE_DETECTION_THRESHOLD = 0.5
FACE_RECOGNITION_THRESHOLD = 0.40
EMBEDDING_SIZE = 512

# Paths
DATA_DIR = "data"
FACES_DIR = f"{DATA_DIR}/faces"
EMBEDDINGS_DIR = f"{DATA_DIR}/embeddings"
LOGS_DIR = "logs"

# Camera
DEFAULT_CAMERA_INDEX = 0  # 0 = webcam for testing
FRAME_SKIP = 1            # Process every 3rd frame for performance

# Detection display
BBOX_COLOR     = (0, 255, 0)    # green bounding boxes
LANDMARK_COLOR = (0, 0, 255)    # red landmark dots