import sys, os
sys.path.append(os.path.abspath("."))

import cv2
import numpy as np
import time
from src.detection.multi_camera_processor import MultiCameraProcessor
from src.database.connection import SessionLocal
from src.database import crud


def build_grid(frames: list, grid_cols: int = 2,
               cell_w: int = 640, cell_h: int = 360) -> np.ndarray:
    """
    Arrange multiple camera frames into a grid display.

    Args:
        frames:    list of BGR frames
        grid_cols: number of columns in grid
        cell_w:    width of each cell
        cell_h:    height of each cell
    """
    grid_rows = (len(frames) + grid_cols - 1) // grid_cols
    grid      = np.zeros(
        (grid_rows * cell_h, grid_cols * cell_w, 3), dtype=np.uint8
    )

    for i, frame in enumerate(frames):
        row = i // grid_cols
        col = i %  grid_cols

        # Resize frame to cell size
        resized = cv2.resize(frame, (cell_w, cell_h))

        y1 = row * cell_h
        y2 = y1  + cell_h
        x1 = col * cell_w
        x2 = x1  + cell_w

        grid[y1:y2, x1:x2] = resized

    # Draw grid lines
    for c in range(1, grid_cols):
        cv2.line(grid, (c * cell_w, 0),
                 (c * cell_w, grid.shape[0]), (60, 60, 60), 2)
    for r in range(1, grid_rows):
        cv2.line(grid, (0, r * cell_h),
                 (grid.shape[1], r * cell_h), (60, 60, 60), 2)

    return grid


def run_multi_camera():
    """
    Multi-camera processor test.
    Uses webcam(s) from the database or falls back to index 0.
    Press Q to quit | R to reload embeddings.
    """
    print("🎥 Starting multi-camera processor...\n")

    processor = MultiCameraProcessor(
        recognition_interval=0.5,
        sighting_cooldown=30
    )

    # ── Load cameras from database ────────────────────────
    db      = SessionLocal()
    cameras = crud.get_all_cameras(db)
    db.close()

    if cameras:
        print(f"📋 Found {len(cameras)} camera(s) in database:")
        for cam in cameras:
            print(f"   → {cam.camera_name} | stream: {cam.stream_url}")
            processor.add_camera(
                camera_id=cam.camera_id,
                stream_source=cam.stream_url,
                camera_name=cam.camera_name
            )
    else:
        # Fallback — use webcam index 0
        print("⚠️  No cameras in DB — using webcam index 0")
        processor.add_camera(
            camera_id="webcam_0",
            stream_source=0,
            camera_name="Webcam 0"
        )

    if not processor.streams:
        print("❌ No streams could be opened.")
        return

    processor.start()
    time.sleep(1)   # let threads warm up

    camera_ids = list(processor.streams.keys())
    print(f"\n✅ Processing {len(camera_ids)} camera(s)")
    print("   Controls: [Q] Quit  |  [R] Reload embeddings\n")

    while True:
        # Collect annotated frames from all cameras
        frames = [
            processor.get_display_frame(cid)
            for cid in camera_ids
        ]

        # Build grid
        cols  = 2 if len(frames) > 1 else 1
        grid  = build_grid(frames, grid_cols=cols)

        # Bottom status bar
        bar_y = grid.shape[0] - 30
        cv2.rectangle(grid,
                      (0, bar_y),
                      (grid.shape[1], grid.shape[0]),
                      (20, 20, 20), -1)
        status = (f"Cameras: {len(camera_ids)}  |  "
                  f"Registered: {len(processor.registered)}  |  "
                  f"Q=Quit  R=Reload")
        cv2.putText(grid, status, (10, grid.shape[0] - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (180, 180, 180), 1)

        cv2.imshow("Smart Eye — Multi Camera", grid)
        key = cv2.waitKey(1) & 0xFF

        if key == ord("q"):
            break

        if key == ord("r"):
            print("🔄 Reloading embeddings from database...")
            processor._reload_embeddings()

    processor.stop()
    cv2.destroyAllWindows()
    print("👋 Multi-camera session ended.")


if __name__ == "__main__":
    run_multi_camera()