import cv2
import threading
import time
import os
import sys
from datetime import datetime

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../../")))


class CameraStream:
    """
    Threaded camera stream handler.
    Each camera runs in its own thread to avoid blocking.
    Supports webcam index (0,1,2) and RTSP URLs.
    """

    def __init__(self, camera_id: str, stream_source,
                 camera_name: str = "Camera"):
        """
        Args:
            camera_id:     DB camera UUID
            stream_source: 0 for webcam, or RTSP URL string
            camera_name:   display name
        """
        self.camera_id     = camera_id
        self.stream_source = stream_source
        self.camera_name   = camera_name

        # Try to convert to int for webcam index
        try:
            self.stream_source = int(stream_source)
        except (ValueError, TypeError):
            pass

        self.cap         = None
        self.frame       = None
        self.ret         = False
        self.running     = False
        self.thread      = None
        self.lock        = threading.Lock()
        self.fps         = 0
        self.frame_count = 0
        self.last_fps_time = time.time()
        self.connected   = False
        self.error       = None

    def start(self) -> bool:
        """Open stream and start capture thread."""
        try:
            print(f"📷 Connecting: {self.camera_name} "
                  f"({self.stream_source})...")
            self.cap = cv2.VideoCapture(self.stream_source)

            # RTSP optimizations
            if isinstance(self.stream_source, str):
                self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

            if not self.cap.isOpened():
                self.error = f"Cannot open stream: {self.stream_source}"
                print(f"❌ {self.error}")
                return False

            # Set resolution
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH,  1280)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

            self.running   = True
            self.connected = True
            self.thread    = threading.Thread(
                target=self._capture_loop,
                daemon=True,
                name=f"cam_{self.camera_id}"
            )
            self.thread.start()
            print(f"✅ {self.camera_name} stream started.")
            return True

        except Exception as e:
            self.error = str(e)
            print(f"❌ Stream error ({self.camera_name}): {e}")
            return False

    def _capture_loop(self):
        """Continuously read frames in background thread."""
        while self.running:
            if self.cap and self.cap.isOpened():
                ret, frame = self.cap.read()
                with self.lock:
                    self.ret   = ret
                    self.frame = frame if ret else self.frame

                # FPS calculation
                self.frame_count += 1
                now = time.time()
                if (now - self.last_fps_time) >= 1.0:
                    self.fps           = self.frame_count
                    self.frame_count   = 0
                    self.last_fps_time = now
            else:
                # Try to reconnect every 5 seconds
                print(f"⚠️  {self.camera_name} lost — reconnecting...")
                time.sleep(5)
                self._reconnect()

    def _reconnect(self):
        """Attempt to reconnect a dropped stream."""
        try:
            if self.cap:
                self.cap.release()
            self.cap = cv2.VideoCapture(self.stream_source)
            if self.cap.isOpened():
                print(f"✅ {self.camera_name} reconnected.")
                self.connected = True
            else:
                self.connected = False
        except Exception as e:
            print(f"❌ Reconnect failed ({self.camera_name}): {e}")
            self.connected = False

    def read(self):
        """Thread-safe frame read."""
        with self.lock:
            if self.frame is not None:
                return self.ret, self.frame.copy()
            return False, None

    def stop(self):
        """Stop the stream and release resources."""
        self.running = False
        if self.thread:
            self.thread.join(timeout=2)
        if self.cap:
            self.cap.release()
        print(f"🛑 {self.camera_name} stopped.")

    def get_info(self) -> dict:
        """Return stream status info."""
        return {
            "camera_id":   self.camera_id,
            "camera_name": self.camera_name,
            "connected":   self.connected,
            "fps":         self.fps,
            "error":       self.error
        }