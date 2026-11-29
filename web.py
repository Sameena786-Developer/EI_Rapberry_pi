
import cv2
import time
import signal
import logging
import threading
from pathlib import Path

import paho.mqtt.client as mqtt
from ultralytics import YOLO


# =====================================================
# CONFIGURATION
# =====================================================

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "best (1).pt"

# Change this if your mobile IP camera has a different IP
CAMERA_URL = "http://192.168.0.4:8080/video"

# Local Mosquitto broker running on Raspberry Pi
BROKER = "127.0.0.1"
PORT = 1883

TOPIC = "enerlytix/room1"
CLIENT_ID = "EnerlytixYOLO-Room1"

CONFIDENCE = 0.30
IMAGE_SIZE = 640

NO_PERSON_TIME = 5
HEARTBEAT_INTERVAL = 5

CAMERA_RETRY_INTERVAL = 3
CAMERA_FAILURE_LIMIT = 5

# Keep False for headless Raspberry Pi operation
DISPLAY_WINDOW = False


# =====================================================
# LOGGING
# =====================================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s"
)

log = logging.getLogger("ENERLYTIX")


# =====================================================
# GLOBAL STATE
# =====================================================

mqtt_connected = threading.Event()
mqtt_reconnected = threading.Event()
stop_event = threading.Event()

device_on = False
last_person_time = None
last_heartbeat_time = 0

camera = None
camera_failures = 0
last_camera_attempt = 0


# =====================================================
# MQTT CALLBACKS
# =====================================================

def on_connect(client, userdata, flags, reason_code, properties):
    global device_on

    if reason_code.is_failure:
        log.error("MQTT connection failed: %s", reason_code)
        return

    mqtt_connected.set()
    mqtt_reconnected.set()

    log.info("Connected to local MQTT broker")

    client.subscribe(TOPIC, qos=1)

    # Safe state whenever MQTT reconnects
    client.publish(TOPIC, "OFF", qos=1, retain=True)

    device_on = False


def on_disconnect(client, userdata, disconnect_flags,
                  reason_code, properties):

    mqtt_connected.clear()

    log.warning("MQTT disconnected: %s", reason_code)


def publish_state(client, state):
    global device_on

    if not mqtt_connected.is_set():
        log.warning("MQTT unavailable. Cannot publish %s", state)
        return False

    try:
        result = client.publish(
            TOPIC,
            state,
            qos=1,
            retain=True
        )

        if result.rc != mqtt.MQTT_ERR_SUCCESS:
            log.error("MQTT publish failed: %s", result.rc)
            return False

        device_on = (state == "ON")

        log.info("ROOM SUPPLY: %s", state)
        return True

    except Exception:
        log.exception("MQTT publishing error")
        return False


# =====================================================
# MQTT INITIALIZATION
# =====================================================

def setup_mqtt():

    client = mqtt.Client(
        callback_api_version=mqtt.CallbackAPIVersion.VERSION2,
        client_id=CLIENT_ID,
        protocol=mqtt.MQTTv311
    )

    client.on_connect = on_connect
    client.on_disconnect = on_disconnect

    # If this application unexpectedly disconnects,
    # broker publishes OFF for safety.
    client.will_set(
        TOPIC,
        payload="OFF",
        qos=1,
        retain=True
    )

    client.reconnect_delay_set(
        min_delay=1,
        max_delay=30
    )

    log.info("Starting MQTT connection...")

    client.connect_async(
        BROKER,
        PORT,
        keepalive=30
    )

    client.loop_start()

    return client


# =====================================================
# CAMERA INITIALIZATION AND RECONNECTION
# =====================================================

def open_camera():

    global camera, last_camera_attempt

    current_time = time.time()

    if current_time - last_camera_attempt < CAMERA_RETRY_INTERVAL:
        return False

    last_camera_attempt = current_time

    if camera is not None:
        camera.release()
        camera = None

    log.info("Connecting to IP camera...")

    try:
        # FFmpeg timeout options, where supported
        params = [
            cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 5000,
            cv2.CAP_PROP_READ_TIMEOUT_MSEC, 5000
        ]

        camera = cv2.VideoCapture(
            CAMERA_URL,
            cv2.CAP_FFMPEG,
            params
        )

    except (TypeError, cv2.error):
        # Compatibility fallback for OpenCV builds
        camera = cv2.VideoCapture(CAMERA_URL)

    if camera is not None and camera.isOpened():

        log.info("Camera connected successfully")
        return True

    if camera is not None:
        camera.release()

    camera = None

    log.warning("Camera connection failed. Will retry.")
    return False


# =====================================================
# MAIN APPLICATION
# =====================================================

def main():

    global device_on
    global last_person_time
    global last_heartbeat_time
    global camera
    global camera_failures

    log.info("Starting ENERLYTIX AI")

    # Load YOLO model
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"YOLO model not found: {MODEL_PATH}"
        )

    log.info("Loading YOLO model...")
    model = YOLO(str(MODEL_PATH))

    log.info("YOLO model loaded successfully")

    # Start MQTT
    client = setup_mqtt()

    last_heartbeat_time = time.time()

    try:

        while not stop_event.is_set():

            now = time.time()

            # -----------------------------------------
            # MQTT RECONNECTION
            # -----------------------------------------

            if mqtt_reconnected.is_set():

                mqtt_reconnected.clear()

                device_on = False
                last_person_time = None

                log.info("MQTT connection restored")

            # -----------------------------------------
            # CAMERA CONNECTION
            # -----------------------------------------

            if camera is None:

                if not open_camera():

                    # Camera unavailable: room must stay OFF
                    if device_on:
                        publish_state(client, "OFF")

                    device_on = False

                    # Continue sending OFF heartbeat
                    if now - last_heartbeat_time >= HEARTBEAT_INTERVAL:

                        publish_state(client, "OFF")
                        last_heartbeat_time = now

                    time.sleep(0.2)
                    continue

            # -----------------------------------------
            # READ CAMERA FRAME
            # -----------------------------------------

            success, frame = camera.read()

            if not success or frame is None:

                camera_failures += 1

                log.warning(
                    "Camera frame failure: %d/%d",
                    camera_failures,
                    CAMERA_FAILURE_LIMIT
                )

                if camera_failures >= CAMERA_FAILURE_LIMIT:

                    log.error("Camera lost. Turning room OFF.")

                    if device_on:
                        publish_state(client, "OFF")

                    device_on = False
                    last_person_time = None

                    camera.release()
                    camera = None
                    camera_failures = 0

                time.sleep(0.2)
                continue

            camera_failures = 0

            # -----------------------------------------
            # YOLO PERSON DETECTION
            # -----------------------------------------

            try:

                results = model.predict(
                    frame,
                    conf=CONFIDENCE,
                    imgsz=IMAGE_SIZE,
                    classes=[0],
                    verbose=False
                )

                person_detected = False

                for result in results:

                    if result.boxes is not None:

                        for box in result.boxes:

                            if int(box.cls[0]) == 0:
                                person_detected = True
                                break

                    if person_detected:
                        break

            except Exception:

                log.exception("YOLO detection error")

                if device_on:
                    publish_state(client, "OFF")

                device_on = False
                last_person_time = None

                time.sleep(1)
                continue

            # -----------------------------------------
            # ENERGY CONTROL LOGIC
            # -----------------------------------------

            now = time.time()

            if person_detected:

                last_person_time = now

                if not device_on:
                    publish_state(client, "ON")

            else:

                if device_on and last_person_time is not None:

                    elapsed = now - last_person_time

                    if elapsed >= NO_PERSON_TIME:

                        publish_state(client, "OFF")
                        last_person_time = None

            # -----------------------------------------
            # HEARTBEAT EVERY 5 SECONDS
            # -----------------------------------------

            if now - last_heartbeat_time >= HEARTBEAT_INTERVAL:

                if device_on and person_detected:
                    publish_state(client, "ON")
                else:
                    publish_state(client, "OFF")

                last_heartbeat_time = now

            # -----------------------------------------
            # OPTIONAL DISPLAY
            # -----------------------------------------

            if DISPLAY_WINDOW:

                cv2.imshow("Enerlytix AI", frame)

                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

    finally:

        log.info("Shutting down Enerlytix AI")

        # Send OFF before stopping, if broker is available
        if mqtt_connected.is_set():
            publish_state(client, "OFF")

        if camera is not None:
            camera.release()
            camera = None

        cv2.destroyAllWindows()

        client.disconnect()
        client.loop_stop()

        log.info("Application stopped safely")


# =====================================================
# SHUTDOWN HANDLING
# =====================================================

def handle_shutdown(signum, frame):

    log.info("Shutdown signal received")
    stop_event.set()


signal.signal(signal.SIGTERM, handle_shutdown)
signal.signal(signal.SIGINT, handle_shutdown)


# =====================================================
# APPLICATION ENTRY POINT
# =====================================================

if __name__ == "__main__":

    try:
        main()

    except Exception:

        log.exception("Fatal application error")
        raise
