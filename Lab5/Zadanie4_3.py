import time
import cv2
import mediapipe as mp

from picamera2 import Picamera2
from mediapipe.tasks import python
from mediapipe.tasks.python import vision


MODEL_PATH = "efficientdet_lite0.tflite"

base_options = python.BaseOptions(
    model_asset_path=MODEL_PATH
)

options = vision.ObjectDetectorOptions(
    base_options=base_options,
    score_threshold=0.45,
    max_results=5
)

detector = vision.ObjectDetector.create_from_options(options)

picam2 = Picamera2()

config = picam2.create_preview_configuration(
    main={
        "size": (640, 480),
        "format": "RGB888"
    }
)

picam2.configure(config)
picam2.start()

time.sleep(1)

print("Kamera uruchomiona.")
print("Detekcja obiektow uruchomiona.")
print("Nacisnij 'q' lub Ctrl+C, aby zakonczyc program.")

prev_time = 0

try:
    while True:
        rgb_frame = picam2.capture_array()

        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb_frame
        )

        detection_result = detector.detect(mp_image)

        object_count = {}
        for detection in detection_result.detections:
            if detection.categories:
                category_name = detection.categories[0].category_name
                object_count[category_name] = object_count.get(category_name, 0) + 1

        print("--- Wykryte obiekty ---")
        for category_name, count in object_count.items():
            print(f"{category_name}: {count}")
        print(f"Razem: {len(detection_result.detections)}", flush=True)

        curr_time = time.time()
        fps = (
            1 / (curr_time - prev_time)
            if prev_time > 0
            else 0
        )
        prev_time = curr_time

        display_frame = cv2.cvtColor(
            rgb_frame,
            cv2.COLOR_RGB2BGR
        )

        for detection in detection_result.detections:
            if not detection.categories:
                continue

            bbox = detection.bounding_box
            start_point = (bbox.origin_x, bbox.origin_y)
            end_point = (
                bbox.origin_x + bbox.width,
                bbox.origin_y + bbox.height
            )

            cv2.rectangle(
                display_frame,
                start_point,
                end_point,
                (0, 165, 255),
                2
            )

            category = detection.categories[0]
            label = f"{category.category_name} ({category.score:.2f})"
            text_y = max(bbox.origin_y - 10, 20)

            cv2.putText(
                display_frame,
                label,
                (bbox.origin_x, text_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 165, 255),
                2
            )

        info = (
            f"FPS: {fps:.1f} | "
            f"Obiekty: {len(detection_result.detections)}"
        )

        cv2.putText(
            display_frame,
            info,
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2
        )

        cv2.imshow(
            "MediaPipe - Object Detector",
            display_frame
        )

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

except KeyboardInterrupt:
    print("\nProgram przerwany przez Ctrl+C.")

finally:
    picam2.stop()
    detector.close()
    cv2.destroyAllWindows()
    print("Koniec programu.")