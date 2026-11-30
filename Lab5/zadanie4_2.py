import time
import cv2
import mediapipe as mp

from picamera2 import Picamera2
from mediapipe.tasks import python
from mediapipe.tasks.python import vision


MODEL_PATH = "efficientnet_lite0.tflite"
APPEARANCE_SCORE_THRESHOLD = 0.60

base_options = python.BaseOptions(
    model_asset_path=MODEL_PATH
)

options = vision.ImageClassifierOptions(
    base_options=base_options,
    max_results=3,
    score_threshold=0.0
)

classifier = vision.ImageClassifier.create_from_options(options)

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
print("Nacisnij 'q' lub Ctrl+C, aby zakonczyc program.")

current_object = None
appearance_time = None
prev_time = 0

try:
    while True:
        rgb_frame = picam2.capture_array()

        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb_frame
        )

        classification_result = classifier.classify(mp_image)
        curr_time = time.time()

        detected_object = None
        categories = []

        if classification_result.classifications:
            categories = classification_result.classifications[0].categories

            if categories and categories[0].score >= APPEARANCE_SCORE_THRESHOLD:
                detected_object = categories[0].category_name

        if detected_object != current_object:
            if current_object is not None and appearance_time is not None:
                duration = curr_time - appearance_time
                disappeared_at = time.strftime(
                    "%H:%M:%S",
                    time.localtime(curr_time)
                )
                print(f"[{disappeared_at}] Obiekt zniknal: {current_object}")
                print(f"Czas obecnosci: {duration:.1f} s")

            current_object = detected_object
            appearance_time = curr_time if detected_object is not None else None

            if current_object is not None:
                appeared_at = time.strftime(
                    "%H:%M:%S",
                    time.localtime(appearance_time)
                )
                print(f"[{appeared_at}] Pojawil sie obiekt: {current_object}")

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

        cv2.putText(
            display_frame,
            f"FPS: {fps:.1f}",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2
        )

        for idx, category in enumerate(categories):
            label = f"{category.category_name}: {category.score:.2f}"
            cv2.putText(
                display_frame,
                label,
                (10, 70 + idx * 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 0),
                2
            )

        cv2.imshow(
            "MediaPipe - Image Classifier",
            display_frame
        )

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

except KeyboardInterrupt:
    print("\nProgram przerwany przez Ctrl+C.")

finally:
    if current_object is not None and appearance_time is not None:
        curr_time = time.time()
        duration = curr_time - appearance_time
        disappeared_at = time.strftime(
            "%H:%M:%S",
            time.localtime(curr_time)
        )
        print(f"[{disappeared_at}] Obiekt zniknal: {current_object}")
        print(f"Czas obecnosci: {duration:.1f} s")

    picam2.stop()
    classifier.close()
    cv2.destroyAllWindows()
    print("Koniec programu.")