
from deepface import DeepFace
import cv2

camera = cv2.VideoCapture(0)

print("AI Emotion Detection Started!")

while True:
    success, frame = camera.read()

    if not success:
        break

    try:
        result = DeepFace.analyze(
            frame,
            actions=['emotion'],
            enforce_detection=False,
            detector_backend='opencv'
        )

        emotions = result[0]['emotion']
        dominant_emotion = result[0]['dominant_emotion']

        # Detect face location
        faces = result[0]['region']

        x = faces['x']
        y = faces['y']
        w = faces['w']
        h = faces['h']

        # Draw rectangle
        cv2.rectangle(
            frame,
            (x, y),
            (x + w, y + h),
            (0, 255, 0),
            2
        )

        # Show dominant emotion
        cv2.putText(
            frame,
            dominant_emotion.upper(),
            (x, max(25, y - 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2
        )

        # Show percentages
        position_y = 40

        for emotion, percentage in emotions.items():
            text = f"{emotion}: {percentage:.2f}%"

            cv2.putText(
                frame,
                text,
                (20, position_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 255, 255),
                1
            )

            position_y += 30

    except Exception as e:
        print("Error:", e)

    cv2.imshow("AI Emotion Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

camera.release()
cv2.destroyAllWindows()
