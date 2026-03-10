import cv2
import numpy as np

face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
video_capture = cv2.VideoCapture(0)

while True:
    video_capture_return, video_capture_frame = video_capture.read()

    if not video_capture_return:
        break
    else:
        faces = face_cascade.detectMultiScale(video_capture_frame)

        for (x, y, w, h) in faces:
            cv2.rectangle(video_capture_frame, (x, y), (x + w, y + h), (0, 255, 0), 2)

        cv2.imshow('Face Detection', video_capture_frame)
        if cv2.waitKey(100) & 0xFF == ord('q'):
            break