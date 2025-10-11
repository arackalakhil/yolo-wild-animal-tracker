from django.shortcuts import render
from django.core.files.storage import FileSystemStorage
from django.core.mail import send_mail
from .yolo import predict_image, model
from django.http import StreamingHttpResponse
import cv2, time

# Track detection times for each animal
detection_times = {}
DANGEROUS_ANIMALS = ['tiger', 'lion', 'bear', 'elephant', 'pig']
ALERT_THRESHOLD = 5  # seconds

# Function to send email alerts
def send_alert_email(animal, location="your location"):
    subject = f"Danger Alert: {animal} detected!"
    message = f"The animal {animal} has been detected at {location} for more than {ALERT_THRESHOLD} seconds."
    from_email = 'c46116107@gmail.com'  # must match EMAIL_HOST_USER in settings.py
    recipient_list = ['c46116107@gmail.com']  # replace with recipients
    try:
        send_mail(subject, message, from_email, recipient_list)
        print(f"Alert email sent for {animal}!")
    except Exception as e:
        print(f"Failed to send alert email: {e}")

# Image upload detection
def index(request):
    labels = []
    uploaded_file_url = None

    if request.method == "POST" and request.FILES.get("image"):
        image = request.FILES["image"]
        fs = FileSystemStorage()
        filename = fs.save(image.name, image)
        uploaded_file_url = fs.url(filename)

        results = predict_image(fs.path(filename))
        for r in results:
            for box in r.boxes:
                cls_id = int(box.cls)
                label = r.names[cls_id]
                confidence = box.conf[0]  # confidence score (0-1)
                labels.append(f"{label} ({confidence:.2f})")


    return render(request, "index.html", {
        "uploaded_file_url": uploaded_file_url,
        "labels": labels
    })

# Live webcam streaming
def gen_frames():
    cap = cv2.VideoCapture(0)  # Laptop camera
    while True:
        success, frame = cap.read()
        if not success:
            break

        results = model(frame)
        detected_animals = set()
        current_time = time.time()

        for r in results:
            for box in r.boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                cls_id = int(box.cls)
                label = r.names[cls_id]
                detected_animals.add(label)
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0,255,0), 2)
                confidence = box.conf[0]  # 0-1
                cv2.putText(frame, f"{label} {confidence:.2f}", (x1, y1-10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0,255,0), 2)


        # Dangerous animal alerts
        for animal in DANGEROUS_ANIMALS:
            if animal in detected_animals:
                if animal not in detection_times:
                    detection_times[animal] = current_time
                elif current_time - detection_times[animal] >= ALERT_THRESHOLD:
                    send_alert_email(animal)
                    detection_times[animal] = current_time
            else:
                if animal in detection_times:
                    del detection_times[animal]

        # Show OpenCV window on laptop
        cv2.imshow("YOLO Detection (Laptop)", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

        # Encode frame for browser streaming
        ret, buffer = cv2.imencode('.jpg', frame)
        frame_bytes = buffer.tobytes()
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')

    cap.release()
    cv2.destroyAllWindows()

def webcam_view(request):
    return StreamingHttpResponse(gen_frames(),
                                 content_type='multipart/x-mixed-replace; boundary=frame')


