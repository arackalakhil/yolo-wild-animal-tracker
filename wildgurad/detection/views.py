from django.shortcuts import render
from django.core.files.storage import FileSystemStorage
from .yolo import predict_image
import cv2
from django.http import StreamingHttpResponse
from .yolo import model  # using the loaded YOLO model
import cv2
import time
from django.http import StreamingHttpResponse
from django.core.mail import send_mail
# Track detection times for each animal
def index(request):
    if request.method == "POST" and request.FILES.get("image"):
        # Save uploaded image
        image = request.FILES["image"]
        fs = FileSystemStorage()
        filename = fs.save(image.name, image)
        uploaded_file_url = fs.url(filename)

        # Run YOLO prediction
        results = predict_image(fs.path(filename))

        # Get detected classes
        labels = []
        for r in results:
            for box in r.boxes:
                cls_id = int(box.cls)
                labels.append(r.names[cls_id])

        return render(request, "result.html", {
            "uploaded_file_url": uploaded_file_url,
            "labels": labels
        })

    return render(request, "index.html")


# Track detection times for each animal
detection_times = {}

# List of animals to alert for
DANGEROUS_ANIMALS = ['tiger', 'lion', 'bear','elephant','pig']  # adjust as needed
ALERT_THRESHOLD = 5  # seconds

def send_alert_email(animal, location="your location"):
    subject = f"Danger Alert: {animal} detected!"
    message = f"The animal {animal} has been detected at {location} for more than {ALERT_THRESHOLD} seconds."
    from_email = 'c46116107@gmail.com'  # same as EMAIL_HOST_USER
    recipient_list = ['c46116107@gmail.com']  # ALERT_TO_EMAIL
    send_mail(subject, message, from_email, recipient_list)

def gen_frames():
    cap = cv2.VideoCapture(0)  # default webcam

    while True:
        success, frame = cap.read()
        if not success:
            break

        results = model(frame)

        current_time = time.time()

        # Track detected animals
        detected_animals = set()

        for r in results:
            for box in r.boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                cls_id = int(box.cls)
                label = r.names[cls_id]
                detected_animals.add(label)

                # Draw bounding box
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0,255,0), 2)
                cv2.putText(frame, label, (x1, y1-10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0,255,0), 2)

        # Check for dangerous animals
        for animal in DANGEROUS_ANIMALS:
            if animal in detected_animals:
                if animal not in detection_times:
                    detection_times[animal] = current_time
                elif current_time - detection_times[animal] >= ALERT_THRESHOLD:
                    send_alert_email(animal)
                    detection_times[animal] = current_time  # reset timer after alert
            else:
                # Reset if animal not detected
                if animal in detection_times:
                    del detection_times[animal]

        # Encode frame as JPEG
        ret, buffer = cv2.imencode('.jpg', frame)
        frame = buffer.tobytes()
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')

def webcam(request):
    return StreamingHttpResponse(gen_frames(),
                                 content_type='multipart/x-mixed-replace; boundary=frame')
