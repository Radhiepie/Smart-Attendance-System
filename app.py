import cv2
import os
from flask import Flask, render_template, request, redirect, url_for
from datetime import date, datetime
import numpy as np
from sklearn.neighbors import KNeighborsClassifier
import pandas as pd
import joblib
print("Current working directory:", os.getcwd())
print("Files in project folder:", os.listdir())
print("Files in static folder:", os.listdir('static') if os.path.isdir('static') else "No static folder")

# ---------------------------
# 1. Load Haarcascade (Correct Path)
# ---------------------------
cascade_path = os.path.join('Static', 'haarcascade_frontalface_default.xml')
face_detector = cv2.CascadeClassifier(cascade_path)

if face_detector.empty():
    print("ERROR: Haarcascade NOT LOADED. Check path static/haarcascade_frontalface_default.xml")

# ---------------------------
# 2. Face Extraction Function (ONLY ONE)
# ---------------------------
import cv2
import os

# Load Haar Cascade
cascade_path = os.path.join(os.getcwd(), 'haarcascade_frontalface_default.xml')
face_cascade = cv2.CascadeClassifier(cascade_path)

if face_cascade.empty():
    print("Error: Haar cascade not loaded")
    exit()

# Function to detect faces
def extract_faces(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.3, minNeighbors=5)
    return faces, gray

# Open webcam
cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

# -------------------------
# MAIN LOOP (only ONE while loop)
# -------------------------
while True:
    ret, frame = cap.read()
    if not ret:
        print("Failed to grab frame")
        break  # ✅ inside loop

    # Detect faces
    faces, gray = extract_faces(frame)

    if len(faces) == 0:
        print("No faces detected")
    else:
        for (x, y, w, h) in faces:
            # Draw rectangle around each face
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
            # Attendance logic can go here

    # Display the frame
    cv2.imshow("Face Detection", frame)

    # Press 'q' to quit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break  # ✅ valid inside loop

# Release resources
cap.release()
cv2.destroyAllWindows()



# ---------------------------
# 3. Flask App
# ---------------------------
app = Flask(__name__)
nimgs = 10

imgBackground = cv2.imread("background.png")
datetoday = date.today().strftime("%m_%d_%y")
datetoday2 = date.today().strftime("%d-%B-%Y")

# Directory setup
if not os.path.isdir('Attendance'):
    os.makedirs('Attendance')
if not os.path.isdir('Static'):
    os.makedirs('Static')
if not os.path.isdir('Static/faces'):
    os.makedirs('Static/faces')

if f'Attendance-{datetoday}.csv' not in os.listdir('Attendance'):
    with open(f'Attendance/Attendance-{datetoday}.csv', 'w') as f:
        f.write('Name,Roll,Time')

def totalreg():
    return len(os.listdir('Static/faces'))

def identify_face(facearray):
    model = joblib.load('Static/face_recognition_model.pkl')
    return model.predict(facearray)

def train_model():
    faces = []
    labels = []
    userlist = os.listdir('static/faces')

    for user in userlist:
        for imgname in os.listdir(f'static/faces/{user}'):
            img = cv2.imread(f'static/faces/{user}/{imgname}')
            resized_face = cv2.resize(img, (50, 50))
            faces.append(resized_face.ravel())
            labels.append(user)

    faces = np.array(faces)
    knn = KNeighborsClassifier(n_neighbors=5)
    knn.fit(faces, labels)
    joblib.dump(knn, 'static/face_recognition_model.pkl')

def extract_attendance():
    df = pd.read_csv(f'Attendance/Attendance-{datetoday}.csv')
    return df['Name'], df['Roll'], df['Time'], len(df)

def add_attendance(name):
    username = name.split('_')[0]
    userid = name.split('_')[1]
    current_time = datetime.now().strftime("%H:%M:%S")

    df = pd.read_csv(f'Attendance/Attendance-{datetoday}.csv')

    if int(userid) not in list(df['Roll']):
        with open(f'Attendance/Attendance-{datetoday}.csv', 'a') as f:
            f.write(f'\n{username},{userid},{current_time}')

# -----------------------------------
# HOME ROUTE
# -----------------------------------
@app.route('/')
def home():
    try:
        names, rolls, times, l = extract_attendance()
    except:
        names, rolls, times, l = [], [], [], 0

    return render_template(
        'home.html',
        names=names,
        rolls=rolls,
        times=times,
        l=l,
        totalreg=totalreg(),
        datetoday2=datetoday2,
        mess=None
    )

# -----------------------------------
# ADD NEW USER ROUTE
# -----------------------------------
@app.route('/add', methods=['POST'])
def add():
    newusername = request.form['newusername']
    newuserid = request.form['newuserid']

    # Folder for new user
    userimagefolder = f'static/faces/{newusername}_{newuserid}'
    if not os.path.isdir(userimagefolder):
        os.makedirs(userimagefolder)

    i = 0
    nimgs = 10
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    while i < nimgs:
        ret, frame = cap.read()
        if not ret:
            continue
        faces = extract_faces(frame)
        for (x, y, w, h) in faces:
            face_img = frame[y:y+h, x:x+w]
            cv2.imwrite(f'{userimagefolder}/{newusername}_{i}.jpg', face_img)
            i += 1
            if i >= nimgs:
                break

    cap.release()
    cv2.destroyAllWindows()

    print("Training model...")
    train_model()
    print("Training done!")

    return redirect(url_for('home'))


# -----------------------------------
# START ATTENDANCE
# -----------------------------------
@app.route('/start')
def start():
    names, rolls, times, l = extract_attendance()

    if 'face_recognition_model.pkl' not in os.listdir('static'):
        return render_template('home.html', mess="Train model first!")

    cap = cv2.VideoCapture(0)

    while True:
        ret, frame = cap.read()
        faces = extract_faces(frame)

        if len(faces) > 0:
            (x, y, w, h) = faces[0]
            face = cv2.resize(frame[y:y+h, x:x+w], (50, 50))

            person = identify_face(face.reshape(1, -1))[0]
            add_attendance(person)

            cv2.rectangle(frame, (x, y), (x+w, y+h), (50, 50, 255), 2)
            cv2.putText(frame, person, (x, y-10),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

        cv2.imshow("Attendance System", frame)

        if cv2.waitKey(1) == 27:
            break

    cap.release()
    cv2.destroyAllWindows()

    names, rolls, times, l = extract_attendance()
    return render_template('home.html', names=names, rolls=rolls, times=times, l=l,
                           totalreg=totalreg(), datetoday2=datetoday2)

# -----------------------------------
# RUN APP
# -----------------------------------
if __name__ == '__main__':
    app.run(debug=True)
