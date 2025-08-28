import os
import cv2
import numpy as np
import sqlite3
import face_recognition
from flask import Flask, render_template, Response, request, redirect, url_for
from datetime import datetime
import pandas as pd

app = Flask(__name__)

# ----------------------------
# Database Setup
# ----------------------------
def init_db():
    conn = sqlite3.connect("attendance.db")
    c = conn.cursor()
    c.execute("""
        CREATE TABLE IF NOT EXISTS attendance (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT,
            action TEXT,
            timestamp TEXT
        )
    """)
    conn.commit()
    conn.close()

init_db()

# ----------------------------
# Load Known Faces
# ----------------------------
known_face_encodings = []
known_face_names = []

known_dir = "known_faces"
if os.path.exists(known_dir):
    for filename in os.listdir(known_dir):
        if filename.lower().endswith((".jpg", ".png")):
            image = face_recognition.load_image_file(os.path.join(known_dir, filename))
            encodings = face_recognition.face_encodings(image)
            if encodings:
                known_face_encodings.append(encodings[0])
                known_face_names.append(os.path.splitext(filename)[0])
else:
    os.makedirs(known_dir)

# ----------------------------
# Camera Setup
# ----------------------------
camera = cv2.VideoCapture(0)
last_detected_name = "Unknown"

# ----------------------------
# Video Streaming
# ----------------------------
def gen_frames():
    global last_detected_name
    while True:
        success, frame = camera.read()
        if not success:
            break
        try:
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            face_locations = face_recognition.face_locations(rgb_frame)
            face_encodings = face_recognition.face_encodings(rgb_frame, face_locations)

            name = "Unknown"
            if face_encodings and known_face_encodings:
                for face_encoding in face_encodings:
                    matches = face_recognition.compare_faces(known_face_encodings, face_encoding)
                    face_distances = face_recognition.face_distance(known_face_encodings, face_encoding)
                    if True in matches:
                        best_match_index = np.argmin(face_distances)
                        if matches[best_match_index]:
                            name = known_face_names[best_match_index]

            last_detected_name = name

            for (top, right, bottom, left) in face_locations:
                cv2.rectangle(frame, (left, top), (right, bottom), (0, 255, 0), 2)
                cv2.putText(frame, name, (left, top - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
        except Exception as e:
            print("Face detection error:", e)

        ret, buffer = cv2.imencode('.jpg', frame)
        frame_bytes = buffer.tobytes()
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')

# ----------------------------
# Save attendance
# ----------------------------
def save_attendance(name, action):
    conn = sqlite3.connect("attendance.db")
    c = conn.cursor()
    c.execute("INSERT INTO attendance (name, action, timestamp) VALUES (?, ?, ?)",
              (name, action, datetime.now().strftime("%Y-%m-%d %H:%M:%S")))
    conn.commit()
    conn.close()

# ----------------------------
# Flask Routes
# ----------------------------
@app.route('/')
def index():
    # Fetch latest 20 logs
    conn = sqlite3.connect("attendance.db")
    c = conn.cursor()
    c.execute("SELECT name, action, timestamp FROM attendance ORDER BY id DESC LIMIT 20")
    logs = c.fetchall()
    conn.close()
    return render_template('index.html', logs=logs)

@app.route('/video_feed')
def video_feed():
    return Response(gen_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/log_action', methods=['POST'])
def log_action():
    global last_detected_name
    action = request.form.get('action')  # IN or OUT
    name = last_detected_name if last_detected_name else "Unknown"
    save_attendance(name, action.upper())
    return redirect(url_for('index'))

@app.route('/save_excel')
def save_excel():
    conn = sqlite3.connect("attendance.db")
    df = pd.read_sql_query("SELECT * FROM attendance", conn)
    conn.close()
    
    # Save to Excel file in current folder
    file_path = "attendance.xlsx"
    df.to_excel(file_path, index=False)
    return redirect(url_for('index'))

@app.route('/register', methods=['GET', 'POST'])
def register():
    if request.method == "POST":
        name = request.form.get("name")
        file = request.files.get("image")
        if file and name:
            filename = f"{name}.jpg"
            file.save(os.path.join("known_faces", filename))
            # Update known faces
            image = face_recognition.load_image_file(os.path.join("known_faces", filename))
            encodings = face_recognition.face_encodings(image)
            if encodings:
                known_face_encodings.append(encodings[0])
                known_face_names.append(name)
            return redirect(url_for('index'))
    return render_template("register.html")

# ----------------------------
# Run app
# ----------------------------
if __name__ == "__main__":
    app.run(debug=True)
