import cv2
import numpy as np
import os
import tkinter as tk

# Paths
data_root = r"D:/Photos/OneDrive/Desktop/MiniPoject1/DataCollection"
metadata_path = r"D:/Photos/OneDrive/Desktop/MiniPoject1/FaceDetectionProject/user_data.txt"

# Load metadata
def load_metadata():
    user_data = {}
    if os.path.exists(metadata_path):
        with open(metadata_path, 'r', encoding='utf-8') as file:
            for line in file:
                parts = line.strip().split(',')
                if len(parts) == 6:
                    roll_no, name, section, leetcode_q, codechef_rating, course = parts
                    user_data[roll_no] = {
                        "name": name,
                        "section": section,
                        "leetcode_q": leetcode_q,
                        "codechef_rating": codechef_rating,
                        "course": course
                    }
    return user_data

# Prepare training data
Training_Data, Labels = [], []
label_map = {}
all_users = [d for d in os.listdir(data_root) if os.path.isdir(os.path.join(data_root, d))]

for label, roll_no in enumerate(all_users):
    user_path = os.path.join(data_root, roll_no)
    onlyfiles = [f for f in os.listdir(user_path) if f.lower().endswith(('.jpg', '.png', '.jpeg'))]
    for file in onlyfiles:
        image_path = os.path.join(user_path, file)
        img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
        if img is not None:
            Training_Data.append(np.asarray(img, dtype=np.uint8))
            Labels.append(label)
    label_map[label] = roll_no

if len(Training_Data) < 1:
    print("❌ Need at least 1 user with images to train.")
    exit()

Labels = np.asarray(Labels, dtype=np.int32)

# Train model
model = cv2.face.LBPHFaceRecognizer_create()
model.train(Training_Data, Labels)
print("✅ Training complete!")

# Haar Cascade
face_classifier = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

def face_detector(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    faces = face_classifier.detectMultiScale(gray, 1.3, 5)
    if len(faces) == 0:
        return img, None
    (x, y, w, h) = faces[0]
    cv2.rectangle(img, (x, y), (x+w, y+h), (255, 255, 0), 2)
    roi = gray[y:y+h, x:x+w]
    roi = cv2.resize(roi, (200, 200))
    return img, roi

def start_recognition():
    cap = cv2.VideoCapture(0)
    while True:
        ret, frame = cap.read()
        if not ret:
            print("❌ Cannot access camera.")
            break
        frame = cv2.flip(frame, 1)

        user_data = load_metadata()  # ✅ reload latest metadata
        image, face = face_detector(frame)
        if face is not None:
            label, confidence = model.predict(face)
            if confidence < 80:  # ✅ relaxed threshold
                roll_no = label_map[label]
                info = user_data.get(roll_no, {})
                cv2.putText(image, f"Name: {info.get('name','Unknown')}", (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                cv2.putText(image, f"Roll: {roll_no}", (10, 60),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                cv2.putText(image, f"Section: {info.get('section','Unknown')}", (10, 90),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                cv2.putText(image, f"LeetCode Q: {info.get('leetcode_q','Unknown')}", (10, 120),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                cv2.putText(image, f"CodeChef: {info.get('codechef_rating','Unknown')}", (10, 150),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                cv2.putText(image, f"Course: {info.get('course','Unknown')}", (10, 180),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            else:
                cv2.putText(image, "Unknown", (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
        else:
            cv2.putText(image, "No Face", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 0, 0), 2)

        cv2.imshow("Face Recognition", image)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

# Tkinter UI
root = tk.Tk()
root.title("Face Recognition")
tk.Button(root, text="Start Recognition", command=start_recognition,
          font=("Arial", 14)).pack(pady=20)
root.mainloop()
