import cv2
import os
import tkinter as tk
from tkinter import messagebox
from PIL import Image, ImageTk
import threading

face_classifier = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

def face_extractor(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    faces = face_classifier.detectMultiScale(gray, 1.3, 5)
    if len(faces) == 0:
        return None
    (x, y, w, h) = faces[0]  # First face only
    return img[y:y+h, x:x+w]

def start_face_collection(name, roll_no, section, leetcode_q, codechef_rating, course):
    data_path = f'D:/Photos/OneDrive/Desktop/MiniPoject1/DataCollection/{roll_no}'
    os.makedirs(data_path, exist_ok=True)
    metadata_path = 'D:/Photos/OneDrive/Desktop/MiniPoject1/FaceDetectionProject/user_data.txt'
    
    # Avoid duplicate roll_no
    if os.path.exists(metadata_path):
        with open(metadata_path, 'r') as f:
            if any(roll_no in line for line in f):
                messagebox.showwarning("Warning", "Roll number already exists!")
                return
    
    # Save metadata
    with open(metadata_path, 'a') as file:
        file.write(f"{roll_no},{name},{section},{leetcode_q},{codechef_rating},{course}\n")

    # Run OpenCV capture in separate thread
    def capture():
        cap = cv2.VideoCapture(0)
        count = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            frame = cv2.flip(frame, 1)
            face = face_extractor(frame)
            if face is not None:
                count += 1
                face = cv2.resize(face, (200, 200))   # ✅ match training size
                gray_face = cv2.cvtColor(face, cv2.COLOR_BGR2GRAY)
                cv2.imwrite(f'{data_path}/{count}.jpg', gray_face)
                cv2.putText(face, f"Image {count}/100", (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                cv2.imshow('Face Capture', face)
            if cv2.waitKey(1) == 13 or count == 100:  # Enter key or 100 samples
                break
        cap.release()
        cv2.destroyAllWindows()
        messagebox.showinfo("Success", f"Collected {count} images for {name}.")
        root.quit()   # ✅ safely exit Tkinter loop after success

    threading.Thread(target=capture).start()  # run in new thread

def submit():
    name = entry_name.get()
    roll_no = entry_roll_no.get()
    section = entry_section.get()
    leetcode_q = entry_leetcode_q.get()
    codechef_rating = entry_codechef_rating.get()
    course = entry_course.get()
    if all([name, roll_no, section, leetcode_q, codechef_rating, course]):
        start_face_collection(name, roll_no, section, leetcode_q, codechef_rating, course)
    else:
        messagebox.showwarning("Warning", "Fill all fields!")

# GUI
root = tk.Tk()
root.title("Face Data Collection")
root.geometry("800x400")

# Load image safely
image_path = 'D:/Photos/OneDrive/Desktop/MiniPoject1/FaceDetectionProject/face_detect_image.png'
if os.path.exists(image_path):
    img = Image.open(image_path).resize((400, 400))
    img = ImageTk.PhotoImage(img)
    tk.Label(root, image=img).grid(row=0, column=0, rowspan=7)
else:
    tk.Label(root, text="FACE\nREGISTRATION", font=("Arial", 20)).grid(row=0, column=0, rowspan=7)

# Form Fields
labels = ["Name:", "Roll No:", "Section:", "LeetCode Q:", "CodeChef Rating:", "Course:"]
entries = []
for i, label in enumerate(labels):
    tk.Label(root, text=label).grid(row=i, column=1, padx=10, pady=10)
    entry = tk.Entry(root)
    entry.grid(row=i, column=2, padx=10, pady=10)
    entries.append(entry)

entry_name, entry_roll_no, entry_section, entry_leetcode_q, entry_codechef_rating, entry_course = entries
tk.Button(root, text="Submit", command=submit).grid(row=6, column=1, columnspan=2, pady=20)

root.mainloop()
