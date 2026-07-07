import os
import re
import time
import difflib
import string
import threading
from itertools import count

import numpy as np
import speech_recognition as sr
from easygui import buttonbox
from PIL import Image, ImageTk
import tkinter as tk

# -------------------------
# Config
# -------------------------
ASSETS_DIR = os.path.join("assets")
GIF_DIR = os.path.join(ASSETS_DIR, "ISL_Gifs")
LETTERS_DIR = os.path.join(ASSETS_DIR, "letters")

SUPPORTED = [
    'any questions', 'are you angry', 'are you busy', 'are you hungry', 'are you sick',
    'be careful', 'can we meet tomorrow', 'did you book tickets', 'did you finish homework',
    'do you go to office', 'do you have money', 'do you want something to drink',
    'do you want tea or coffee', 'do you watch tv', 'dont worry', 'flower is beautiful',
    'good afternoon', 'good evening', 'good morning', 'good night', 'good question',
    'had your lunch', 'happy journey', 'hello what is your name', 'how many people are there in your family',
    'i am a clerk', 'i am bore doing nothing', 'i am fine', 'i am sorry', 'i am thinking', 'i am tired',
    'i dont understand anything', 'i go to a theatre', 'i love to shop', 'i had to say something but i forgot',
    'i have headache', 'i like pink colour', 'i live in nagpur', 'lets go for lunch', 'my mother is a homemaker',
    'my name is john', 'nice to meet you', 'no smoking please', 'open the door', 'please call me later',
    'please clean the room', 'please give me your pen', 'please use dustbin dont throw garbage',
    'please wait for sometime', 'shall i help you', 'shall we go together tommorow',
    'sign language interpreter', 'sit down', 'stand up', 'take care', 'there was traffic jam',
    'wait i am thinking', 'what are you doing', 'what is the problem', 'what is todays date',
    'what is your father do', 'what is your job', 'what is your mobile number', 'what is your name',
    'whats up', 'when is your interview', 'when we will go', 'where do you stay',
    'where is the bathroom', 'where is the police station', 'you are wrong',
    'hello', 'thanks', 'sorry', 'please', 'yes', 'no'
]

# -------------------------
# Utils
# -------------------------
def normalize_text(s: str) -> str:
    s = s.lower()
    s = s.translate(str.maketrans("", "", string.punctuation))
    s = re.sub(r"\s+", " ", s).strip()
    return s

def tokenize(s: str):
    return re.findall(r"[a-zA-Z']+|\d+|[^\s]", s.lower())

def best_supported_match(query: str, possibilities, cutoff=0.75):
    query = normalize_text(query)
    match = difflib.get_close_matches(query, possibilities, n=1, cutoff=cutoff)
    return match[0] if match else None

def gif_path_for(phrase: str):
    filename = f"{normalize_text(phrase)}.gif"
    p = os.path.join(GIF_DIR, filename)
    return p if os.path.isfile(p) else None

def letter_path(ch: str):
    fname_lower = f"{ch.lower()}.jpg"
    fname_lower_png = f"{ch.lower()}.png"
    p1 = os.path.join(LETTERS_DIR, fname_lower)
    p2 = os.path.join(LETTERS_DIR, fname_lower_png)
    if os.path.isfile(p1):
        return p1
    if os.path.isfile(p2):
        return p2
    return None

# -------------------------
# Tkinter GIF Player
# -------------------------
class GifPlayer(tk.Label):
    def __init__(self, master):
        super().__init__(master, bg="black")
        self.frames = []
        self.delay = 100
        self.loc = 0
        self.max_width = 700
        self.max_height = 450

    def load(self, img_path):
        try:
            im = Image.open(img_path)
        except Exception as e:
            print(f"[WARN] Could not open {img_path}: {e}")
            return
        self.frames = []
        self.loc = 0

        def resize_frame(img):
            w, h = img.size
            ratio = min(self.max_width / w, self.max_height / h)
            new_size = (int(w * ratio), int(h * ratio))
            return img.resize(new_size, Image.Resampling.LANCZOS)

        try:
            for _ in count(1):
                frame = resize_frame(im.copy())
                self.frames.append(ImageTk.PhotoImage(frame))
                im.seek(im.tell() + 1)
        except EOFError:
            pass
        self.delay = im.info.get('duration', 100)

        if self.frames:
            self.config(image=self.frames[0])
            self.after(self.delay, self._next_frame)

    def _next_frame(self):
        if not self.frames:
            return
        self.loc = (self.loc + 1) % len(self.frames)
        self.config(image=self.frames[self.loc])
        self.after(self.delay, self._next_frame)

# -------------------------
# App Window
# -------------------------
class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Text → ISL Sign (GIF)")
        self.configure(bg="black")
        self.geometry("720x520")
        self.player = GifPlayer(self)
        self.player.pack(expand=True, fill="both")
        self.status = tk.Label(self, text="Ready", bg="#111", fg="#ddd")
        self.status.pack(fill="x")

    def show_gif(self, path, caption=None):
        if caption:
            self.status.config(text=caption)
        self.player.load(path)

    def show_text(self, txt, duration=1.5):
        self.status.config(text=txt)
        self.update_idletasks()
        time.sleep(duration)

# -------------------------
# Rendering pipeline
# -------------------------
def display_phrase(app: App, phrase: str):
    phrase_n = normalize_text(phrase)
    p = gif_path_for(phrase_n)
    if p:
        app.show_gif(p, caption=f"Phrase: {phrase_n}")
        time.sleep(1.0)
        return True

    m = best_supported_match(phrase_n, SUPPORTED, cutoff=0.82)
    if m:
        p2 = gif_path_for(m)
        if p2:
            app.show_gif(p2, caption=f"Closest: {m}")
            time.sleep(1.0)
            return True

    tokens = tokenize(phrase_n)
    any_shown = False
    for t in tokens:
        if t.isalpha():
            gp = gif_path_for(t)
            if gp:
                app.show_gif(gp, caption=f"Word: {t}")
                app.update_idletasks()
                time.sleep(0.8)
                any_shown = True
            else:
                for ch in t:
                    lp = letter_path(ch)
                    if lp:
                        app.show_gif(lp, caption=f"Letter: {ch.upper()}")
                        app.update_idletasks()
                        time.sleep(0.6)
                        any_shown = True
        time.sleep(0.4)
    return any_shown

# -------------------------
# Voice Engine
# -------------------------
class VoiceEngine:
    def __init__(self, app: App):
        self.r = sr.Recognizer()
        self.mic = sr.Microphone()
        self.app = app
        self.stop_flag = False

    def listen_loop(self):
        with self.mic as source:
            self.r.adjust_for_ambient_noise(source, duration=0.8)
            self.app.show_text("Listening… say 'goodbye' to stop.", 1)
            while not self.stop_flag:
                try:
                    audio = self.r.listen(source, timeout=None, phrase_time_limit=7)
                    text = self.r.recognize_google(audio).lower()
                    text = normalize_text(text)
                    print(f"[You] {text}")
                    if text in ("goodbye", "good bye", "bye"):
                        self.app.show_text("Goodbye 👋", 1.5)
                        break
                    ok = display_phrase(self.app, text)
                    if not ok:
                        self.app.show_text(f"No sign found for: {text}", 1.5)
                except sr.UnknownValueError:
                    self.app.show_text("Sorry, I didn't catch that.", 1.5)
                except Exception as e:
                    self.app.show_text(f"Error: {e}", 1.5)

    def start(self):
        self.stop_flag = False
        threading.Thread(target=self.listen_loop, daemon=True).start()

# -------------------------
# Menu
# -------------------------
def run_menu(app: App):
    import tkinter.simpledialog as sd
    while True:
        choice = buttonbox("HEARING IMPAIRMENT ASSISTANT", image=None,
                           choices=["🎙️ Live Voice", "⌨️ Type Text", "❌ Exit"])

        if choice == "🎙️ Live Voice":
            ve = VoiceEngine(app)
            ve.start()

        elif choice == "⌨️ Type Text":
            text = sd.askstring("Text → Sign", "Enter text:", parent=app)
            if text:
                ok = display_phrase(app, text)
                if not ok:
                    app.show_text(f"No sign found for: {text}", 1.8)

        elif choice == "❌ Exit":
            app.destroy()
            break

# -------------------------
# Main
# -------------------------
if __name__ == "__main__":
    os.makedirs(GIF_DIR, exist_ok=True)
    os.makedirs(LETTERS_DIR, exist_ok=True)
    app = App()
    threading.Thread(target=run_menu, args=(app,), daemon=True).start()
    app.mainloop()
