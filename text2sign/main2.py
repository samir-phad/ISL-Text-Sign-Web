import os
import string

# ------------------ LETTERS ------------------
arr = list(string.ascii_lowercase)

# ------------------ CLEAN TEXT ------------------
def clean_text(text):
    text = text.lower().strip()

    for c in string.punctuation:
        text = text.replace(c, "")

    text = " ".join(text.split())
    return text


# ------------------ NORMALIZE ------------------
def normalize(text):
    return "".join(text.lower().split())


# ------------------ FIND GIF ------------------
def find_gif(text):
    folder = "static/ISL_Gifs"
    text_norm = normalize(text)

    for file in os.listdir(folder):
        if file.endswith(".gif"):
            name = file[:-4]
            name_norm = normalize(name)

            if name_norm == text_norm:
                return f"static/ISL_Gifs/{file}"

    return None


# ------------------ TEXT TO SIGN ------------------
def text_to_sign(text):
    text = clean_text(text)

    # FULL MATCH
    gif_path = find_gif(text)
    if gif_path:
        return gif_path

    # WORD MATCH
    for word in text.split():
        gif_path = find_gif(word)
        if gif_path:
            return gif_path

    # LETTER MODE
    letter_images = []

    for ch in text:
        if ch in arr:
            path = f"static/letters/{ch}.jpg"
            if os.path.exists(path):
                letter_images.append(path)

    return letter_images