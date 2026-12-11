# Українські назви категорій
EMOTION_LABELS = {
    "angry": "Злість",
    "disgust": "Відраза",
    "fear": "Страх",
    "happy": "Радість",
    "sad": "Сум",
    "surprise": "Здивування",
    "neutral": "Нейтральність"
}

# Англійські назви для OpenCV
EMOTION_COLORS = {
    "angry": (0, 0, 255),
    "disgust": (0, 128, 0),
    "fear": (128, 0, 128),
    "happy": (0, 200, 0),
    "sad": (255, 100, 0),
    "surprise": (0, 165, 255),
    "neutral": (160, 160, 160)
}

# Підтримувані формати зображень
SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}

# Максимальний розмір файлу
MAX_FILE_SIZE_MB = 20

# Максимальна кількість пікселів
MAX_IMAGE_PIXELS = 25_000_000

# Алгоритм виявлення облич за замовчуванням
DEFAULT_DETECTOR = "opencv"