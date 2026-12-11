import sys
import tensorflow as tf
import keras
import cv2
import numpy as np
import streamlit as st

from importlib.metadata import version
from deepface import DeepFace

print("\n=== EmotionAI: Environment Check ===\n")

print("Python:", sys.version.split()[0])
print("TensorFlow:", tf.__version__)
print("Keras:", keras.__version__)
print("OpenCV:", cv2.__version__)
print("NumPy:", np.__version__)
print("Streamlit:", st.__version__)
print("DeepFace:", version("deepface"))

print("\nCPU:", tf.config.list_physical_devices("CPU"))
print("GPU:", tf.config.list_physical_devices("GPU"))

print("\nAll libraries imported successfully!")
