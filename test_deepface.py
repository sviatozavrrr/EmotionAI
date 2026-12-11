from pathlib import Path
from time import perf_counter
from deepface import DeepFace

image_path = Path(__file__).parent / "test.jpg"

if not image_path.is_file():
    raise FileNotFoundError(f"Image not found: {image_path}")

print("Analyzing image...")

start_time = perf_counter()

results = DeepFace.analyze(
    img_path=str(image_path),
    actions=["emotion"],
    detector_backend="opencv",
    enforce_detection=True,
    align=True
)

elapsed_time = perf_counter() - start_time

print(f"\nDetected faces: {len(results)}")

for index, result in enumerate(results, start=1):

    print(f"\n=== Face {index} ===")

    print("Dominant expression:",
          result["dominant_emotion"])

    print("\nExpression scores:")

    emotions = sorted(
        result["emotion"].items(),
        key=lambda item: item[1],
        reverse=True
    )

    for emotion, score in emotions:
        print(f"{emotion:10}: {score:.2f}%")

    print("\nFace region:", result["region"])

print(f"\nProcessing time: {elapsed_time:.2f} seconds")