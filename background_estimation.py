import os
import requests
import json
import base64
import zipfile
from PIL import Image
from dotenv import load_dotenv
from pathlib import Path
import shutil

load_dotenv()

api_key = os.getenv("API_KEY")

ZIP_FILE = "Copy of rgb.zip"
EXTRACT_FOLDER = "construction_images"

if not os.path.exists(EXTRACT_FOLDER):
    print("Extracting ZIP...")

    with zipfile.ZipFile(ZIP_FILE, "r") as zip_ref:
        zip_ref.extractall(EXTRACT_FOLDER)

    print("Done.")


OUTPUT_FOLDER = "selected_backgrounds"
RESULTS_FILE = "results.jsonl"


os.makedirs(OUTPUT_FOLDER, exist_ok=True)


def resize_image(image_path, max_size=1024):

    img = Image.open(image_path).convert("RGB")

    w, h = img.size

    scale = min(max_size / w, max_size / h, 1)

    if scale < 1:
        img = img.resize(
            (int(w * scale), int(h * scale))
        )

    return img


def encode_image(img):

    from io import BytesIO

    buffer = BytesIO()

    img.save(buffer, format="JPEG", quality=90)

    return base64.b64encode(buffer.getvalue()).decode("utf-8")


def ask_gpt(image_base64):

    url = "https://api.openai.com/v1/responses"

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json"
    }

    prompt = """
You are evaluating construction site backgrounds for synthetic data generation.

The images will be used to place construction tools on the ground.

The final application is a robot-mounted camera that primarily observes tools from an almost vertical viewpoint.

Evaluate ONLY the background.

Scoring criteria:

1. floor_visibility (0-10)
How much usable floor is visible?
0 = invisible
10 = perfectly visible

2. camera_angle (0-10)
10 = perfectly top-down
8 = steep downward angle
5 = moderate angle
0 = horizontal

3. camera_distance (0-10)
10 = camera is close to the floor
0 = very far away

4. placement_area (0-10)
10 = Large open floor area. Multiple tools could be placed without overlapping existing objects
8 = Mostly open floor with only minor obstacles
5 = Some usable floor, but placement options are limited
2 = Very little free floor available
0 = No suitable floor area for placing tools


5. darkness (0-10)
10 = Well-lit image. The floor is clearly visible and easy to inspect.
8 = Slightly dim, but the floor is still clearly visible.
5 = Noticeably dark, with some loss of floor details.
2 = Very dark. Most floor details are difficult to distinguish.
0 = Extremely dark. The floor is barely or not visible at all.


6. overall (0-10)
overall should be your final holistic score for this background.
It must consider all other metrics together, not just one metric in isolation.
Higher overall means a better background for placing tools on the ground.


Return VALID JSON ONLY.

  "floor_visibility": number,
  "camera_angle": number,
  "camera_distance": number,
  "placement_area": number,
  "darkness": number,
  "overall": number,
  "usable": true,
  "reason": "One sentence."
}
Do not output anything except JSON.
"""

    payload = {
        "model": "gpt-4.1",
        "input": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "input_text",
                        "text": prompt
                    },
                    {
                        "type": "input_image",
                        "image_url": f"data:image/jpeg;base64,{image_base64}"
                    }
                ]
            }
        ]
    }

    response = requests.post(
        url,
        headers=headers,
        json=payload,
        timeout=60
    )

    return response.json()


def process_image(image_path):

    img = resize_image(image_path)

    image_b64 = encode_image(img)

    response = ask_gpt(image_b64)

    text = response["output"][0]["content"][0]["text"]

    result = json.loads(text)

    result["filename"] = str(image_path)

    return result


def save_result(to_save):

    with open(RESULTS_FILE, "a") as f:
        f.write(json.dumps(to_save) + "\n")




image_files = []

for ext in ["*.jpg", "*.jpeg", "*.png", "*.bmp"]:

    image_files.extend(
        Path(EXTRACT_FOLDER).rglob(ext)
    )

print(f"Testing with {len(image_files)} images.")
results = []
for image in image_files:

    print(image.name)

    try:
        result = process_image(image)
        save_result(result)
        results.append(result)
    except Exception as e:

        print(e)




results.sort(
    key=lambda x: x["overall"],
    reverse=True
)



os.makedirs("selected_backgrounds", exist_ok=True)
for r in results[:100]:

    shutil.copy(
        r["filename"],
        os.path.join(
            "selected_backgrounds",
            Path(r["filename"]).name
        )
    )