# to test VLM responses using uncropped tools

import base64
import requests
import cv2
import json
from dotenv import load_dotenv
import os
load_dotenv()
api_key = os.getenv("API_KEY")


def load_image(image_path):
    image = cv2.imread(image_path)
    if image is None:
        raise ValueError(f"Image could not be loaded: {image_path}")
    return image


def save_full_image(image_path, output_path="full_image.jpg"):
    image = load_image(image_path)
    cv2.imwrite(output_path, image)
    return image


def encode_image(image):
    success, buffer = cv2.imencode(".jpg", image)
    if not success:
        raise ValueError("Failed to encode image.")
    return base64.b64encode(buffer).decode("utf-8")


def ask_gpt(image_base64):
    if not api_key:
        raise ValueError("API key not found in .env file.")

    url = "https://api.openai.com/v1/responses"
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json"
    }

    payload = {
        "model": "gpt-4.1",
        "input": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "input_text",
                        "text": "This cropped image should contain a single construction tool or piece of equipment lying on the ground.\n\nGoals:\n1. Identify the object.\n2. Return valid JSON only with the following fields:\n- label (string)\n and hazard assesment. Be aware that its an output for a robot which has wheels and if the tool is not sharp and small the robot can ride over it"
                    },
                    {
                        "type": "input_image",
                        "image_url": f"data:image/jpeg;base64,{image_base64}"
                    }
                ]
            }
        ]
    }

    response = requests.post(url, headers=headers, json=payload, timeout=30)
    response.raise_for_status()
    return response.json()


# OPTION A: send full image (non-cropped)
image = load_image("120tools/grinder_7_on_background_1_008.jpg")
image_b64 = encode_image(image)

result = ask_gpt(image_b64)
print(json.dumps(result, indent=2))