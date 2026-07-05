import base64
import requests
import cv2
import json
from dotenv import load_dotenv
import os
load_dotenv()
api_key = os.getenv("API_KEY")


def crop_image(image_path, bbox, output_path="cropped_tool.jpg"):
    """
    image_path : str
        Path to the input image
    bbox : tuple
        Bounding box (x1, y1, x2, y2)
    output_path : str
        Path to save the cropped image
    """

    image = cv2.imread(image_path)

    if image is None:
        raise ValueError("Image could not be loaded.")

    height, width = image.shape[:2]
    x1, y1, x2, y2 = bbox
    x1 = int(x1)
    y1 = int(y1)
    x2 = int(x2)
    y2 = int(y2)

    # Ensure bbox is inside image bounds
    x1 = max(0, min(x1, width))
    x2 = max(0, min(x2, width))
    y1 = max(0, min(y1, height))
    y2 = max(0, min(y2, height))

    if x2 <= x1 or y2 <= y1:
        raise ValueError("Invalid bounding box")

    # Crop image
    cropped = image[y1:y2, x1:x2]

    # Save cropped image
    cv2.imwrite(output_path, cropped)
    return cropped



def encode_image(image):
    success, buffer = cv2.imencode(".jpg", image)
    if not success:
        raise ValueError("Failed to encode image.")
    return base64.b64encode(buffer).decode("utf-8")


# send request to GPT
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
                        "text": "This cropped image should contain a single construction tool or piece of equipment lying on the ground.\n\nGoals:\n1. Identify the object.\n2. Assess the hazard for robot navigation.\n3. Provide an avoidance recommendation.\n\nReturn valid JSON only with the following fields:\n- label (string)\n- confidence (\"low\"|\"medium\"|\"high\")\n- hazard (\"yes\"|\"no\"|\"uncertain\")\n- hazard_type (list of strings)\n- severity (\"low\"|\"medium\"|\"high\")\n- avoidance (string, one sentence instruction for the robot)\n- notes (string, optional; mention occlusion/blur or alternative labels)\n\nSafety rule: If uncertain, mark hazard=\"uncertain\" and choose conservative avoidance."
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
    return response.json()


cropped = crop_image("real_images/drill_0.png", (583.5183715820312, 132.625732421875, 693.7532958984375,401.15045166015625), "cropped_tool.jpg")
image_b64 = encode_image(cropped)

result = ask_gpt(image_b64)

print(json.dumps(result, indent=2))

