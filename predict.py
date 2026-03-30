from inference_sdk import InferenceHTTPClient
import cv2

# Initialize client
CLIENT = InferenceHTTPClient(
    api_url="https://serverless.roboflow.com",
    api_key="IP63dP1qECsmU6qLuoZ8"
)

# Image path
image_path = "test4.jpg"

# Run inference
result = CLIENT.infer(image_path, model_id="my-first-project-ngorg/2")

print(result)

# Draw bounding boxes
image = cv2.imread(image_path)

for prediction in result["predictions"]:
    x = int(prediction["x"])
    y = int(prediction["y"])
    w = int(prediction["width"])
    h = int(prediction["height"])

    cv2.rectangle(
        image,
        (x - w // 2, y - h // 2),
        (x + w // 2, y + h // 2),
        (0, 255, 0),
        2
    )

cv2.imshow("Prediction", image)
cv2.waitKey(0)
cv2.destroyAllWindows()