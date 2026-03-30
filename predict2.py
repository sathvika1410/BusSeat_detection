from inference_sdk import InferenceHTTPClient
import cv2

CLIENT = InferenceHTTPClient(
    api_url="https://serverless.roboflow.com",
    api_key="IP63dP1qECsmU6qLuOz8"
)

image_path = "test4.jpg"

result = CLIENT.infer(image_path, model_id="my-first-project-ngorg/2")

print(result)

image = cv2.imread(image_path)

if image is None:
    print("Image not found. Check file path.")
    exit()

if "predictions" in result and len(result["predictions"]) > 0:

    for prediction in result["predictions"]:

        x = int(prediction["x"])
        y = int(prediction["y"])
        w = int(prediction["width"])
        h = int(prediction["height"])

        label = prediction["class"]

        cv2.rectangle(
            image,
            (x - w // 2, y - h // 2),
            (x + w // 2, y + h // 2),
            (0, 255, 0),
            2
        )

        cv2.putText(
            image,
            label,
            (x - 40, y - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            2
        )

else:
    print("No seats detected in this image")

cv2.imshow("Prediction", image)
cv2.waitKey(0)
cv2.destroyAllWindows()