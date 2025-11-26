from ultralytics import YOLO
import numpy as np

class Detector:
    def __init__(self, model_path):
        self.model = YOLO(model_path)

    def detect(self, frame):
        """
        Retorna deteções em formato organizado:
        {
            "players": [ { "bbox": [x1,y1,x2,y2], "conf": 0.87 } ],
            "ball": [ { "bbox": [...], "conf": ... } ]
        }
        """
        results = self.model(frame, imgsz=960)[0]

        detections = {
            "players": [],
            "ball": []
        }

        for box in results.boxes:
            cls = int(box.cls[0])
            conf = float(box.conf[0])
            x1, y1, x2, y2 = box.xyxy[0].tolist()

            if cls == 0 and conf > 0.3:  # person
                detections["players"].append({
                    "bbox": [x1, y1, x2, y2],
                    "conf": conf
                })

            if cls == 32 and conf > 0.20:  # sports ball
                detections["ball"].append({
                    "bbox": [x1, y1, x2, y2],
                    "conf": conf
                })

        return detections
