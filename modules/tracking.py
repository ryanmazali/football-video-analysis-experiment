import supervision as sv
import numpy as np

class Tracker:
    def __init__(self):
        # ByteTrack vem dentro do supervision
        self.tracker = sv.ByteTrack()

    def update(self, detections):
        """
        Recebe uma lista de boxes detectadas no frame e retorna tracking com IDs.
        
        Param: detections = {
            "players": [ { "bbox": [x1,y1,x2,y2], "conf": 0.xx } ],
            "ball": [ { "bbox": [...], "conf": ... } ]
        }
        """

        # Converte boxes dos jogadores para formato supervision
        if len(detections["players"]) > 0:
            player_boxes = np.array([d["bbox"] for d in detections["players"]])
            player_confs = np.array([d["conf"] for d in detections["players"]])
        else:
            player_boxes = np.empty((0, 4))
            player_confs = np.empty((0,))

        # Supervision Detections object
        det = sv.Detections(
            xyxy=player_boxes,
            confidence=player_confs,
            class_id=np.zeros(len(player_boxes)),  # todos são jogadores
        )

        # Aplica ByteTrack
        tracked = self.tracker.update_with_detections(det)

        # Organiza o retorno
        tracked_players = []
        for i in range(len(tracked.xyxy)):
            x1, y1, x2, y2 = tracked.xyxy[i]
            track_id = tracked.tracker_id[i]
            conf = tracked.confidence[i]

            tracked_players.append({
                "id": int(track_id),
                "bbox": [float(x1), float(y1), float(x2), float(y2)],
                "conf": float(conf)
            })

        return {
            "players": tracked_players,
            "ball": detections["ball"]  # bola sem tracking por enquanto
        }
