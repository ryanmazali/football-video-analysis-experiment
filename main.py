import cv2
import os
import argparse
import pandas as pd
import math
import numpy as np

from modules.detection import Detector
from modules.tracking import Tracker


def get_center(bbox):
    x1, y1, x2, y2 = bbox
    cx = (x1 + x2) / 2
    cy = (y1 + y2) / 2
    return cx, cy


def get_foot(bbox):
    x1, y1, x2, y2 = bbox
    cx = (x1 + x2) / 2
    cy = y2  # parte de baixo ≈ pé
    return cx, cy


def get_jersey_color(frame_hsv, bbox):
    """
    Pega a cor da camisa:
    - usa só região central do tronco
    - tenta remover pixels de grama (verde)
    """
    h, w, _ = frame_hsv.shape
    x1, y1, x2, y2 = map(int, bbox)

    x1 = max(0, x1)
    y1 = max(0, y1)
    x2 = min(w - 1, x2)
    y2 = min(h - 1, y2)

    if x2 <= x1 or y2 <= y1:
        return np.array([0, 0, 0], dtype=np.float32)

    bw = x2 - x1
    bh = y2 - y1

    # tronco: meio da largura, 10% a 60% da altura
    torso_x1 = x1 + int(bw * 0.25)
    torso_x2 = x2 - int(bw * 0.25)
    torso_y1 = y1 + int(bh * 0.10)
    torso_y2 = y1 + int(bh * 0.60)

    torso_x1 = max(x1, torso_x1)
    torso_x2 = min(x2, torso_x2)
    torso_y1 = max(y1, torso_y1)
    torso_y2 = min(y2, torso_y2)

    roi = frame_hsv[torso_y1:torso_y2, torso_x1:torso_x2]

    if roi.size == 0:
        return np.array([0, 0, 0], dtype=np.float32)

    H = roi[:, :, 0]
    S = roi[:, :, 1]
    V = roi[:, :, 2]

    # grama: H ~ [35, 90] e S alto
    grass_mask = (H >= 35) & (H <= 90) & (S > 40)
    non_grass = roi[~grass_mask]

    if non_grass.size == 0:
        non_grass = roi.reshape(-1, 3)

    mean_color = non_grass.reshape(-1, 3).mean(axis=0)
    return mean_color.astype(np.float32)


def is_yellow(hsv_color):
    """
    Heurística bem rígida para amarelo (árbitro).
    H em faixa estreita e saturação + brilho bem altos.
    """
    h, s, v = hsv_color  # H:0-179, S,V:0-255

    return (22 <= h <= 36) and (s >= 140) and (v >= 150)



def process_video(video_path, model_path, output_path, show=True):
    # --- validações iniciais ---
    if not os.path.exists(video_path):
        print(f"❌ Vídeo não encontrado: {video_path}")
        return

    if not os.path.exists(model_path):
        print(f"❌ Modelo YOLO não encontrado: {model_path}")
        return

    print("🔍 Carregando detector...")
    detector = Detector(model_path)
    tracker = Tracker()

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"❌ Erro ao abrir o vídeo: {video_path}")
        return

    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    print("▶ Processando frames... (aperte Q para parar)")

    frame_index = 0
    frame_stats = []

    current_owner_id = None

    player_team = {}      # track_id -> "time1", "time2" ou "ref"
    player_color = {}     # track_id -> cor média HSV
    team_colors = {}      # "time1"/"time2" -> cor média
    

    max_ball_distance = height * 0.05  # raio p/ posse (5% da altura)

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_index += 1
        time_sec = frame_index / fps

        # 1) detecção
        detections = detector.detect(frame)

        # 2) tracking
        tracked = tracker.update(detections)

        # 3) posição da bola
        ball_center = None
        if len(tracked["ball"]) > 0:
            best_ball = max(tracked["ball"], key=lambda b: b["conf"])
            ball_center = get_center(best_ball["bbox"])

        # 4) classificação por cor (time / árbitro)
        frame_hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

        for p in tracked["players"]:
            tid = p["id"]
            bbox = p["bbox"]

            # cor da camisa
            jersey_color = get_jersey_color(frame_hsv, bbox)

            # suaviza a cor
            if tid in player_color:
                player_color[tid] = (player_color[tid] * 0.8) + (jersey_color * 0.2)
            else:
                player_color[tid] = jersey_color

            c = player_color[tid]

            # se ainda não classificamos esse jogador:
            if tid not in player_team:
                # 1) primeiro, tenta árbitro (amarelo forte)
                if is_yellow(c):
                    player_team[tid] = "ref"
                else:
                    # 2) depois, define time1/time2 pela cor dominante
                    if "time1" not in team_colors:
                        team_colors["time1"] = c
                        player_team[tid] = "time1"
                    elif "time2" not in team_colors:
                        diff = np.linalg.norm(c - team_colors["time1"])
                        if diff > 15:
                            team_colors["time2"] = c
                            player_team[tid] = "time2"
                        else:
                            player_team[tid] = "time1"
                    else:
                        d1 = np.linalg.norm(c - team_colors["time1"])
                        d2 = np.linalg.norm(c - team_colors["time2"])
                        player_team[tid] = "time1" if d1 < d2 else "time2"


        # 5) posse da bola (bola no pé)
        candidate_owner_id = None
        min_dist = float("inf")

        if ball_center is not None and len(tracked["players"]) > 0:
            bx, by = ball_center
            for p in tracked["players"]:
                px, py = get_foot(p["bbox"])
                dist = math.dist((bx, by), (px, py))
                if dist < min_dist:
                    min_dist = dist
                    candidate_owner_id = p["id"]

        if candidate_owner_id is not None and min_dist < max_ball_distance:
            current_owner_id = candidate_owner_id
        # senão: mantém o dono antigo

        # 6) desenhar jogadores
        for p in tracked["players"]:
            x1, y1, x2, y2 = map(int, p["bbox"])
            track_id = p["id"]
            conf = p["conf"]

            has_ball = (track_id == current_owner_id)
            team = player_team.get(track_id, "unknown")

            if team == "ref":
                color = (0, 255, 255)   # árbitro
            elif team == "time1":
                color = (255, 0, 0)     # time 1 (azul)
            elif team == "time2":
                color = (0, 0, 255)     # time 2 (vermelho)
            else:
                color = (0, 255, 0)     # desconhecido

            if has_ball:
                color = (0, 255, 255)   # destaque c/ bola

            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            label = f"ID {track_id} ({team})"
            cv2.putText(
                frame,
                label,
                (x1, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                color,
                2
            )

            cx, cy = get_center(p["bbox"])
            frame_stats.append({
                "frame": frame_index,
                "time_sec": time_sec,
                "player_id": track_id,
                "x": cx,
                "y": cy,
                "has_ball": has_ball,
                "team": team
            })

        # 7) desenhar bola
        if ball_center is not None:
            bx, by = ball_center
            for b in tracked["ball"]:
                x1, y1, x2, y2 = map(int, b["bbox"])
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 2)
            cv2.circle(frame, (int(bx), int(by)), 6, (0, 0, 255), -1)
            cv2.putText(
                frame,
                "BALL",
                (int(bx) + 10, int(by)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 0, 255),
                2
            )

        # 8) salvar e mostrar
        out.write(frame)

        if show:
            cv2.imshow("AnaliseFutebolPro", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    cap.release()
    out.release()
    cv2.destroyAllWindows()
    print(f"✅ Vídeo processado salvo em: {output_path}")

    # --- gera CSVs ---
    if len(frame_stats) == 0:
        print("⚠ Nenhum dado coletado.")
        return

    os.makedirs("output", exist_ok=True)

    df = pd.DataFrame(frame_stats)
    frames_csv = "output/frames_stats.csv"
    df.to_csv(frames_csv, index=False)
    print(f"📊 Dados de frames salvos em: {frames_csv}")

    df_ball = df[df["has_ball"]].sort_values("frame")

    passes = []
    last_pid = None
    last_team = None

    for _, row in df_ball.iterrows():
        pid = row["player_id"]
        t = row["time_sec"]
        frame_num = row["frame"]
        team = row["team"]

        if last_pid is None:
            last_pid = pid
            last_team = team
            continue

        if pid != last_pid:
            event_type = "passe"
            if team != last_team:
                event_type = "perda/roubo"

            passes.append({
                "from_player": int(last_pid),
                "from_team": last_team,
                "to_player": int(pid),
                "to_team": team,
                "time_sec": float(t),
                "frame": int(frame_num),
                "event_type": event_type
            })
            last_pid = pid
            last_team = team

    if len(passes) > 0:
        df_passes = pd.DataFrame(passes)
        passes_path = "output/passes.csv"
        df_passes.to_csv(passes_path, index=False)
        print(f"🎯 Passes salvos em: {passes_path}")
    else:
        print("⚠ Nenhum passe detectado com a lógica atual.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--video",
        type=str,
        default="videos/jogo.mp4",
        help="Caminho do vídeo de entrada"
    )
    parser.add_argument(
        "--model",
        type=str,
        default="models/yolov8m.pt",
        help="Caminho do modelo YOLO"
    )
    parser.add_argument(
        "--output",
        type=str,
        default="output/jogo_processado.mp4",
        help="Caminho do vídeo de saída"
    )
    args = parser.parse_args()

    process_video(args.video, args.model, args.output)


