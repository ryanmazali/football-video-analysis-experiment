# ⚽ Football Video Analysis

Sistema experimental de análise de partidas de futebol por visão computacional, capaz de detectar e rastrear jogadores em tempo real, classificar times automaticamente por cor de uniforme e extrair dados estruturados de posse de bola e passes a partir de vídeo.

---

## 🎯 O Problema

Análise tática de futebol tradicionalmente depende de processos manuais e caros. Este projeto explora como visão computacional pode automatizar a extração de dados posicionais e eventos de jogo diretamente de vídeo, sem intervenção humana.

---

## 🧠 Como Funciona

O pipeline processa o vídeo frame a frame em 6 etapas:

```
Vídeo de entrada
      │
      ▼
 1. Detecção (YOLOv8)
    └─ Identifica jogadores e bola em cada frame
      │
      ▼
 2. Rastreamento (ByteTrack)
    └─ Atribui IDs persistentes a cada jogador ao longo do tempo
      │
      ▼
 3. Classificação de Times (HSV + heurística)
    └─ Agrupa jogadores por cor de uniforme (time1, time2, árbitro)
      │
      ▼
 4. Detecção de Posse
    └─ Calcula proximidade bola/pé para determinar quem está com a bola
      │
      ▼
 5. Detecção de Eventos
    └─ Identifica passes e perdas/roubos de bola
      │
      ▼
 6. Exportação de Dados
    └─ frames_stats.csv + passes.csv + vídeo anotado
```

---

## 🛠️ Tecnologias

| Tecnologia | Uso |
|---|---|
| Python | Linguagem principal |
| YOLOv8 (`ultralytics`) | Detecção de pessoas e bola em cada frame |
| ByteTrack (`supervision`) | Rastreamento multi-objeto com IDs persistentes |
| OpenCV | Processamento de vídeo e anotação visual |
| NumPy | Operações matriciais e análise de cor (espaço HSV) |
| Pandas | Geração e exportação dos CSVs de dados |

---

## 📁 Estrutura do Projeto

```
football-video-analysis/
├── main.py                     # Pipeline principal
├── modules/
│   ├── detection.py            # Detector YOLOv8 (jogadores e bola)
│   ├── tracking.py             # Tracker ByteTrack com IDs persistentes
│   ├── ball_tracker.py         # Lógica de rastreamento da bola
│   ├── team_classifier.py      # Classificação de times por cor de uniforme
│   └── utils.py                # Funções auxiliares
├── models/
│   └── yolov8m.pt              # Modelo YOLO (não versionado)
├── videos/
│   └── jogo.mp4                # Vídeo de entrada
└── output/
    ├── jogo_processado.mp4     # Vídeo anotado com detecções
    ├── frames_stats.csv        # Posição de cada jogador por frame
    └── passes.csv              # Eventos de passe e perda de bola
```

---

## 📊 Dados Gerados

### `frames_stats.csv`
Posição e estado de cada jogador em cada frame do vídeo.

| frame | time_sec | player_id | x | y | has_ball | team |
|---|---|---|---|---|---|---|
| 1 | 0.034 | 1 | 1828.1 | 744.2 | False | time1 |
| 1 | 0.034 | 2 | 321.4 | 840.6 | False | time2 |

### `passes.csv`
Eventos de troca de posse detectados automaticamente.

| from_player | from_team | to_player | to_team | time_sec | frame | event_type |
|---|---|---|---|---|---|---|
| 21 | time2 | 17 | time2 | 2.33 | 68 | passe |
| 17 | time2 | 31 | time1 | 4.19 | 122 | perda/roubo |

---

## 🚀 Como Executar

**Pré-requisitos:** Python 3.10+

**1. Clone o repositório**
```bash
git clone https://github.com/ryanmazali/football-video-analysis-experiment.git
cd football-video-analysis-experiment
```

**2. Instale as dependências**
```bash
pip install ultralytics supervision opencv-python pandas numpy
```

**3. Adicione o modelo YOLOv8**

Baixe o modelo `yolov8m.pt` em [ultralytics.com](https://docs.ultralytics.com/models/yolov8/) e coloque na pasta `models/`.

**4. Execute**
```bash
python main.py --video videos/jogo.mp4 --model models/yolov8m.pt --output output/jogo_processado.mp4
```

O vídeo anotado e os CSVs serão gerados na pasta `output/`.

---

## ⚙️ Detalhes Técnicos

**Classificação de times por cor**

A classificação usa o espaço de cor HSV para analisar a região do tronco de cada jogador, removendo pixels de grama por máscara (H: 35–90, S > 40). A cor de cada jogador é suavizada temporalmente (média ponderada 80/20) para evitar variações bruscas. O árbitro é detectado por heurística de amarelo (H: 22–36, S ≥ 140, V ≥ 150).

**Detecção de posse de bola**

A posse é atribuída ao jogador com menor distância euclidiana entre a posição da bola e o ponto do pé (base do bounding box), dentro de um raio máximo de 5% da altura do frame.

**Detecção de eventos**

Passes são detectados quando a posse muda entre jogadores do mesmo time. Perdas/roubos são detectados quando a posse muda para um jogador do time adversário.

---

## 🔭 Próximos Passos

- [ ] Mapa de calor de posicionamento por jogador
- [ ] Análise de padrões táticos (formação, linhas defensivas)
- [ ] Dashboard interativo para visualização dos dados extraídos
- [ ] Fine-tuning do YOLOv8 em dataset específico de futebol
- [ ] Detecção de eventos adicionais (finalizações, faltas)

---

## 📌 Observações

Este é um projeto experimental desenvolvido para explorar visão computacional aplicada ao esporte. A precisão depende da qualidade do vídeo e das condições de iluminação. O modelo YOLO utilizado é um modelo geral (não especializado em futebol), o que pode afetar a detecção em alguns cenários.

Este é um projeto experimental desenvolvido para explorar visão computacional aplicada ao esporte. A precisão depende da qualidade do vídeo e das condições de iluminação. O modelo YOLO utilizado é um modelo geral (não especializado em futebol), o que pode afetar a detecção em alguns cenários.
