import cv2
import time
import mediapipe as mp
import math
import csv
from collections import deque

# --- Configurações de execução ---
# duração total em segundos antes de encerrar
DURACAO = 20

# Limiar de detecção (aumente EAR_THRESHOLD para ser mais sensível a olhos "quase fechados")
EAR_THRESHOLD = 0.26
# Tempo contínuo para disparar o ALERTA (segundos). Diminuir para avisar mais cedo.
FECHADO_POR = 1  # segundos (alerta)

# acumula tempo total em que olhos ficaram fechados durante a execução
closed_total = 0.0

# --- Suavização / logging ---
# janela de suavização do EAR (número de frames)
EAR_SMOOTH_WINDOW = 3
ear_history = deque(maxlen=EAR_SMOOTH_WINDOW)
prev_smoothed_ear = None
# habilita logging em CSV para depuração
LOG_CSV = False
CSV_PATH = "perclos_log.csv"

# Comportamento para oclusões/ausência de landmarks
# Se True, quando o MediaPipe não detectar landmarks por N frames, contamos como olhos fechados
OCCLUSION_COUNTS_AS_CLOSED = True
MISSING_GRACE_FRAMES = 1
missing_frames = 0

# marcador de início da execução (será inicializado ao receber o primeiro frame)
start_time = None
# último timestamp de loop (para cálculo do delta de tempo entre frames)
last_time = None

# Inicializa o MediaPipe Face Mesh
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(static_image_mode=False, max_num_faces=1)

# Pontos dos olhos (olho direito e esquerdo)
RIGHT_EYE = [33, 160, 158, 133, 153, 144]
LEFT_EYE = [362, 385, 387, 263, 373, 380]

def eye_aspect_ratio(eye_landmarks, landmarks, image_w, image_h):
    p = lambda i: (int(landmarks.landmark[eye_landmarks[i]].x * image_w),
                   int(landmarks.landmark[eye_landmarks[i]].y * image_h))
    A = math.dist(p(1), p(5))
    B = math.dist(p(2), p(4))
    C = math.dist(p(0), p(3))
    ear = (A + B) / (2.0 * C)
    return ear

# Variáveis de controle
fechando_olhos = False
inicio_fechamento = None

# Inicia a webcam
cap = cv2.VideoCapture(0)

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    h, w = frame.shape[:2]

    # timestamp e delta entre frames
    now = time.time()
    if start_time is None:
        start_time = now
    if last_time is None:
        last_time = now
    dt = now - last_time

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = face_mesh.process(rgb)

    ear_media = None
    if results.multi_face_landmarks:
        missing_frames = 0
        for landmarks in results.multi_face_landmarks:
            ear_dir = eye_aspect_ratio(RIGHT_EYE, landmarks, w, h)
            ear_esq = eye_aspect_ratio(LEFT_EYE, landmarks, w, h)
            ear_media = (ear_dir + ear_esq) / 2.0
    else:
        missing_frames += 1

    # Suavização do EAR: se temos valor, empurre no histórico; se não, reutilize o último
    if ear_media is not None:
        ear_history.append(ear_media)
    elif prev_smoothed_ear is not None:
        # adiciona o último valor conhecido para evitar buracos curtos
        ear_history.append(prev_smoothed_ear)

    smoothed_ear = None
    if len(ear_history) > 0:
        smoothed_ear = sum(ear_history) / len(ear_history)
        prev_smoothed_ear = smoothed_ear

    # Mostrar valor do EAR suavizado
    if smoothed_ear is not None:
        cv2.putText(frame, f'EAR: {smoothed_ear:.2f}', (30, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)

    # Atualiza estado de olhos fechados/abertos e acumula tempo fechado por frame usando smoothed_ear
    # Caso não haja EAR (por oclusão/face não detectada), podemos considerar como "fechado"
    if smoothed_ear is not None and smoothed_ear < EAR_THRESHOLD:
        closed_total += dt
        if not fechando_olhos:
            fechando_olhos = True
            inicio_fechamento = now
        else:
            tempo_fechado = now - inicio_fechamento if inicio_fechamento is not None else 0
            if tempo_fechado >= FECHADO_POR:
                # mostrar alerta logo abaixo da legenda de tempo fechado
                cv2.putText(frame, 'ALERTA: Olhos fechados!', (30, 120), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 3)
    else:
        # sem EAR válido: se houver várias frames consecutivas faltando landmarks e a opção
        # OCCLUSION_COUNTS_AS_CLOSED estiver ativada, conte como fechado
        if (smoothed_ear is None) and OCCLUSION_COUNTS_AS_CLOSED and missing_frames > MISSING_GRACE_FRAMES:
            closed_total += dt
            if not fechando_olhos:
                fechando_olhos = True
                inicio_fechamento = now
            else:
                tempo_fechado = now - inicio_fechamento if inicio_fechamento is not None else 0
                if tempo_fechado >= FECHADO_POR:
                    # mostrar alerta logo abaixo da legenda de tempo fechado
                    cv2.putText(frame, 'ALERTA: Olhos fechados!', (30, 120), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 3)
        else:
            fechando_olhos = False
            inicio_fechamento = None

    # Mostrar tempo restante e total de olhos fechados (legenda)
    elapsed = now - start_time if start_time is not None else 0.0
    remaining = max(0.0, DURACAO - elapsed)

    cv2.putText(frame, f'Restante: {remaining:.1f}s', (30, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
    cv2.putText(frame, f'Tempo olhos fechados: {closed_total:.2f}s', (30, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

    cv2.imshow("Monitoramento de olhos", frame)

    # sair por ESC
    if cv2.waitKey(1) & 0xFF == 27:
        break

    # sair por duração atingida
    if elapsed >= DURACAO:
        break

    # atualiza last_time
    last_time = now

cap.release()
cv2.destroyAllWindows()

# Corrige possíveis pequenas discrepâncias: não reportar mais tempo fechado que a duração real
actual_duration = time.time() - start_time if start_time is not None else DURACAO
if actual_duration <= 0:
    actual_duration = DURACAO

# Não permitir closed_total maior que o tempo de execução
closed_total = min(closed_total, actual_duration)

# Mostrar resumo final
print(f"Execução finalizada. Duração solicitada: {DURACAO}s")
print(f"Tempo total com olhos fechados durante a execução: {closed_total:.2f}s")
if actual_duration > 0:
    pct = (closed_total / actual_duration) * 100.0
    print(f"Percentual do tempo com olhos fechados: {pct:.1f}%")
