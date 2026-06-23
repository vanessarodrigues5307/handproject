# ============================================================
# HAND TRACKING COM MEDIAPIPE TASKS API
# ============================================================
#
# Este programa:
#
# 1. Captura vídeo da webcam
# 2. Detecta até 2 mãos simultaneamente
# 3. Obtém os 21 landmarks de cada mão
# 4. Converte as coordenadas normalizadas para pixels
# 5. Desenha o esqueleto da mão
# 6. Desenha os landmarks em vermelho
# Fechar programa:
# ESC
# ============================================================

import cv2
import mediapipe as mp
import os

# ============================================================
# CONFIGURAÇÃO DO MEDIAPIPE
# ============================================================

# Classes necessárias da API Tasks
BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode

# ============================================================
# CONFIGURAÇÃO DO DETECTOR
# ============================================================
options = HandLandmarkerOptions(
    # Caminho do modelo
    base_options=BaseOptions(
        model_asset_path="hand_landmarker.task"
    ),
    # Modo imagem
    running_mode=VisionRunningMode.IMAGE,
    # Número máximo de mãos
    num_hands=2
)

# Cria o detector
landmarker = HandLandmarker.create_from_options(options)
# ============================================================
# CONEXÕES OFICIAIS DA MÃO
# ============================================================
#
# Numeração dos landmarks:
#
# 0  -> punho
#
# Polegar:
# 1 2 3 4
#
# Indicador:
# 5 6 7 8
#
# Médio:
# 9 10 11 12
#
# Anelar:
# 13 14 15 16
#
# Mínimo:
# 17 18 19 20
#
# ============================================================

CONNECTIONS = [

    # -------------------------
    # Polegar
    # -------------------------

    (0, 1),
    (1, 2),
    (2, 3),
    (3, 4),

    # -------------------------
    # Indicador
    # -------------------------

    (0, 5),
    (5, 6),
    (6, 7),
    (7, 8),

    # -------------------------
    # Médio
    # -------------------------

    (5, 9),
    (9, 10),
    (10, 11),
    (11, 12),

    # -------------------------
    # Anelar
    # -------------------------

    (9, 13),
    (13, 14),
    (14, 15),
    (15, 16),

    # -------------------------
    # Mínimo
    # -------------------------

    (13, 17),
    (17, 18),
    (18, 19),
    (19, 20),

    # -------------------------
    # Base da palma
    # -------------------------

    (0, 17)
]

# ============================================================
# CONFIGURAÇÃO DA CÂMERA
# ============================================================

camera = cv2.VideoCapture(0)

# Resolução desejada
resolucao_x = 1280
resolucao_y = 720

camera.set(cv2.CAP_PROP_FRAME_WIDTH, resolucao_x)
camera.set(cv2.CAP_PROP_FRAME_HEIGHT, resolucao_y)

bloco_notas=False
calculadora=False

# ============================================================
# Função coordenadas mãos
# ============================================================
def encontra_coordenadas_maos(img):
    # --------------------------------------------------------
    # Converte BGR -> RGB
    #
    # OpenCV usa BGR
    # MediaPipe usa RGB
    # --------------------------------------------------------

    img_rgb = cv2.cvtColor(
        img,
        cv2.COLOR_BGR2RGB
    )

    # --------------------------------------------------------
    # Cria objeto de imagem do MediaPipe
    # --------------------------------------------------------

    mp_image = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=img_rgb
    )

    # --------------------------------------------------------
    # Detecta as mãos
    # --------------------------------------------------------

    resultado = landmarker.detect(mp_image)

    todas_maos=[]
    # --------------------------------------------------------
    # Caso alguma mão tenha sido encontrada
    # --------------------------------------------------------

    if resultado.hand_landmarks:

        # Obtém dimensões da imagem
        altura, largura, _ = img.shape

        # ====================================================
        # PROCESSA CADA MÃO DETECTADA
        # ====================================================
        for idx, hand_landmarks in enumerate(resultado.hand_landmarks):

            lado = resultado.handedness[idx][0].category_name

            # Lista que armazenará os pontos em pixels
            pontos = []
            coordenadasx_y_z=[]

            info_mao = {}

            # ------------------------------------------------
            # Converte landmarks normalizados
            # para coordenadas da imagem
            # ------------------------------------------------

            for landmark in hand_landmarks:

                # Coordenadas normalizadas (0 a 1)
                x_normalizado = landmark.x
                y_normalizado = landmark.y
                z_normalizado = landmark.z
                

                # Converte para pixels
                x = int(x_normalizado * largura)
                y = int(y_normalizado * altura)
                z = int(z_normalizado * largura)
                pontos.append((x, y))
                coordenadasx_y_z.append((x,y,z))
            
            info_mao['lado'] = lado
            info_mao['coordenadas']=coordenadasx_y_z
            todas_maos.append(info_mao)




            # ------------------------------------------------
            # DESENHA O ESQUELETO DA MÃO
            # ------------------------------------------------
        
            for ponto_inicial, ponto_final in CONNECTIONS:

                cv2.line(
                    img,

                    # ponto origem
                    pontos[ponto_inicial],

                    # ponto destino
                    pontos[ponto_final],

                    # branco
                    (255, 255, 255),

                    # espessura
                    2
                )

            # ------------------------------------------------
            # DESENHA OS LANDMARKS
            # ------------------------------------------------

            for x, y in pontos:

                cv2.circle(
                    img,

                    # posição
                    (x, y),

                    # raio
                    5,

                    # vermelho (BGR)
                    (0, 0, 255),

                    # preenchido
                    -1
                )
    return img, todas_maos

####NOVO###
def dedos_levantados(mao):
    dedos=[]
    print(mao['coordenadas'][8][1], mao['coordenadas'][8-2][1])
    for ponta_dedo in [8,12,16,20]:
        if mao['coordenadas'][ponta_dedo][1]<mao['coordenadas'][ponta_dedo-2][1]:
            dedos.append(True)
        else:
            dedos.append(False)
    return dedos
####FIMNOVO###

# ============================================================
# LOOP PRINCIPAL
# ============================================================

while True:

    # --------------------------------------------------------
    # Captura um frame da webcam
    # --------------------------------------------------------

    sucesso, img = camera.read()

    if not sucesso:
        continue

    img, todas_maos = encontra_coordenadas_maos(img)

    ####NOVO###
    if len(todas_maos)==1:
        info_dedos_mao1 = dedos_levantados(todas_maos[0])
        print(info_dedos_mao1)

        if todas_maos[0]['lado'] =='Right':
            if info_dedos_mao1 ==[True, False, False, False] and bloco_notas==False:
                bloco_notas=True
                os.startfile(r'C:\Windows\system32\notepad.exe')
            if info_dedos_mao1 ==[True, True, False, False] and calculadora==False:
                calculadora=True
                os.startfile(r'C:\Windows\system32\calc.exe')
            if info_dedos_mao1 ==[False, False, False, False]:
                bloco_notas=False
                calcuradora=False
                os.system('TASKKILL /IM notepad.exe')

    ####FIMNOVO###

    # ========================================================
    # EXIBE A IMAGEM
    # ========================================================
    cv2.imshow(
        "MediaPipe Hand Skeleton",
        img
    )

    # ========================================================
    # TECLA ESC PARA SAIR
    # ========================================================

    tecla = cv2.waitKey(1)

    if tecla == 27:
        break

# ============================================================
# ENCERRAMENTO
# ============================================================

camera.release()

cv2.destroyAllWindows()