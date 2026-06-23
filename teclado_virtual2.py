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
#
# Fechar programa:
# ESC
#
# ============================================================

import cv2
import mediapipe as mp
import os
from time import sleep
from pynput.keyboard import Controller


BRANCO = (255,255, 255)
PRETO = (0,0,0)
AZUL=(255,0,0)
VERDE=(0,255,0)
VERMELHO=(0,0,255)
AZUL_CLARO = (255,255,0)
offset=50
contador = 0
texto = '>'
teclado = Controller()
abreTeclado=False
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
####NOVO###
teclas = [['Q', 'W', 'E', 'R', 'T', 'Y', 'U', 'I', 'O', 'P'],
            ['A','S','D','F','G','H','J','K','L'],
            ['Z','X','C','V','B','N','M', ',','.',' ']]
####FIMNOVO###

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

def dedos_levantados(mao):
    dedos=[]
    #print(mao['coordenadas'][8][1], mao['coordenadas'][8-2][1])
    for ponta_dedo in [8,12,16,20]:
        if mao['coordenadas'][ponta_dedo][1]<mao['coordenadas'][ponta_dedo-2][1]:
            dedos.append(True)
        else:
            dedos.append(False)
    return dedos

#para criar teclado
def imprime_botoes(img, posicao, letra, tamanho = 50, cor_retangulo = BRANCO):
    cv2.rectangle(img, posicao, (posicao[0]+tamanho, posicao[1]+tamanho), cor_retangulo,cv2.FILLED)
    cv2.rectangle(img, posicao, (posicao[0]+tamanho, posicao[1]+tamanho), AZUL, 1)
    cv2.putText(img, letra, (posicao[0]+15,posicao[1]+30), cv2.FONT_HERSHEY_COMPLEX, 1, PRETO, 2)
    return img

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

    if len(todas_maos)==1:
        info_dedos_mao1 = dedos_levantados(todas_maos[0])
        if todas_maos[0]['lado'] == 'Left':
            if info_dedos_mao1 ==[True, True, True, True] or abreTeclado==True:
                abreTeclado=True
                #coordenadas do dedo indicador
                indicador_x, indicador_y, indicador_z = todas_maos[0]['coordenadas'][8]
                cv2.putText(img, f'Distancia camera: {indicador_z}', (850, 50), cv2.FONT_HERSHEY_COMPLEX, 1, BRANCO, 2)
                for indice_linha, linha_teclado in enumerate(teclas):
                    for indice, letra in enumerate(linha_teclado):
                        # se tiver um ou nenhum dedo levantado, teclado fica em minusculo
                        if sum(info_dedos_mao1) <= 1:
                            letra = letra.lower()
                        img = imprime_botoes(img, (offset+indice*80, offset+indice_linha*80),letra)
                        #verifica se dedo está posicionado dentro da tecla.
                        if offset+indice*80 < indicador_x < 100+indice*80 and offset+indice_linha*80<indicador_y<100+indice_linha*80:
                            #se dedo estiver em cima, pinta tecla de verde
                            img = imprime_botoes(img, (offset+indice*80, offset+indice_linha*80),letra, cor_retangulo=VERDE)
                            #se dedo aproximar pinta de azul (simulando click)
                            if indicador_z < -85:
                                contador = 1
                                escreve = letra
                                img = imprime_botoes(img, (offset+indice*80, offset+indice_linha*80),letra, cor_retangulo=AZUL_CLARO)
                if contador:
                    contador += 1
                    if contador == 3:
                        texto+= escreve
                        contador = 0
                        #escreve no app do windows que estiver aberto
                        teclado.press(escreve)
    
                if info_dedos_mao1 == [False, False, False, True] and len(texto)>1:
                    texto = texto[:-1]
                    sleep(0.15)
    
                #área de digitação do texto
                cv2.rectangle(img, (offset, 450), (830, 500), BRANCO, cv2.FILLED)
                cv2.rectangle(img, (offset, 450), (830, 500), AZUL, 1)
                cv2.putText(img, texto[-40:], (offset, 480), cv2.FONT_HERSHEY_COMPLEX, 1, PRETO, 2)
                
                #circulo do dedo indicador
                cv2.circle(img, (indicador_x, indicador_y), 7, AZUL, cv2.FILLED)
            
            if info_dedos_mao1 ==[False, False, False, False]:
                abreTeclado=False
        
        if todas_maos[0]['lado'] =='Right':
            if info_dedos_mao1 ==[True, False, False, False] and bloco_notas==False:
                #bloco_notas=True
                #os.startfile(r'C:\Windows\system32\notepad.exe')
                print("dedo")
            if info_dedos_mao1 ==[True, True, False, False] and calculadora==False:
                #calculadora=True
                #os.startfile(r'C:\Windows\system32\calc.exe')
                print("dedo")
            if info_dedos_mao1 ==[False, False, False, False]:
                print("dedo")
                #bloco_notas=False
                #os.system('TASKKILL /IM notepad.exe')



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

#salva arquivo do texto
with open('texto.txt', 'w') as arquivo:
    arquivo.write(texto)

# ============================================================
# ENCERRAMENTO
# ============================================================

camera.release()

cv2.destroyAllWindows()