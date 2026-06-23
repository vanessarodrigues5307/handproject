# O MediaPipe detecta a mao do jogador, o OpenCV desenha a tela,
# e a IA escolhe uma jogada aleatoria para competir com o jogador.

import cv2
import mediapipe as mp
import numpy as np
import random
import time
import threading
import urllib.request
import urllib.parse
import urllib.error
import json
import os
import io
from PIL import Image, ImageDraw, ImageFont


# Isso deixa o codigo menor quando formos criar o detector de maos.
# apelidos curtos para classes grandes do MediaPipe
BaseOptions           = mp.tasks.BaseOptions
HandLandmarker        = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
VisionRunningMode     = mp.tasks.vision.RunningMode

options = HandLandmarkerOptions(
    # Arquivo do modelo treinado que reconhece os pontos da mao.
    base_options=BaseOptions(model_asset_path="hand_landmarker.task"),

    # IMAGE analisa um frame por vez. A webcam gera varios frames,
    # entao o loop principal envia um frame por rodada de deteccao.
    running_mode=VisionRunningMode.IMAGE,

    # O jogo usa uma mao para evitar confusao entre varias maos na camera.
    num_hands=1
)

# Cria o detector uma vez, antes do loop, para nao recarregar o modelo a cada frame da webcam.
landmarker = HandLandmarker.create_from_options(options)


# Cada tupla liga dois pontos, por exemplo (0, 1).
CONNECTIONS = [
    (0,1),(1,2),(2,3),(3,4),
    (0,5),(5,6),(6,7),(7,8),
    (5,9),(9,10),(10,11),(11,12),
    (9,13),(13,14),(14,15),(15,16),
    (13,17),(17,18),(18,19),(19,20),
    (0,17)
]

CAM_W, CAM_H   = 640, 480   # largura da câmera
PANEL_W        = 380        # largura do painel da IA
TOTAL_W        = CAM_W + PANEL_W  # tela final: camera + painel lateral
TOTAL_H        = CAM_H            # a altura final acompanha a camera
IMG_SIZE       = 260        # tamanho do quadrado da imagem da IA


# Tenta pegar a chave do Unsplash pelas variaveis de ambiente.
UNSPLASH_ACCESS_KEY = os.environ.get("UNSPLASH_ACCESS_KEY", "senha")

CACHE_DIR = "assets_rps"
# Garante que a pasta de cache exista antes de salvar ou carregar imagens.
os.makedirs(CACHE_DIR, exist_ok=True)

# Queries para cada gesto — busca fotos relevantes
QUERIES = {
    "Pedra":   "single gray stone white background",
    "Papel":   "blank white paper sheet",
    "Tesoura": "scissors white background",
}

# Guarda as imagens ja carregadas para nao baixar ou ler do disco a cada rodada
imagens_cache = {"Pedra": [], "Papel": [], "Tesoura": []}
carregando = False


def baixar_imagens_unsplash(query: str, quantidade: int = 3):
    """
    Usa a API oficial do Unsplash (api.unsplash.com/search/photos).
    Requer Access Key válida. Retorna lista de imagens 
    """
    # Se nao houver chave valida, pula o download.
    # O restante do jogo continua usando cache local ou icones desenhados.
    if not UNSPLASH_ACCESS_KEY or UNSPLASH_ACCESS_KEY == "senha":
        print("[Unsplash] Access Key não configurada — usando fallback local.")
        return []

    # Transforma o texto da busca em formato seguro para URL.
    query_url = urllib.parse.quote(query)
    url = (
        f"https://api.unsplash.com/search/photos"
        f"?query={query_url}&per_page=10&orientation=squarish"
    )

    try:
        # Monta a requisicao HTTP com autorizacao do Unsplash.
        req = urllib.request.Request(
            url,
            headers={
                "Authorization": f"Client-ID {UNSPLASH_ACCESS_KEY}",
                "Accept-Version": "v1",
            }
        )
        with urllib.request.urlopen(req, timeout=8) as resp:
            data = json.loads(resp.read())

        # A API devolve um JSON grande. Aqui pegamos apenas a lista de fotos.
        resultados = data.get("results", [])
        if not resultados:
            print(f"[Unsplash] Sem resultados para: {query}")
            return []

        # Embaralha para variar as imagens usadas pelo jogo.
        random.shuffle(resultados)
        escolhidas = resultados[:quantidade]

        imagens = []
        for foto in escolhidas:
            try:
                # Usa a versao small: mais leve e suficiente para o painel.
                img_url = foto["urls"]["small"]
                img_req = urllib.request.Request(img_url, headers={"User-Agent": "RPS-Game/1.0"})
                with urllib.request.urlopen(img_req, timeout=8) as resp:
                    img_data = resp.read()

                # Abre a imagem e corta em quadrado para encaixar no painel.
                pil_img = Image.open(io.BytesIO(img_data)).convert("RGB")
                w, h = pil_img.size
                lado = min(w, h)
                left = (w - lado) // 2
                top  = (h - lado) // 2
                pil_img = pil_img.crop((left, top, left + lado, top + lado))
                pil_img = pil_img.resize((IMG_SIZE, IMG_SIZE))

                # OpenCV usa BGR; Pillow/Numpy vem em RGB. Por isso converte.
                imagens.append(cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR))
            except Exception as e:
                print(f"[Unsplash] Falha ao baixar uma foto de '{query}': {e}")
                continue

        return imagens

    except urllib.error.HTTPError as e:
        if e.code == 401:
            print("[Unsplash] Access Key inválida (401). Verifique sua chave.")
        elif e.code == 403:
            print("[Unsplash] Limite de requisições excedido (403).")
        else:
            print(f"[Unsplash] Erro HTTP {e.code} para '{query}'.")
        return []
    except Exception as e:
        print(f"[Unsplash] Falha ({query}): {e}")
        return []

def gerar_icone_pillow(gesto: str) -> np.ndarray:
    """Gera ícone desenhado com Pillow como fallback."""
    # Esta funcao cria uma imagem simples quando nao ha foto em cache
    # nem download funcionando. Assim o jogo nunca fica sem imagem.
    SIZE = IMG_SIZE
    img = Image.new("RGB", (SIZE, SIZE), (30, 30, 45))
    d = ImageDraw.Draw(img)

    if gesto == "Pedra":
        # Pedra: desenho de uma mao fechada.
        cor_fundo = (55, 55, 80)
        cor_pele  = (210, 170, 120)
        d.ellipse([10,10,SIZE-10,SIZE-10], fill=cor_fundo, outline=(120,120,160), width=3)
        d.rounded_rectangle([SIZE//2-65, SIZE//2-50, SIZE//2+65, SIZE//2+70],
                             radius=28, fill=cor_pele)
        for x in range(SIZE//2-62, SIZE//2+40, 30):
            d.rounded_rectangle([x, SIZE//2-80, x+24, SIZE//2-10],
                                 radius=10, fill=(190,150,100))
        d.ellipse([SIZE//2-85, SIZE//2+5, SIZE//2-45, SIZE//2+55], fill=cor_pele)
        cor_texto = (200, 200, 255)

    elif gesto == "Papel":
        # Papel: desenho de uma mao aberta.
        cor_fundo = (35, 75, 55)
        cor_pele  = (210, 170, 120)
        d.ellipse([10,10,SIZE-10,SIZE-10], fill=cor_fundo, outline=(80,160,100), width=3)
        d.rounded_rectangle([SIZE//2-55, SIZE//2+20, SIZE//2+55, SIZE//2+90],
                             radius=18, fill=cor_pele)
        for x in range(SIZE//2-58, SIZE//2+40, 28):
            d.rounded_rectangle([x, SIZE//2-100, x+22, SIZE//2+35],
                                 radius=10, fill=(200,160,110))
        d.rounded_rectangle([SIZE//2-85, SIZE//2+25, SIZE//2-48, SIZE//2+72],
                             radius=12, fill=cor_pele)
        cor_texto = (200, 255, 200)

    else:  # Tesoura
        # Tesoura: indicador e medio levantados.
        cor_fundo = (75, 35, 55)
        cor_pele  = (210, 170, 120)
        d.ellipse([10,10,SIZE-10,SIZE-10], fill=cor_fundo, outline=(180,80,100), width=3)
        d.rounded_rectangle([SIZE//2-55, SIZE//2+20, SIZE//2+55, SIZE//2+90],
                             radius=18, fill=cor_pele)
        d.rounded_rectangle([SIZE//2-40, SIZE//2-100, SIZE//2-18, SIZE//2+35],
                             radius=10, fill=cor_pele)
        d.rounded_rectangle([SIZE//2-12, SIZE//2-110, SIZE//2+10, SIZE//2+35],
                             radius=10, fill=cor_pele)
        d.rounded_rectangle([SIZE//2+14, SIZE//2-40, SIZE//2+34, SIZE//2+35],
                             radius=10, fill=(180,140,90))
        d.rounded_rectangle([SIZE//2+38, SIZE//2-30, SIZE//2+56, SIZE//2+35],
                             radius=10, fill=(180,140,90))
        d.ellipse([SIZE//2-82, SIZE//2+30, SIZE//2-48, SIZE//2+75], fill=cor_pele)
        cor_texto = (255, 200, 210)

    try:
        # Tenta usar uma fonte melhor. Se nao achar, usa a fonte padrao.
        fonte = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 26)
    except Exception:
        fonte = ImageFont.load_default()

    d.text((SIZE//2, SIZE-22), gesto.upper(), fill=cor_texto,
           anchor="mm", font=fonte)

    return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)


def carregar_imagens_background():
    """
    Carrega até 3 imagens candidatas por gesto via Unsplash, em thread separada.
    Cada imagem é cacheada em disco como {gesto}_0.png, {gesto}_1.png, {gesto}_2.png.
    Se quiser trocar uma foto ruim, basta apagar o arquivo correspondente na pasta assets_rps/ e rodar o jogo de novo.
    """
    global carregando
    # Marca que a thread esta trabalhando, para o painel mostrar
    carregando = True
    print("[Imagens] Iniciando carregamento...")

    for gesto, query in QUERIES.items():
        # Verifica quantas já estão em cache
        encontradas_no_cache = 0
        for i in range(3):
            cache_path = os.path.join(CACHE_DIR, f"{gesto.lower()}_{i}.png")
            if os.path.exists(cache_path):
                # Se a imagem ja existe no disco, carrega ela em vez de gastar uma nova requisicao na API.
                img = cv2.imread(cache_path)
                if img is not None:
                    imagens_cache[gesto].append(cv2.resize(img, (IMG_SIZE, IMG_SIZE)))
                    encontradas_no_cache += 1

        if encontradas_no_cache > 0:
            print(f"[Cache] {gesto}: {encontradas_no_cache} imagem(ns) carregada(s) do disco.")

        faltando = 3 - encontradas_no_cache
        if faltando > 0:
            # Baixa apenas a quantidade que falta para chegar em 3 imagens.
            novas = baixar_imagens_unsplash(query, quantidade=faltando)

            # Se a query específica não trouxe nada, tenta versão mais simples
            if not novas:
                query_simples = gesto.lower().replace("pedra", "rock") \
                                              .replace("papel", "paper") \
                                              .replace("tesoura", "scissors")
                print(f"[Unsplash] Tentando query mais simples: '{query_simples}'")
                novas = baixar_imagens_unsplash(query_simples, quantidade=faltando)

            for idx, img in enumerate(novas, start=encontradas_no_cache):
                # Guarda em memoria para uso rapido e tambem salva em disco.
                imagens_cache[gesto].append(img)
                cv2.imwrite(os.path.join(CACHE_DIR, f"{gesto.lower()}_{idx}.png"), img)
            if novas:
                print(f"[Unsplash] {gesto}: {len(novas)} nova(s) imagem(ns) baixada(s).")

        if not imagens_cache[gesto]:
            # Ultimo recurso: se nao carregou nem baixou nada, cria um icone.
            imagens_cache[gesto].append(gerar_icone_pillow(gesto))
            print(f"[Fallback] {gesto} — ícone gerado localmente.")

    # Terminou o carregamento de todas as imagens.
    carregando = False
    print("[Imagens] Todas prontas!")


# Roda o carregamento em segundo plano.
# o jogo abre mais rapido e nao fica travado esperando download.
threading.Thread(target=carregar_imagens_background, daemon=True).start()


def obter_imagem(gesto: str) -> np.ndarray:
    # Sorteia uma imagem do gesto pedido.
    # O copy evita alterar a imagem original guardada no cache.
    if imagens_cache[gesto]:
        return random.choice(imagens_cache[gesto]).copy()
    return gerar_icone_pillow(gesto)

OPCOES = ["Pedra", "Papel", "Tesoura"]

def quem_vence(jogador, ia):
    # Jogadas iguais sempre empatam.
    if jogador == ia:
        return "empate"

    # Dicionario dizendo o que cada opcao vence.
    ganhos = {"Pedra": "Tesoura", "Tesoura": "Papel", "Papel": "Pedra"}
    return "jogador" if ganhos[jogador] == ia else "ia"

def dedo_levantado(lm, ponta, base):
    # Na imagem, y menor significa que o ponto esta mais alto.
    # Se a ponta esta acima da base, consideramos o dedo levantado.
    return lm[ponta].y < lm[base].y

def detectar_gesto(hand_landmarks):
    # Recebe os 21 pontos da mao e verifica os quatro dedos principais.
    # O polegar foi ignorado porque muda muito conforme o angulo da mao.
    lm = hand_landmarks
    indicador = dedo_levantado(lm, 8,  6)
    medio     = dedo_levantado(lm, 12, 10)
    anelar    = dedo_levantado(lm, 16, 14)
    minimo    = dedo_levantado(lm, 20, 18)
    total = sum([indicador, medio, anelar, minimo])
    # Nenhum dedo levantado representa mao fechada: Pedra.
    if total == 0:
        return "Pedra"

    # Quatro dedos levantados representa mao aberta: Papel.
    if total == 4:
        return "Papel"

    # Indicador e medio levantados representam Tesoura.
    if indicador and medio and not anelar and not minimo:
        return "Tesoura"

    # Qualquer outro formato de mao e ignorado.
    return None

COR_PAINEL_BG = (25, 25, 38)

def construir_painel_ia(ia_gesto, ia_imagem, resultado, animacao, estado, contagem) -> np.ndarray:
    # Cria uma imagem vazia para o painel lateral da IA.
    painel = np.full((TOTAL_H, PANEL_W, 3), COR_PAINEL_BG, dtype=np.uint8)
    cv2.line(painel, (0, 0), (0, TOTAL_H), (100, 100, 140), 2)

    fonte = cv2.FONT_HERSHEY_DUPLEX

    cv2.putText(painel, "INTELIGENCIA", (PANEL_W//2 - 95, 38),
                fonte, 0.65, (140, 140, 180), 1)
    cv2.putText(painel, "ARTIFICIAL", (PANEL_W//2 - 75, 62),
                fonte, 0.65, (140, 140, 180), 1)
    cv2.line(painel, (20, 72), (PANEL_W-20, 72), (70, 70, 100), 1)

    img_y = 85
    img_x = (PANEL_W - IMG_SIZE) // 2

    if estado == "esperando":
        # Antes da rodada comecar, a IA ainda nao escolheu nada.
        placeholder = np.full((IMG_SIZE, IMG_SIZE, 3), (40, 40, 58), dtype=np.uint8)
        cv2.putText(placeholder, "?", (IMG_SIZE//2 - 30, IMG_SIZE//2 + 30),
                    cv2.FONT_HERSHEY_DUPLEX, 4.0, (80, 80, 110), 4)
        cv2.putText(placeholder, "Aguardando...", (20, IMG_SIZE - 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (100, 100, 130), 1)
        painel[img_y:img_y+IMG_SIZE, img_x:img_x+IMG_SIZE] = placeholder

    elif estado == "contando":
        # Durante a contagem, mostra uma interrogacao animada para criar suspense antes da jogada da IA.
        placeholder = np.full((IMG_SIZE, IMG_SIZE, 3), (40, 40, 58), dtype=np.uint8)
        pulso = int(abs((time.time() * 60 % 20) - 10))
        cor_q = (60 + pulso*5, 60 + pulso*5, 90 + pulso*5)
        cv2.putText(placeholder, "?", (IMG_SIZE//2 - 30, IMG_SIZE//2 + 30),
                    cv2.FONT_HERSHEY_DUPLEX, 4.0, cor_q, 4)
        num_str = str(int(contagem) + 1) if contagem >= 1 else "SHOW!"
        cv2.putText(placeholder, num_str,
                    (IMG_SIZE//2 - (len(num_str)*18), IMG_SIZE - 20),
                    cv2.FONT_HERSHEY_DUPLEX, 1.0, (0, 200, 255), 2)
        painel[img_y:img_y+IMG_SIZE, img_x:img_x+IMG_SIZE] = placeholder

    elif estado == "resultado" and ia_gesto and ia_imagem is not None:
        # No resultado, mostra a imagem escolhida pela IA.
        img_ia = cv2.resize(ia_imagem, (IMG_SIZE, IMG_SIZE))

        if resultado == "jogador":
            cor_borda = (0, 80, 200)
        elif resultado == "ia":
            cor_borda = (0, 200, 80)
        else:
            cor_borda = (0, 200, 220)

        borda = 5
        img_ia = cv2.copyMakeBorder(img_ia, borda, borda, borda, borda,
                                     cv2.BORDER_CONSTANT, value=cor_borda)
        h_img, w_img = img_ia.shape[:2]
        ix = (PANEL_W - w_img) // 2
        iy = img_y - borda
        painel[iy:iy+h_img, ix:ix+w_img] = img_ia

        cv2.putText(painel, ia_gesto.upper(),
                    (PANEL_W//2 - len(ia_gesto)*14, img_y + IMG_SIZE + 42),
                    fonte, 1.1, (220, 220, 255), 2)

    y_res = img_y + IMG_SIZE + 90

    if estado == "resultado" and resultado:
        # Texto final do painel, tambem com cor baseada no vencedor.
        if resultado == "jogador":
            msg, cor = "IA PERDEU!", (80, 80, 220)
        elif resultado == "ia":
            msg, cor = "IA GANHOU!", (80, 200, 80)
        else:
            msg, cor = "EMPATE!", (200, 200, 80)

        if animacao > 0:
            # Pequena animacao de pulso no texto do resultado.
            pulso = int(abs((animacao % 30) - 15))
            tamanho = 0.9 + pulso * 0.02
        else:
            tamanho = 0.9

        (tw, _), _ = cv2.getTextSize(msg, fonte, tamanho, 2)
        cv2.putText(painel, msg, (PANEL_W//2 - tw//2, y_res),
                    fonte, tamanho, cor, 2)

    cv2.line(painel, (20, TOTAL_H - 45), (PANEL_W-20, TOTAL_H - 45),
             (70, 70, 100), 1)
    # Rodape informando se as imagens ainda estao sendo carregadas.
    if carregando:
        cv2.putText(painel, "Carregando imagens...", (15, TOTAL_H - 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (100, 100, 140), 1)
    else:
        cv2.putText(painel, "Imagens: Unsplash API", (15, TOTAL_H - 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (80, 80, 110), 1)

    return painel

# ============================================================
# DESENHO DA CÂMERA
# ============================================================

def desenhar_mao(img, hand_landmarks, w, h):
    # Converte landmarks normalizados do MediaPipe para pixels da camera.
    pontos = [(int(lm.x * w), int(lm.y * h)) for lm in hand_landmarks]

    # Desenha as linhas entre os pontos para formar o esqueleto da mao.
    for i, j in CONNECTIONS:
        cv2.line(img, pontos[i], pontos[j], (180, 180, 210), 2)

    # Desenha cada ponto detectado como um circulo.
    for x, y in pontos:
        cv2.circle(img, (x, y), 5, (0, 80, 255), -1)


def desenhar_hud_camera(img, placar, estado, contagem, resultado,
                         jogador_gesto, gesto_atual, animacao):
    # HUD e a interface desenhada por cima da imagem da webcam: placar, contagem, gesto detectado e mensagens de comando.
    h, w = img.shape[:2]

    # Barra superior com o placar.
    cv2.rectangle(img, (0, 0), (w, 58), (20, 20, 32), -1)
    cv2.putText(img, f"VOCE: {placar['jogador']}",
                (15, 38), cv2.FONT_HERSHEY_DUPLEX, 0.9, (80, 200, 120), 2)
    cv2.putText(img, f"IA: {placar['ia']}",
                (w//2 - 40, 38), cv2.FONT_HERSHEY_DUPLEX, 0.9, (200, 80, 80), 2)
    cv2.putText(img, f"EMPATES: {placar['empate']}",
                (w - 195, 38), cv2.FONT_HERSHEY_DUPLEX, 0.75, (180, 180, 80), 1)

    if gesto_atual and estado == "contando":
        # Mostra o gesto que esta sendo lido durante a contagem.
        cv2.putText(img, f"Detectado: {gesto_atual}",
                    (15, h - 60), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 255, 180), 2)

    if estado == "contando":
        # Mostra 3, 2, 1 e depois SHOW na tela.
        num = str(int(contagem) + 1) if contagem >= 1 else "SHOW!"
        tamanho = 3.5 if num != "SHOW!" else 2.5
        cor     = (0, 220, 255) if num != "SHOW!" else (0, 255, 80)
        (tw, th), _ = cv2.getTextSize(num, cv2.FONT_HERSHEY_DUPLEX, tamanho, 3)
        cv2.putText(img, num, (w//2 - tw//2, h//2 + th//2),
                    cv2.FONT_HERSHEY_DUPLEX, tamanho, cor, 3)

    if estado == "resultado" and jogador_gesto:
        # Depois da rodada, mostra qual gesto o jogador fez.
        cv2.putText(img, f"Seu gesto: {jogador_gesto}",
                    (15, h - 25), cv2.FONT_HERSHEY_DUPLEX, 0.85, (220, 220, 120), 2)

        if resultado == "jogador" and animacao > 0:
            # Se o jogador ganhou, desenha borda e confetes simples.
            pulso = int(abs((animacao % 20) - 10))
            esp = 4 + pulso
            cv2.rectangle(img, (esp, esp), (w-esp, h-esp), (0, 220, 80), esp)

            rng = random.Random(int(animacao * 7))
            for _ in range(10):
                cx = rng.randint(30, w-30)
                cy = rng.randint(65, h-30)
                rc = rng.randint(5, 15)
                cc = [(0,255,80),(0,200,255),(255,200,0),(200,0,255)][rng.randint(0,3)]
                cv2.circle(img, (cx, cy), rc, cc, -1)

        elif resultado == "ia" and animacao > 0:
            # Se a IA ganhou, desenha uma borda vermelha pulsando.
            pulso = int(abs((animacao % 20) - 10))
            esp = 4 + pulso
            cv2.rectangle(img, (esp, esp), (w-esp, h-esp), (0, 60, 220), esp)

    if estado == "esperando":
        # Mensagem inicial.
        cv2.putText(img, "ESPACO para jogar!",
                    (w//2 - 135, h - 18),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.75, (160, 160, 200), 2)
    elif estado == "resultado":
        # Mensagem depois do fim da rodada.
        cv2.putText(img, "ESPACO = nova rodada  |  ESC = sair",
                    (w//2 - 190, h - 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (120, 120, 160), 1)


camera = cv2.VideoCapture(0)
# Define a resolucao desejada da webcam.
camera.set(cv2.CAP_PROP_FRAME_WIDTH,  CAM_W)
camera.set(cv2.CAP_PROP_FRAME_HEIGHT, CAM_H)



placar        = {"jogador": 0, "ia": 0, "empate": 0}
estado        = "esperando"  
contagem      = 3.0          # tempo inicial da contagem da rodada
tempo_inicio  = 0.0          # guarda quando a rodada comecou
resultado     = None         # vencedor da rodada atual
jogador_gesto = None         # gesto final detectado do jogador
ia_gesto      = None         # gesto sorteado pela IA
ia_imagem     = None         # imagem sorteada, fixa durante toda a tela de resultado
animacao      = 0.0          # contador usado para animacoes visuais



while True:

    # Captura um frame da webcam.
    sucesso, frame = camera.read()
    if not sucesso:
        continue

    # Espelha a imagem para ficar mais natural para o jogador,como se fosse um espelho.
    frame = cv2.flip(frame, 1)
    frame = cv2.resize(frame, (CAM_W, CAM_H))

    # MediaPipe usa RGB, mas o OpenCV entrega BGR.
    img_rgb  = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=img_rgb)
    res_mp   = landmarker.detect(mp_image)

    gesto_atual = None
    if res_mp.hand_landmarks:
        # Usa a primeira mao detectada, desenha ela e tenta reconhecer o gesto.
        hand_lm = res_mp.hand_landmarks[0]
        desenhar_mao(frame, hand_lm, CAM_W, CAM_H)
        gesto_atual = detectar_gesto(hand_lm)

    agora = time.time()

    if estado == "contando":
        # Calcula quanto tempo passou desde que o jogador apertou espaco.
        decorrido = agora - tempo_inicio
        contagem  = max(0.0, 3.0 - decorrido)

        if decorrido >= 3.5:
            # No fim da contagem, fixa a jogada do jogador.
            # Se nenhum gesto valido foi detectado, usa Pedra como padrao.
            jogador_gesto = gesto_atual or "Pedra"
            # A IA escolhe aleatoriamente uma das tres opcoes.
            ia_gesto      = random.choice(OPCOES)
            ia_imagem     = obter_imagem(ia_gesto)   # sorteia 1x e fixa pra rodada toda
            # Decide o vencedor, atualiza placar e muda para a tela de resultado.
            resultado      = quem_vence(jogador_gesto, ia_gesto)
            placar[resultado] += 1
            animacao = 60
            estado   = "resultado"

    elif estado == "resultado":
        # Diminui o contador da animacao ate ela acabar.
        if animacao > 0:
            animacao -= 1

    # Desenha a interface sobre a camera.
    desenhar_hud_camera(frame, placar, estado, contagem,
                        resultado, jogador_gesto, gesto_atual, animacao)

    # Cria o painel lateral da IA e junta com a imagem da camera.
    painel = construir_painel_ia(ia_gesto, ia_imagem, resultado, animacao, estado, contagem)

    tela = np.hstack([frame, painel])

    cv2.imshow("Pedra Papel Tesoura — IA", tela)

    # le o teclado e tambem permite que a janela do OpenCV atualize.
    tecla = cv2.waitKey(1)

    # ESC fecha o jogo.
    if tecla == 27:
        break

    # Espaco inicia uma rodada nova quando o jogo esta parado.
    if tecla == 32:
        if estado in ("esperando", "resultado"):
            # Reinicia os dados da rodada, mas mantem o placar acumulado.
            estado        = "contando"
            contagem      = 3.0
            tempo_inicio  = time.time()
            resultado      = None
            jogador_gesto  = None
            ia_gesto       = None
            ia_imagem      = None
            animacao       = 0


# Libera a camera e fecha as janelas do OpenCV.
camera.release()
cv2.destroyAllWindows()
