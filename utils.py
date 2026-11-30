"""
Funciones comunes de la Práctica 2 de Aprendizaje Automático II (Autoencoders).

Las usan los tres notebooks del proyecto:
    01_eleccion_arquitectura.ipynb  -> comparativa denso vs convolucional
    02_eliminacion_ruido.ipynb      -> eliminación de ruido
    03_superresolucion.ipynb        -> superresolución

Partimos del código base de la asignatura (PyTorch, torchvision.transforms.v2,
MSELoss, Adam lr=0.001, batch 64) y lo hacemos genérico: la entrada del modelo
se obtiene aplicando una función de transformación (fn_entrada) a la imagen
limpia, y el objetivo es SIEMPRE la imagen limpia de 28x28.

Autores: Aimar Daniel Alejandro Santana y Pablo Martínez Suárez.
"""

import json
import random
import time
from contextlib import contextmanager
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from skimage.metrics import structural_similarity
from torch.utils.data import DataLoader, TensorDataset, random_split
from torchvision import datasets
from torchvision.transforms import v2

# ---------------------------------------------------------------------------
# Rutas del proyecto (relativas a la carpeta donde está este fichero)
# ---------------------------------------------------------------------------
RAIZ = Path(__file__).resolve().parent
DIR_DATOS = RAIZ / "data"
DIR_FIGURAS = RAIZ / "figuras"
DIR_MODELOS = RAIZ / "modelos"
DIR_RESULTADOS = RAIZ / "resultados"

# Semillas fijas para que todos los experimentos sean comparables
SEMILLA = 42             # semilla general (pesos, barajado, ruido de entrenamiento)
SEMILLA_VALIDACION = 123  # semilla del ruido de validación
SEMILLA_TEST = 2024       # semilla del ruido de test y de las figuras

# Índices fijos del conjunto de test: la primera aparición de cada dígito 0-9.
# Se usan en TODAS las matrices de imágenes para poder comparar experimentos.
INDICES_FIJOS = [3, 2, 1, 18, 4, 8, 11, 0, 61, 7]


# ---------------------------------------------------------------------------
# Reproducibilidad y dispositivo
# ---------------------------------------------------------------------------
def set_seed(semilla=SEMILLA):
    """Fija las semillas de torch, torch.cuda, numpy y random y activa cuDNN determinista.

    Args:
        semilla (int): semilla a utilizar (42 por defecto).
    """
    random.seed(semilla)
    np.random.seed(semilla)
    torch.manual_seed(semilla)
    torch.cuda.manual_seed_all(semilla)
    # cuDNN determinista: mismas operaciones -> mismos resultados en GPU
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_device():
    """Devuelve el dispositivo de cálculo: 'cuda' si hay GPU disponible y, si no, 'cpu'."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ---------------------------------------------------------------------------
# Datos
# ---------------------------------------------------------------------------
# Transformación limpia del código base: a Tensor y escalado [0.0, 1.0].
# Se mantiene como referencia: get_loaders produce exactamente el mismo resultado
# precargando los datos (ver precargar_mnist), y la usamos para comprobarlo.
transform = v2.Compose([
    v2.ToImage(),
    v2.ToDtype(torch.float32, scale=True)
])


def precargar_mnist(train):
    """Carga MNIST una sola vez en memoria como TensorDataset.

    Aplicar `transform` imagen a imagen en cada época es lento (conversión PIL ->
    tensor en CPU para 60.000 imágenes en cada pasada). Como la transformación es
    determinista, la aplicamos una única vez a todo el conjunto: ToImage +
    ToDtype(float32, scale=True) sobre una imagen uint8 equivale a convertir a
    float32 y escalar a [0, 1] (uint8 / 255), con forma [N, 1, 28, 28].
    Usamos la misma operación que torchvision internamente, multiplicar por
    1/255, para que el resultado sea idéntico bit a bit (dividir entre 255
    difiere en el último bit de algunos valores, ~6e-8).

    Args:
        train (bool): True para el conjunto de entrenamiento (60k), False para test (10k).

    Returns:
        TensorDataset: pares (imagen [1, 28, 28] float32 en [0, 1], etiqueta).
    """
    mnist = datasets.MNIST(root=DIR_DATOS, train=train, download=True)
    imagenes = mnist.data.unsqueeze(1).to(torch.float32).mul_(1.0 / 255)  # N, 28, 28 (uint8) -> N, 1, 28, 28 (float32)
    return TensorDataset(imagenes, mnist.targets)


def get_loaders(batch_size=64):
    """Crea los DataLoaders de MNIST, equivalentes a usar la transformación del código base.

    Los datos se precargan en memoria (precargar_mnist) para acelerar el
    entrenamiento. El conjunto de entrenamiento original (60.000 imágenes) se
    separa en 54.000 de entrenamiento y 6.000 de validación con semilla fija.
    Solo se baraja el entrenamiento; el test (10.000 imágenes) no se baraja.

    Args:
        batch_size (int): tamaño de lote (64 por defecto, como en clase).

    Returns:
        tuple: (train_loader, val_loader, test_loader)
    """
    train_completo = precargar_mnist(train=True)
    test_dataset = precargar_mnist(train=False)

    # Separación 54k / 6k reproducible (generador propio con semilla fija)
    generador = torch.Generator().manual_seed(SEMILLA)
    train_dataset, val_dataset = random_split(train_completo, [54000, 6000], generator=generador)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    return train_loader, val_loader, test_loader


# ---------------------------------------------------------------------------
# Funciones de transformación de la entrada
# Reciben un lote de imágenes limpias [N, 1, 28, 28] y devuelven la entrada del modelo
# ---------------------------------------------------------------------------
def identidad(x):
    """Reconstrucción simple: la entrada es la propia imagen limpia."""
    return x


def añadir_ruido(x, sigma):
    """Añade ruido gaussiano N(0, sigma²) y recorta el resultado al rango [0, 1].

    Args:
        x (Tensor): lote de imágenes limpias [N, 1, 28, 28] en [0, 1].
        sigma (float): desviación típica del ruido.

    Returns:
        Tensor: imágenes con ruido [N, 1, 28, 28] en [0, 1].
    """
    ruido = torch.randn_like(x) * sigma
    return torch.clamp(x + ruido, 0.0, 1.0)


def reducir_resolucion(x, tamaño):
    """Reduce la resolución con promedio por áreas: [N, 1, 28, 28] -> [N, 1, tamaño, tamaño].

    Args:
        x (Tensor): lote de imágenes limpias [N, 1, 28, 28].
        tamaño (int): lado de la imagen reducida (p. ej. 7 o 14).
    """
    return F.interpolate(x, size=(tamaño, tamaño), mode="area")


@contextmanager
def _rng_fijo(semilla, device):
    """Fija temporalmente la semilla sin alterar el estado global del RNG.

    Así el ruido de validación/test es siempre el mismo y, además, no cambia la
    secuencia aleatoria del entrenamiento.
    """
    dispositivos = [device] if torch.device(device).type == "cuda" else []
    with torch.random.fork_rng(devices=dispositivos):
        torch.manual_seed(semilla)
        yield


# ---------------------------------------------------------------------------
# Entrenamiento y evaluación
# ---------------------------------------------------------------------------
def _loss_validacion(modelo, val_loader, fn_entrada, criterion, device):
    """MSE medio en validación (con ruido reproducible gracias a la semilla fija)."""
    modelo.eval()
    perdida_total = 0.0
    with _rng_fijo(SEMILLA_VALIDACION, device):
        with torch.no_grad():
            for images, _ in val_loader:
                images = images.to(device)
                reconstruccion = modelo(fn_entrada(images))
                perdida_total += criterion(reconstruccion, images).item()
    return perdida_total / len(val_loader)


def entrenar(modelo, train_loader, val_loader, fn_entrada, epochs=10, lr=0.001, device=None):
    """Entrena un autoencoder con el mismo bucle que el código base, pero genérico.

    En cada lote la entrada del modelo es fn_entrada(imagen_limpia) y el objetivo
    es siempre la imagen limpia de 28x28 (MSELoss + Adam).

    Args:
        modelo (nn.Module): autoencoder a entrenar (ya en el dispositivo).
        train_loader, val_loader (DataLoader): datos de entrenamiento y validación.
        fn_entrada (callable): transforma el lote limpio en la entrada del modelo.
        epochs (int): número de épocas (10 por defecto).
        lr (float): tasa de aprendizaje de Adam (0.001 por defecto).
        device (torch.device): dispositivo; si es None se usa get_device().

    Returns:
        tuple: (historial, tiempo_total) donde historial = {'train': [...], 'val': [...]}
               y tiempo_total son los segundos de entrenamiento.
    """
    device = device or get_device()

    # Usamos MSELoss para medir la diferencia de píxel a píxel
    criterion = nn.MSELoss()
    optimizer = optim.Adam(modelo.parameters(), lr=lr)
    historial = {"train": [], "val": []}

    print("Iniciando entrenamiento del Autoencoder...\n")
    inicio = time.perf_counter()

    for epoch in range(epochs):
        modelo.train()
        perdida_total = 0.0

        for images, _ in train_loader:  # Ignoramos las labels (el _)
            images = images.to(device)
            entradas = fn_entrada(images)  # imagen con ruido, reducida, o la misma

            optimizer.zero_grad()
            # Pasamos la entrada y obtenemos la reconstrucción
            reconstruccion = modelo(entradas)

            # La pérdida es la diferencia entre la imagen ORIGINAL limpia y la reconstrucción
            loss = criterion(reconstruccion, images)
            loss.backward()
            optimizer.step()

            perdida_total += loss.item()

        perdida_media = perdida_total / len(train_loader)
        perdida_val = _loss_validacion(modelo, val_loader, fn_entrada, criterion, device)
        historial["train"].append(perdida_media)
        historial["val"].append(perdida_val)
        print(f"Epoch {epoch+1}/{epochs} | Loss de Reconstrucción (MSE): {perdida_media:.4f} | Validación: {perdida_val:.4f}")

    if torch.device(device).type == "cuda":
        torch.cuda.synchronize()
    tiempo_total = time.perf_counter() - inicio
    print(f"\nTiempo total de entrenamiento: {tiempo_total:.1f} s")
    return historial, tiempo_total


def evaluar(modelo, test_loader, fn_entrada, device=None):
    """Calcula MSE, PSNR (dB) y SSIM medios sobre TODO el conjunto de test.

    El ruido (si fn_entrada lo añade) es reproducible: se genera con una semilla fija.
    El PSNR y el SSIM se calculan imagen a imagen y se promedian
    (SSIM con skimage.metrics.structural_similarity, data_range=1.0).

    Returns:
        dict: {'MSE': ..., 'PSNR': ..., 'SSIM': ...}
    """
    device = device or get_device()
    modelo.eval()
    errores, psnrs, ssims = [], [], []

    with _rng_fijo(SEMILLA_TEST, device):
        with torch.no_grad():
            for images, _ in test_loader:
                images = images.to(device)
                salidas = modelo(fn_entrada(images))

                # MSE por imagen: media sobre los 784 píxeles
                mse_img = ((salidas - images) ** 2).flatten(1).mean(dim=1)
                errores.append(mse_img.cpu())
                # PSNR por imagen con rango de píxel 1.0 (se evita log(0))
                psnrs.append((10 * torch.log10(1.0 / mse_img.clamp_min(1e-10))).cpu())

                originales_np = images.squeeze(1).cpu().numpy()
                salidas_np = salidas.squeeze(1).cpu().numpy()
                for original, salida in zip(originales_np, salidas_np):
                    ssims.append(structural_similarity(original, salida, data_range=1.0))

    return {
        "MSE": torch.cat(errores).mean().item(),
        "PSNR": torch.cat(psnrs).mean().item(),
        "SSIM": float(np.mean(ssims)),
    }


# ---------------------------------------------------------------------------
# Visualización
# ---------------------------------------------------------------------------
def obtener_ejemplos(modelo, test_loader, fn_entrada, device=None, indices=INDICES_FIJOS):
    """Pasa por el modelo las imágenes fijas del test y devuelve (originales, entradas, salidas).

    Las entradas se generan con la semilla de test, así que el ruido de las figuras
    es siempre el mismo. Todos los tensores se devuelven en CPU.
    """
    device = device or get_device()
    dataset = test_loader.dataset
    originales = torch.stack([dataset[i][0] for i in indices]).to(device)  # [n, 1, 28, 28]

    modelo.eval()
    with _rng_fijo(SEMILLA_TEST, device):
        with torch.no_grad():
            entradas = fn_entrada(originales)
            salidas = modelo(entradas)
    return originales.cpu(), entradas.cpu(), salidas.cpu()


def mostrar_matriz(originales, entradas, salidas, titulo, nombre_fichero, etiqueta_fila2="Con ruido", n=10):
    """Dibuja la matriz de 3 filas que pide el enunciado y la guarda en figuras/.

    Fila 1: "Original", fila 2: entrada del modelo (con ruido o reducida) y
    fila 3: "Autoencoder". El nombre de cada fila aparece a la izquierda.
    Se usa interpolation='nearest' para ver los píxeles reales (importante en
    las imágenes reducidas).

    Args:
        originales, entradas, salidas (Tensor): lotes [N, 1, H, W] (las entradas pueden ser más pequeñas).
        titulo (str): título de la figura.
        nombre_fichero (str): nombre del PNG (con prefijo del notebook, p. ej. '01_...png').
        etiqueta_fila2 (str): nombre de la segunda fila ("Con ruido", "Reducida 7x7", ...).
        n (int): número de columnas (imágenes) a mostrar.
    """
    filas = [(originales, "Original"), (entradas, etiqueta_fila2), (salidas, "Autoencoder")]
    fig, axes = plt.subplots(3, n, figsize=(1.5 * n, 5))

    for f, (imagenes, etiqueta) in enumerate(filas):
        for i in range(n):
            ax = axes[f, i]
            ax.imshow(imagenes[i].detach().cpu().squeeze(), cmap="gray", vmin=0, vmax=1, interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            if i == 0:
                ax.set_ylabel(etiqueta, fontsize=12, rotation=90, labelpad=10)

    fig.suptitle(titulo, fontsize=14)
    plt.tight_layout()
    _guardar_figura(fig, nombre_fichero)
    plt.show()


def curvas_entrenamiento(historiales, titulo, nombre_fichero):
    """Dibuja la loss (MSE) de entrenamiento y validación por época de uno o varios modelos.

    Args:
        historiales (dict): {nombre_modelo: {'train': [...], 'val': [...]}}.
        titulo (str): título de la figura.
        nombre_fichero (str): nombre del PNG en figuras/.
    """
    fig, ax = plt.subplots(figsize=(8, 5))
    colores = plt.rcParams["axes.prop_cycle"].by_key()["color"]

    for k, (nombre, historial) in enumerate(historiales.items()):
        color = colores[k % len(colores)]
        epocas = range(1, len(historial["train"]) + 1)
        ax.plot(epocas, historial["train"], "-o", color=color, markersize=4, label=f"{nombre} (train)")
        ax.plot(epocas, historial["val"], "--s", color=color, markersize=4, label=f"{nombre} (validación)")

    ax.set_xlabel("Época")
    ax.set_ylabel("Loss (MSE)")
    ax.set_title(titulo)
    ax.grid(alpha=0.3)
    ax.legend()
    plt.tight_layout()
    _guardar_figura(fig, nombre_fichero)
    plt.show()


def _guardar_figura(fig, nombre_fichero):
    """Guarda la figura en figuras/ como PNG a 150 dpi."""
    DIR_FIGURAS.mkdir(exist_ok=True)
    fig.savefig(DIR_FIGURAS / nombre_fichero, dpi=150, bbox_inches="tight")


# ---------------------------------------------------------------------------
# Utilidades de modelos
# ---------------------------------------------------------------------------
def contar_parametros(modelo):
    """Devuelve el número de parámetros entrenables del modelo."""
    return sum(p.numel() for p in modelo.parameters() if p.requires_grad)


def guardar_modelo(modelo, nombre_fichero, info=None):
    """Guarda los pesos del modelo en modelos/ (p. ej. '01_cnn_reconstruccion.pth').

    Args:
        modelo (nn.Module): modelo entrenado.
        nombre_fichero (str): nombre del .pth (con prefijo del notebook).
        info (dict, opcional): datos extra serializables (historial, tiempo...) que se
            guardan en un .json con el mismo nombre para no tener que reentrenar.
    """
    DIR_MODELOS.mkdir(exist_ok=True)
    ruta = DIR_MODELOS / nombre_fichero
    torch.save(modelo.state_dict(), ruta)
    if info is not None:
        with open(ruta.with_suffix(".json"), "w", encoding="utf-8") as f:
            json.dump(info, f, indent=2, ensure_ascii=False)


def cargar_modelo(modelo, nombre_fichero, device=None):
    """Carga en el modelo los pesos de modelos/<nombre_fichero>.

    Returns:
        tuple: (modelo, info) donde info es el diccionario del .json asociado (o None).
    """
    device = device or get_device()
    ruta = DIR_MODELOS / nombre_fichero
    modelo.load_state_dict(torch.load(ruta, map_location=device, weights_only=True))
    modelo.to(device)
    ruta_info = ruta.with_suffix(".json")
    info = None
    if ruta_info.exists():
        with open(ruta_info, encoding="utf-8") as f:
            info = json.load(f)
    return modelo, info
