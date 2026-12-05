# Práctica 2 · Autoencoders — Aprendizaje Automático II

**Autores:** Aimar Daniel Alejandro Santana y Pablo Martínez Suárez

## Descripción

Usamos autoencoders sobre el conjunto **MNIST** para dos tareas:

- **Eliminación de ruido:** el autoencoder recibe imágenes con ruido gaussiano (varios niveles de ruido) y devuelve la imagen limpia.
- **Superresolución:** el autoencoder recibe imágenes reducidas (7x7, 14x14 y otras resoluciones) y genera imágenes de 28x28.

La memoria de la práctica está en [`memoria/Memoria_Practica2_Autoencoders.pdf`](memoria/Memoria_Practica2_Autoencoders.pdf).

Primero comparamos un autoencoder **denso** y uno **convolucional** en igualdad de condiciones para elegir la arquitectura base (`01_eleccion_arquitectura.ipynb`). Los resultados se muestran con matrices de tres filas: imágenes originales, imágenes con ruido o reducidas, y la salida del autoencoder.

El enunciado de la práctica y el código base (clases `AutoencoderDenso` y `AutoencoderCNN`) son del profesor de la asignatura. No se incluyen en este repositorio; el código de los notebooks parte de esas clases y las extiende.

## Estructura del proyecto

```
AA2-Practica2-Autoencoders/
├── 01_eleccion_arquitectura.ipynb   # Comparativa denso vs convolucional (común)
├── 02_eliminacion_ruido.ipynb       # Eliminación de ruido (Aimar)
├── 03_superresolucion.ipynb         # Superresolución (Pablo)
├── utils.py                         # Funciones comunes: datos, entrenamiento, métricas, figuras
├── memoria/                         # Memoria en PDF (y su fuente HTML con el logo)
├── figuras/                         # Figuras PNG (150 dpi) con prefijo del notebook: 01_, 02_, 03_
├── modelos/                         # Pesos .pth entrenados (+ .json con historial y tiempo)
├── resultados/                      # Tablas de métricas en CSV con prefijo del notebook
├── requirements.txt                 # Dependencias con versiones exactas
└── data/                            # MNIST (se descarga automáticamente, no se sube a git)
```

### Funciones de `utils.py`

| Función | Uso |
|---|---|
| `set_seed`, `get_device` | Reproducibilidad (semilla 42, cuDNN determinista) y selección de GPU/CPU. |
| `get_loaders` | MNIST: 54.000 entrenamiento / 6.000 validación / 10.000 test, batch 64. |
| `identidad`, `añadir_ruido`, `reducir_resolucion` | Transforman el lote limpio en la entrada del modelo. |
| `entrenar` | Bucle de entrenamiento de clase (MSELoss + Adam lr=0.001): entrada `fn_entrada(x)`, objetivo la imagen limpia de 28x28 (u otra resolución con `fn_objetivo`). |
| `evaluar` | MSE, PSNR (dB) y SSIM medios en todo el test, con ruido reproducible. |
| `obtener_ejemplos`, `mostrar_matriz` | Matriz de 3 filas (Original / entrada / salida, con etiquetas configurables) con las mismas 10 imágenes del test (un dígito de cada clase). |
| `curvas_entrenamiento` | Loss de entrenamiento y validación por época. |
| `contar_parametros`, `guardar_modelo`, `cargar_modelo` | Utilidades de modelos. |

## Instalación del entorno

Se usa un entorno de conda con Python 3.11. **Crea el entorno fuera de carpetas sincronizadas** (OneDrive, Dropbox...): la ubicación por defecto de conda es adecuada.

```bash
conda create -n aa2-p2 python=3.11 -y
conda activate aa2-p2
```

**Con GPU NVIDIA.** En Windows, `pip install torch` instala la versión solo CPU, así que primero hay que instalar PyTorch desde el índice oficial con la versión de CUDA compatible con el driver (consulta `nvidia-smi`). Nosotros usamos CUDA 13.0:

```bash
pip install torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cu130
pip install -r requirements.txt
```

**Sin GPU (solo CPU).**

```bash
pip install -r requirements.txt
```

El código detecta el dispositivo automáticamente (`get_device()`) y funciona igual en CPU, aunque entrena más despacio.

Por último, registra el kernel de Jupyter:

```bash
python -m ipykernel install --user --name aa2-p2 --display-name "Python (aa2-p2)"
```

Para comprobar la instalación:

```bash
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

## Cómo ejecutar

1. Activa el entorno (`conda activate aa2-p2`) y abre Jupyter en la carpeta del proyecto: `jupyter notebook`.
2. Abre los notebooks **en orden** (01 → 02 → 03) con el kernel **"Python (aa2-p2)"** y ejecuta todas las celdas. La primera vez se descarga MNIST en `./data`.
3. Los modelos entrenados están en `modelos/`. Para no reentrenar, pon `REENTRENAR = False` en la celda de configuración de la comparativa y se cargarán los pesos guardados.

También se puede ejecutar un notebook completo desde la terminal:

```bash
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.kernel_name=aa2-p2 01_eleccion_arquitectura.ipynb
```

## Flujo de trabajo

Trabajamos en paralelo con git sobre este repositorio:

- **Ramas:** cada uno trabaja **solo en su rama y en su notebook**:
  - `eliminacion-ruido` → Aimar → `02_eliminacion_ruido.ipynb`
  - `superresolucion` → Pablo → `03_superresolucion.ipynb`
- **Ficheros con prefijo:** cada notebook guarda sus figuras, modelos y resultados con su prefijo (`02_`, `03_`), así no hay conflictos entre ramas.
- **`utils.py` queda congelado** tras la fase 1 (base común). Las funciones nuevas se escriben en el notebook propio, salvo que se acuerde entre los dos moverlas a `utils.py`.
- **Integración:** al terminar, cada uno abre un **Pull Request hacia `main`**, que **revisa el compañero** antes de fusionarlo.
- **Ejecución final:** los tres notebooks se ejecutan de principio a fin en el **ordenador con GPU**, para que todas las salidas, tiempos y figuras del repositorio sean coherentes entre sí.

```bash
git checkout eliminacion-ruido      # o: git checkout superresolucion
git pull origin main                # traer los cambios comunes
# ... trabajar, commits pequeños en español ...
git push origin eliminacion-ruido
gh pr create --base main            # al terminar: Pull Request para revisión
```
