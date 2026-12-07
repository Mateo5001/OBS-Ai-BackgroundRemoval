# AI Background Removal para OBS

[![Última versión](https://img.shields.io/github/v/release/Mateo5001/OBS-Ai-BackgroundRemoval?label=%C3%BAltima%20versi%C3%B3n)](https://github.com/Mateo5001/OBS-Ai-BackgroundRemoval/releases/latest)

Filtro de OBS Studio que quita el fondo de la cámara **sin pantalla verde**. Un modelo de IA recorta
a la persona en tiempo real y lo demás queda transparente, así que puedes poner cualquier imagen o
video detrás en la escena.

## Descargar e instalar

**[⬇ Descargar la última versión](https://github.com/Mateo5001/OBS-Ai-BackgroundRemoval/releases/latest)**
(Windows 10/11, OBS 31 o superior)

1. Descarga el `.zip` de la última release.
2. Descomprime la carpeta `obs-ai-bgremoval` en `C:\ProgramData\obs-studio\plugins\`.
3. En OBS: clic derecho en tu cámara → **Filtros** → **+** → **Eliminar fondo (IA)**.

## Funciones

- **Dos modelos:** *Calidad* (Robust Video Matting: bordes estables, manos definidas) y *Rápido*
  (MediaPipe Selfie Segmentation).
- **GPU vía DirectML** (AMD, NVIDIA e Intel); si falla, pasa a CPU automáticamente.
- **Conservar objetos (silla):** captura una vez el fondo vacío y se mantiene todo lo que no estaba
  en esa captura, aunque no sea una persona.
- **Corrección al instante:** usa esa captura para ajustar las zonas en movimiento sin retrasar la cámara.
- **Bordes afinados:** contorno a resolución completa y sin el halo de color del fondo.
- Ajustes de umbral, suavizado de bordes y suavizado temporal.

## Cómo funciona

```
Cámara ─► textura completa ─► reducción en GPU ─► lectura a CPU ─► hilo IA (ONNX Runtime)
   │                                                                     │
   └──────────► shader: color × smoothstep(máscara) ◄── textura máscara ◄┘
```

La inferencia corre en un hilo aparte: si el modelo va más lento que la cámara, se reutiliza la
última máscara y el video nunca se traba.

| Archivo | Qué hace |
|---|---|
| `src/plugin-main.c` | Registro del módulo en OBS |
| `src/bg-filter.cpp` | El filtro: render, hilo de inferencia, captura de fondo, ajustes |
| `src/mask-ops.hpp` | Operaciones sobre la máscara: diferencias, suavizado, limpieza de manchas y huecos |
| `src/segmenter.cpp` | Envoltura de ONNX Runtime; soporta RVM y modelos de una imagen |
| `data/effects/mask_alpha.effect` | Shader que corrige el movimiento, afina los bordes y aplica la máscara |
| `cmake/onnxruntime.cmake` | Enlaza ONNX Runtime y copia sus DLL |

## Compilar desde el código (Windows)

Requisitos: Visual Studio 2026 con C++, CMake 3.28+, Git.

```powershell
.\scripts\setup.ps1          # descarga ONNX Runtime, DirectML y los modelos
cmake --preset windows-vs2026
cmake --build --preset windows-vs2026
cmake --install build_x64 --config RelWithDebInfo --prefix release
```

La primera configuración descarga también las fuentes y dependencias de OBS y tarda varios minutos.
El resultado queda en `release\obs-ai-bgremoval`; cópialo a `C:\ProgramData\obs-studio\plugins\`.

## Licencia

GPL-3.0 (ver `LICENSE`). Es compatible con libobs (GPL-2.0 o posterior) y con los modelos que usa:
Robust Video Matting (PeterL1n, GPL-3.0) y MediaPipe Selfie Segmentation (Google, Apache-2.0).
Los modelos no se incluyen en el repositorio: `scripts/setup.ps1` los descarga de sus fuentes oficiales.
