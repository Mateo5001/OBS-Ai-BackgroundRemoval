# obs-ai-bgremoval

Filtro de OBS Studio que quita el fondo de la cámara **sin pantalla verde**: un modelo de
segmentación de personas (MediaPipe Selfie Segmentation, ONNX) genera una máscara que se usa como
canal alfa. Lo que no es persona queda transparente, así que puedes poner cualquier imagen o
video detrás en la escena.

## Cómo funciona

```
Cámara ─► textura completa ─► reducción en GPU (256×144) ─► lectura a CPU ─► hilo IA (ONNX Runtime)
   │                                                                            │
   └──────────────► shader: color × smoothstep(máscara) ◄── textura máscara ◄───┘
```

- La inferencia corre en un hilo aparte: si el modelo va más lento que la cámara, se reutiliza la
  última máscara y el video nunca se traba.
- GPU vía **DirectML** (funciona con AMD, NVIDIA e Intel); si falla, cae a CPU automáticamente.
- Ajustes: umbral, suavizado de bordes y suavizado temporal (reduce el parpadeo).

| Archivo | Qué hace |
|---|---|
| `src/plugin-main.c` | Registro del módulo en OBS |
| `src/bg-filter.cpp` | El filtro: render, hilo de inferencia, ajustes |
| `src/segmenter.cpp` | Envoltura de ONNX Runtime; detecta NHWC/NCHW del modelo |
| `data/effects/mask_alpha.effect` | Shader que aplica la máscara |
| `cmake/onnxruntime.cmake` | Enlaza ONNX Runtime y copia sus DLL |

## Compilar (Windows)

Requisitos: Visual Studio 2026 con C++, CMake 3.28+, Git.

```powershell
.\scripts\setup.ps1          # descarga plantilla oficial, ONNX Runtime, DirectML y el modelo
cmake --preset windows-vs2026
cmake --build --preset windows-vs2026
```

La primera configuración descarga también las fuentes y dependencias de OBS (la plantilla oficial
lo hace sola) y tarda varios minutos.

## Instalar

```powershell
cmake --install build_x64 --config RelWithDebInfo --prefix release
Copy-Item release\obs-ai-bgremoval C:\ProgramData\obs-studio\plugins\ -Recurse -Force
```

(OBS carga los plugins de `C:\ProgramData\obs-studio\plugins\<nombre>\bin\64bit` y `\data`.)

En OBS: clic derecho en la cámara → Filtros → **+** → *Eliminar fondo (IA)*.

## Licencia

GPL-3.0 (ver `LICENSE`). Es compatible con libobs (GPL-2.0 o posterior) y con los modelos que usa:
Robust Video Matting (PeterL1n, GPL-3.0) y MediaPipe Selfie Segmentation (Google, Apache-2.0).
Los modelos no se incluyen en el repositorio: `scripts/setup.ps1` los descarga de sus fuentes oficiales.
