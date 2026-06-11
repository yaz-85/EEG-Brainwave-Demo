# EEG Brainwave Demo — Muse 2

Demostración interactiva de bandas de frecuencia cerebral en tiempo real usando la diadema **Muse 2** y Python. Muestra señal EEG cruda, detecta artefactos de parpadeo y tensión muscular, y visualiza la potencia relativa de las cinco bandas cerebrales (delta, theta, alfa, beta, gamma) mientras guía al usuario con instrucciones específicas para modularlas.

---

## Requisitos de hardware

- Diadema **Muse 2** (o Muse S)
- Bluetooth habilitado en la computadora
- **BlueMuse** instalado y corriendo ([descargar aquí](https://github.com/kowalej/BlueMuse))

> BlueMuse es la aplicación que conecta la Muse por Bluetooth y transmite los datos EEG como un stream LSL (Lab Streaming Layer). Debe estar activo antes de iniciar la demo.

---

## Instalación

### 1. Clonar el repositorio

```bash
git clone https://github.com/tu-usuario/eeg-brainwave-demo.git
cd eeg-brainwave-demo
```

### 2. Crear un entorno virtual (recomendado)

```bash
python -m venv venv

# Windows
venv\Scripts\activate

# macOS / Linux
source venv/bin/activate
```

### 3. Instalar dependencias

```bash
pip install -r requirements.txt
```

### 4. Fuentes tipográficas

Las fuentes ya están incluidas en el repositorio:
- HelloChristmas-1Ge70.ttf (Encabezados). Disponible: https://www.fontspace.com/hello-christmas-font-f62109
- Timeburner-xJB8.ttf (Texto de cuerpo). Disponible: https://www.fontspace.com/timeburner-font-f15111

---

## Uso

### Paso 1 — Conectar la Muse

1. Enciende tu diadema Muse 2
2. Abre BlueMuse y empareja el dispositivo
3. En BlueMuse, inicia el stream LSL (botón "Start")

### Paso 2 — Ejecutar la demo

```bash
python eeg_demo_gui.py
```

### Paso 3 — Seguir la demo

La aplicación guía al usuario por cinco pantallas:

| Pantalla | Descripción |
|----------|-------------|
| **Bienvenida** | Pantalla inicial con botón "Iniciar demo" |
| **Conexión** | Busca el stream LSL de BlueMuse y confirma la conexión |
| **Señal cruda** | Muestra EEG en tiempo real; pide parpadear y apretar los dientes para identificar artefactos |
| **Bandas cerebrales** | Visualiza las 5 bandas en tiempo real con instrucciones para modular cada una |
| **Despedida** | Resumen de lo explorado |

---

## Pipeline de procesamiento de señal

Cada ventana de EEG pasa por el siguiente preprocesamiento antes de calcular la potencia de bandas:

1. **Detrend lineal** — elimina deriva DC y tendencias lentas
2. **Filtro notch 60 Hz** — suprime ruido de línea eléctrica (estándar México/EE.UU.)
3. **Filtro pasa-banda 0.5–45 Hz** — Butterworth orden 4, `filtfilt` (fase cero)
4. **Normalización z-score** — centra y escala la señal a varianza unitaria
5. **PSD con Welch** — ventana Hann, `nperseg = min(512, N//2)`
6. **Potencia relativa** — cada banda se divide entre la potencia total; el eje Y muestra fracción (0–1)
7. **Suavizado EMA** (α = 0.3) — reduce varianza visual entre actualizaciones

---

## Dependencias

| Paquete | Versión mínima | Uso |
|---------|----------------|-----|
| PyQt6 | 6.4.0 | Interfaz gráfica |
| pylsl | 1.16.0 | Recepción del stream EEG via LSL |
| numpy | 1.24.0 | Procesamiento numérico |
| scipy | 1.10.0 | Filtros digitales y PSD |
| matplotlib | 3.7.0 | Gráficas en tiempo real |

---

## Licencia

MIT — ver archivo [LICENSE](LICENSE).
