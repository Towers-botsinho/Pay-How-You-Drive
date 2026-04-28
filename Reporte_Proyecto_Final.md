# Reporte Técnico de Proyecto Final
## Sistema Telemático Edge-AI para Seguros Automotrices Dinámicos (UBI)
**Proyecto de Proof of Concept (PoC) sobre Análisis de Video**

---

### Introducción
El modelo clásico de pólizas de seguro automotriz se basa en información demográfica asimétrica (edad, código postal, historial pasado). Este proyecto defiende una actualización del paradigma hacia el modelo de seguros **Usage-Based Insurance (UBI)** y **Pay-How-You-Drive (PHYD)**. 

El presente despliegue demuestra un prototipo de computación visual basado en Inteligencia Artificial en el borde (Edge AI) para monitoreo en vivo de cabina y vía. Combina tecnologías de última generación (**YOLO** para percepción rápida, **SAM** para segmentación condicional profunda y Rastreo Temporal) para evaluar, calificar y penalizar matemática y objetivamente la conducción de un cliente.

---

### 1. Arquitectura del Sistema (Demostrador Offline)
Dadas las restricciones de despliegue en hardware real (NVIDIA Jetson / NPU), este sistema se arquitecta como un motor de inferencia de video.

El pipeline procesa video generando **dos interfaces simultáneas**:
1. **Flujo C-V2X (ADAS):** Alertas visuales sobre el video para prevenir accidentes inminentes en tiempo de ejecución.
2. **Flujo Actuarial Seguro:** Cálculos "caja negra" que interpretan esos peligros, actualizan el "Score Dinámico" y recalculan primas económicamente.

---

### 2. Entrenamiento y Datasets (Origen de los Datos)
Las redes neuronales requieren enfoques de entrenamiento específicos para cada dominio de cámara:
* **Cámara de Cabina (Malos Hábitos):** Se recurre al dataset *StateFarm Distracted Driver Detection*, permitiendo hacer fine-tuning rápido de un modelo YOLO para detectar distracciones gravísimas (texto, somnolencia, falta de cinturón).
* **Cámara de Vía (Peligro de Colisión):** Se confía en el peso original de YOLO (COCO Dataset) para detección de otros autos e invasores de vía. 
* **Segmentación Especializada (SAM - Zero-Shot):** SAM entra de manera condicional (sin requerir dataset extra de entrenamiento). Cuando YOLO detecta un evento anómalo de proximidad, se usa la caja delimitadora (Box) como Prompt en SAM para lograr una segmentación de píxeles exacta y medir la geometría del accidente.

---

### 3. Pipeline de Datos y Función Actuarial
El ciclo de información opera bajo esta lógica de 5 pasos:
1. **Captura:** OpenCV analiza un frame a 30 FPS.
2. **Inferencia Visual:** YOLO extrae detecciones en formatos de coordenadas (X, Y) y confianzas.
3. **Consolidación Tracking:** Ocurre un proceso temporal donde si detectar una anomalía supera el *threshold* de segundos permitido (ej. mirar al teléfono por > 2 segundos), se marca un *Trigger*.
4. **Consulta Diccionario Actuarial:** El trigger envía una búsqueda al `CSV de Penalizaciones` el cual contiene simulaciones basadas en literatura UBI sobre el aumento en `Probabilidad de Siniestro`.
5. **Recálculo Ecuacional:** Se aplica la fórmula determinística **Score_Riesgo = ∑ Penalizaciones**.

#### 3.1 Categorización de Riesgo
Este score muta en tiempo real modificando la prima del cliente bajo tres tercios lógicos para mostrar una respuesta instantánea y fácil de consumir:
* 🟢 **Bajo Riesgo (0-20 pts):** Conducción responsable.
* 🟡 **Medio Riesgo (21-50 pts):** Historial moderado, alerta con propensión a siniestros.
* 🔴 **Alto Riesgo (51+ pts):** Penalización inminente de la póliza de seguros debido a distracciones sostenidas.

### Conclusión Técnica
Esta demostración evidencia de forma tangible cómo librerías gratuitas y modelos *open source* (YOLO + SAM) pueden componer un ecosistema de software extremadamente valioso comercialmente para empresas corporativas de nivel Transnacionales. Al convertir simple "video" a una "auditoría estructurada tabular", este proyecto resitúa la telemática pasiva antigua (acelerómetros) frente a la **Telemática Visual Contextual**.
