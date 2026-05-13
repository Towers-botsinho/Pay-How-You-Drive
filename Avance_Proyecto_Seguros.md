# Avance de Proyecto: Sistema Telemático Edge-AI para Seguros Automotrices (UBI)

## 1. Diagrama de Arquitectura

El siguiente diagrama ilustra el flujo lógico de la aplicación, mostrando cómo interactúa la percepción visual con el análisis de riesgo.

```mermaid
graph TD
    A[Captura de Video / Frame] --> B(YOLOv8: Percepción y Detección Rápida)
    B --> C{¿Riesgo Geométrico?}
    C -- Sí (Ej. Coche muy cerca) --> D(SAM: Segmentación Exacta del Vehículo)
    C -- No --> E[Extracción de Etiquetas: Celular, Peatón]
    D --> F[Motor Actuarial y Tracking Temporal]
    E --> F
    F --> G(Evaluación CSV: Asignación de Penalización y Score)
    G --> H(Generación del HUD / Reporte Dinámico)
```
*Nota sobre el flujo:* La captura de imagen pasa por **YOLO** para una detección ultrarrápida. Si YOLO detecta una posible colisión inminente (bounding box ocupando gran área), hace un "crop" o le pasa las coordenadas a **SAM** para medir la silueta geométrica exacta. Finalmente, las infracciones se mandan a un motor lógico que, auxiliado opcionalmente por un LLM (como Gemma) en la nube, genera una descripción semántica de la infracción para la aseguradora.

---

## 2. Definición de Modelos

Para cumplir con el pipeline propuesto, emplearemos los siguientes modelos, cada uno con una responsabilidad aislada:

*   **YOLOv8 (You Only Look Once):** Es nuestro modelo primario de *Detección de Objetos*. Su función específica es barrer cada fotograma a alta velocidad (Real-Time) para localizar objetos detonantes de riesgo (teléfonos celulares, peatones y la caja delimitadora de otros vehículos).
*   **SAM (Segment Anything Model):** Modelo fundacional de *Segmentación*. Su función específica es activarse bajo demanda (cero-shot) recibiendo las coordenadas de YOLO para recortar la silueta exacta del coche de enfrente. Ayuda a calcular la distancia real y el límite del carril con precisión de píxeles cuando hay peligro de choque.
*   **Motor Actuarial de Reglas / LLM Evaluator:** Un sistema lógico que funciona como el "Cerebro de la Aseguradora". Recibe las detecciones (Ej. "Celular > 2 segundos") y busca su impacto en probabilidad de choque para actualizar el "Score de Riesgo". 

---

## 3. Análisis de Factibilidad

**Tiempos de procesamiento:**
Ejecutando en una máquina local estándar (sin GPU dedicada masiva), YOLOv8 en su versión 'nano' puede procesar el video a unos **15-30 frames por segundo (FPS)** de forma estable. Sin embargo, al invocar a SAM (un modelo fundacional mucho más pesado), el procesamiento caería a **1-3 FPS**. Por ello, el diseño condiciona el uso de SAM únicamente a los momentos de "riesgo inminente", manteniendo el resto del pipeline fluido. Para la entrega, usaremos un esquema de procesamiento *offline* (Batch) para generar el video preprocesado y evadir cuellos de botella en vivo.

**3 Principales Retos Técnicos:**
1.  **Saturación de Memoria por Modelos Pesados:** Correr SAM y YOLO simultáneamente puede agotar la VRAM de la máquina, causando que el programa se cierre inesperadamente.
2.  **Oclusión y Pérdida de Tracking:** Para penalizar malos hábitos, necesitamos medir la duración (ej. 3 segundos viendo el celular). Si YOLO pierde la detección del celular por 1 fotograma debido a movimiento rápido (oclusión), el contador de tiempo podría reiniciarse erróneamente, emitiendo falsos negativos.
3.  **Falsos Positivos Conceptuales:** YOLO podría confundir acciones legítimas del conductor (como rascarse la cara o ajustarse los lentes) clasificándolas como "uso del celular", lo cual afectaría injustamente la prima de seguro simulada.

---

## 4. Cronograma de Próximos Pasos (Próximos 7 Días)

A continuación, las tareas para consolidar el prototipo de cara a la demostración final:

*   **Día 1-2:** Búsqueda, recorte y curación de clips de video de muestra (dashcams mostrando invasión de carril y conductores usando celular).
*   **Día 3-4:** Refinamiento del código Python (`main_demo.py`): programación del tracking temporal para no penalizar el primer frame, sino exigir una duración mínima.
*   **Día 5:** Integración de la heurística de tamaño de bounding-box para emular la detección de acercamiento peligroso (Tailgating).
*   **Día 6:** Pruebas de estrés renderizando toda la carpeta de videos por lotes (*Batch Processing*) para garantizar que el guardado a `.mp4` funciona sin corromperse.
*   **Día 7:** Renderizado final de los clips de presentación y elaboración de conclusiones finales para defensa del proyecto.
