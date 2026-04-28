# Sistema Telemático Edge-AI para Seguros Automotrices (UBI)

Prototipo de sistema de visión computacional para aseguradoras que emplea modelos Edge AI (YOLO) para detectar malos hábitos de conducción y estimar un score de riesgo dinámico (Pay-How-You-Drive).

## 🚀 Instalación y Setup (Para el Equipo)

1. Clona este repositorio en tu computadora:
```bash
git clone <URL_DEL_REPOSITORIO_AQUI>
cd "deep P3"
```

2. Instala las dependencias necesarias de Inteligencia Artificial:
```bash
pip install -r requirements.txt
```

## 🧠 Instrucciones de Uso (Generador de Demos)

Este proyecto está diseñado para funcionar en modo *Batch* (procesamiento por lotes).

1. Al correr el script por primera vez, se generarán dos carpetas: `clips_entrada` y `clips_preprocesados`.
2. Coloca tus videos crudos `.mp4` en la carpeta `clips_entrada`.
3. Ejecuta el motor principal:
```bash
python main_demo.py
```
4. Recoge tus videos analizados (con HUD Actuarial y detecciones de YOLO) desde la carpeta `clips_preprocesados`.

## ⚙️ ¿Cómo funciona el Motor Actuarial?
El motor YOLO extrae los hallazgos de visión de cada frame y busca coincidencias en `reglas_penalizacion.csv`, asignando dinámicamente un aumento a la prima del seguro usando la fórmula: `Score_Riesgo = ∑ Penalizaciones`.
