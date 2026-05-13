from ultralytics import YOLO

def main():
    print("=== INICIANDO ENTRENAMIENTO: CLASIFICADOR DE OJOS ===")
    
    # Usamos la arquitectura base de Clasificación (yolov8n-cls)
    model = YOLO("yolov8n-cls.pt")
    
    # Entrenar el modelo
    # El path apunta a la carpeta 'data' que tiene adentro 'train' y 'test'
    results = model.train(
        data="dataset_entrenamiento_ojos/data",
        epochs=15,              # 15 vueltas sobre el dataset (puedes subirlo a 30 si ves que aprende lento)
        imgsz=128,              # Tamaño de las imágenes de ojos (son pequeñas)
        batch=32,               # Cuántas imágenes procesa a la vez
        name="yolov8_entrenado_ojos",  # Nombre de la carpeta de resultados
        project="runs/classify" # Donde se guardarán los pesos
    )
    
    print("\n[ÉXITO] Entrenamiento finalizado.")
    print("Tu nuevo modelo está guardado en: runs/classify/yolov8_entrenado_ojos/weights/best.pt")
    print("Mueve o renombra ese archivo a 'yolov8_entrenado_ojos.pt' en la carpeta principal para que lo use main_demo.py.")

if __name__ == "__main__":
    main()
