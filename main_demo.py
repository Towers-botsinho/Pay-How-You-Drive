import cv2
import pandas as pd
import numpy as np
import os
import glob
from ultralytics import YOLO

class RiskActuaryEngine:
    def __init__(self, csv_path):
        print(f"[INFO] Cargando reglas actuariales desde: {csv_path}")
        self.rules = pd.read_csv(csv_path)
        self.current_score = 0
        self.total_prima_aumento = 0.0
        self.active_penalties = []
        
    def evaluate_triggers(self, trigger_name):
        match = self.rules[self.rules['Habito_Detectado'].str.contains(trigger_name, case=False, na=False)]
        
        if not match.empty:
            puntos = int(match.iloc[0]['Puntos_Penalizacion_Score'])
            dinero = float(match.iloc[0]['Impacto_Simulado_Prima_Mensual_USD'])
            
            self.current_score += puntos
            self.total_prima_aumento += dinero
            
            log_msg = f"{trigger_name} (+{puntos} pts)"
            # Evitamos duplicar en pantalla mensajes idénticos seguiditos
            if not self.active_penalties or self.active_penalties[0] != log_msg:
                self.active_penalties.insert(0, log_msg)
                print(f"  [ACTUARIO] {log_msg}")
            
            # Mantener máximo los 4 últimos mensajes en el video
            if len(self.active_penalties) > 4:
                self.active_penalties.pop()

    def get_risk_tier(self):
        if self.current_score <= 20:
            return "RIESGO BAJO", (0, 255, 0)     # Verde
        elif self.current_score <= 50:
            return "RIESGO MEDIO", (0, 255, 255)  # Amarillo
        else:
            return "RIESGO ALTO", (0, 0, 255)     # Rojo

    def reset_score(self):
        """Reinicia el score al comenzar un nuevo video"""
        self.current_score = 0
        self.total_prima_aumento = 0.0
        self.active_penalties = []

class VisionSystem:
    def __init__(self):
        print("[INFO] Inicializando Pipeline Visual YOLOv8")
        self.yolo = YOLO('yolov8n.pt') 
        
    def process_frame(self, frame, engine):
        """ Ejecuta inferencia REAL de YOLO en el frame """
        results = self.yolo(frame, verbose=False)[0]
        
        # plot() dibuja automáticamente los cuadritos de YOLO (la caja roja) en el frame
        annotated_frame = results.plot()
        
        for box in results.boxes:
            cls_id = int(box.cls[0])
            class_name = self.yolo.names[cls_id]
            
            if class_name == 'cell phone':
                engine.evaluate_triggers("celular")
            elif class_name == 'person':
                engine.evaluate_triggers("peatonal")
            elif class_name == 'car' or class_name == 'truck':
                x1, y1, x2, y2 = box.xyxy[0]
                area = (x2 - x1) * (y2 - y1)
                h, w, _ = frame.shape
                if area > (h * w * 0.10): 
                    engine.evaluate_triggers("Distancia")
                
        return annotated_frame


def draw_hud(frame, engine):
    tier_text, color = engine.get_risk_tier()
    h, w, _ = frame.shape
    
    cv2.rectangle(frame, (10, 10), (380, 160), (30, 30, 30), -1)
    cv2.rectangle(frame, (10, 10), (380, 160), color, 2)
    
    cv2.putText(frame, f"ESTADO: {tier_text}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
    cv2.putText(frame, f"Score Peligro Acum: {engine.current_score} pts", (20, 75), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
    cv2.putText(frame, f"Aumento Prima (USD): +${engine.total_prima_aumento:.2f}", (20, 105), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
    
    y_offset = 130
    for penalty in engine.active_penalties:
        cv2.putText(frame, penalty, (20, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 200, 255), 1)
        y_offset += 20

    return frame


def main():
    print("=== Iniciando Creador de Demos (Modo Batch) ===")
    
    engine = RiskActuaryEngine('reglas_penalizacion.csv')
    vision = VisionSystem()
    
    # Carpetas para los clips
    input_dir = "clips_entrada"
    output_dir = "clips_preprocesados"
    
    os.makedirs(input_dir, exist_ok=True)
    os.makedirs(output_dir, exist_ok=True)
    
    # Buscar todos los videos en la carpeta de entrada
    video_files = glob.glob(os.path.join(input_dir, "*.mp4"))
    
    if not video_files:
        print(f"\n[ALERTA] Tu carpeta '{input_dir}' está vacía.")
        print(f"Por favor, mete tus clips .mp4 en la carpeta:")
        print(f" -> {os.path.abspath(input_dir)}")
        print("Y vuelve a correr este código para procesarlos todos de golpe.")
        return

    print(f"\n[INFO] Encontré {len(video_files)} video(s) para preprocesar.")
    
    for video_path in video_files:
        base_name = os.path.basename(video_path)
        output_path = os.path.join(output_dir, f"DEMO_FINAL_{base_name}")
        
        print(f"\n---------------------------------------------")
        print(f"[TRABAJANDO] Procesando el clip: {base_name}...")
        
        # Reiniciar los puntos a cero para cada video nuevo
        engine.reset_score()
        
        cap = cv2.VideoCapture(video_path) 
        if not cap.isOpened():
            print(f"[ERROR] No se pudo leer {base_name}")
            continue

        fps = int(cap.get(cv2.CAP_PROP_FPS))
        if fps == 0: fps = 30
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        fourcc = cv2.VideoWriter_fourcc(*'mp4v') 
        out = cv2.VideoWriter(output_path, fourcc, fps, (w, h))
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break 
                
            # Procesar IA + HUD
            processed_frame = vision.process_frame(frame, engine)
            final_frame = draw_hud(processed_frame, engine)
            
            # Escribir frame al video final de forma "invisible"
            out.write(final_frame)

        cap.release()
        out.release()
        print(f"[¡LISTO!] Video generado: {output_path}")

    cv2.destroyAllWindows()
    print(f"\n=== Todo terminado. Revisa tu carpeta '{output_dir}' para ver tus videos de presentación ===")

if __name__ == '__main__':
    main()
