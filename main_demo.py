import cv2
import time
import pandas as pd
import requests
import json
import os
import glob
from ultralytics import YOLO

# ==============================================================================
# CONFIGURACIÓN
# ==============================================================================
CSV_PATH = "reglas_penalizacion.csv"
OLLAMA_URL = "http://localhost:11434/api/generate"

# ==============================================================================
# CAPA MOTOR DE RIESGO Y FINALIZACIÓN ACTUARIAL
# ==============================================================================
class ActuarialEngine:
    def __init__(self, csv_path):
        try:
            self.df = pd.read_csv(csv_path, index_col=0)
        except Exception as e:
            print(f"[ERROR] No se pudo leer {csv_path}. {e}")
            exit(1)
            
        self.reset_score()
        
        self.thresholds = [
            (5.0, 'Umbral 6 (>5.0s)'),
            (4.0, 'Umbral 5 (>4.0s)'),
            (3.0, 'Umbral 4 (>3.0s)'),
            (2.0, 'Umbral 3 (>2.0s)'),
            (1.5, 'Umbral 2 (>1.5s)'),
            (1.0, 'Umbral 1 (>1.0s)')
        ]

    def reset_score(self):
        self.score_riesgo = 0
        self.tiempo_penalizacion_total = 0.0
        self.prima_base = 50.0
        self.impacto_incremental = 0.0
        self.eventos = 0
        self.event_log = []

    def get_penalties_from_csv(self, acumulado):
        for limit, col in self.thresholds:
            if acumulado >= limit:
                try:
                    puntos = int(self.df.loc['Puntos_Penalizacion_Score', col])
                    usd = int(self.df.loc['Impacto_Simulado_Prima_Mensual_USD', col])
                    return puntos, usd, col
                except:
                    return 0, 0, None
        return 0, 0, None

    def penalize(self, duration, class_name):
        if duration < 0.5:
            return 
        
        excedente = duration - 0.5
        self.tiempo_penalizacion_total += excedente
        self.eventos += 1
        
        puntos, usd, umbral_name = self.get_penalties_from_csv(self.tiempo_penalizacion_total)
        
        if puntos > 0:
            self.score_riesgo += puntos
            self.impacto_incremental += usd
            
            log_str = f"[{time.strftime('%H:%M:%S')}] {class_name.upper()} | Duración: {duration:.1f}s | Umbral: {umbral_name} | Puntos: +{puntos} | Prima: +${usd}"
            self.event_log.append(log_str)
            print(f"    [ALERTA ACTUARIAL] {log_str}")

    def finalize_premium(self):
        return self.prima_base + (self.score_riesgo * 0.5) + (self.tiempo_penalizacion_total * 0.2) + self.impacto_incremental

# ==============================================================================
# CAPA LLM
# ==============================================================================
class LLMReporter:
    def generate_report(self, engine, duration_total):
        prompt = (f"Actúa como experto en seguros. Genera una NARRATIVA SEMÁNTICA en español (máx 4 líneas) para el cliente. "
                  f"El viaje de {duration_total:.1f} segundos tuvo {engine.eventos} eventos de riesgo (fatiga/distracción), "
                  f"acumulando {engine.tiempo_penalizacion_total:.1f} segundos de riesgo altísimo. Score: {engine.score_riesgo} pts.")
        
        print("  [INFO] Contactando a Gemma (Ollama) para redactar el reporte...")
        try:
            response = requests.post(OLLAMA_URL, json={"model": "gemma:2b", "prompt": prompt, "stream": False}, timeout=5)
            if response.status_code == 200:
                return response.json().get('response', '')
            return f"[Error LLM: {response.status_code}]"
        except Exception:
            return "[No se detectó servidor de Ollama para el LLM. Reporte en texto omitido.]"

# ==============================================================================
# PIPELINE VISUAL DUAL (POSE MATEMÁTICO -> CLASIFICADOR)
# ==============================================================================
class PoseYoloPipeline:
    def __init__(self):
        print("[INFO] Cargando YOLO Nivel 1: Detección de Pose (Cuerpo y Nodos Faciales)...")
        # El modelo pose detecta a la persona Y dibuja su esqueleto al mismo tiempo
        self.yolo_pose = YOLO("yolov8n-pose.pt")
        
        print("[INFO] Cargando YOLO Nivel 2: Clasificación Ocular...")
        self.modelo_ojos = "yolov8_entrenado_ojos.pt"
        if os.path.exists(self.modelo_ojos):
            self.yolo_eyes = YOLO(self.modelo_ojos)
        else:
            print(f"[ALERTA] Falta el modelo fino de ojos ('{self.modelo_ojos}'). Mock activo.")
            self.yolo_eyes = None

    def detect_eye_state(self, face_crop):
        if self.yolo_eyes is None:
            return "open eyes" 
        
        results = self.yolo_eyes(face_crop, verbose=False)[0]
        
        if hasattr(results, 'probs') and results.probs is not None:
            top1_idx = results.probs.top1
            return self.yolo_eyes.names[top1_idx].lower()
            
        return "open eyes"

# ==============================================================================
# BUCLE BATCH
# ==============================================================================
def main():
    print("=== SISTEMA DE MONITOREO ACTUARIAL (DUAL YOLO POSE CASCADA) ===")
    os.makedirs("clips_entrada", exist_ok=True)
    os.makedirs("clips_preprocesados", exist_ok=True)
    
    engine = ActuarialEngine(CSV_PATH)
    vision = PoseYoloPipeline()
    reporter = LLMReporter()
    
    video_files = glob.glob(os.path.join("clips_entrada", "*.mp4"))
    if not video_files:
        print("\n[INFO] No encontré videos para procesar en 'clips_entrada'.")
        return

    for video_path in video_files:
        base_name = os.path.basename(video_path)
        output_path = os.path.join("clips_preprocesados", f"PREPROCESADO_{base_name}")
        report_path = os.path.join("clips_preprocesados", f"REPORTE_{base_name}.txt")
        
        print(f"\n[TRABAJANDO] Procesando el viaje: {base_name}...")
        engine.reset_score()
        
        cap = cv2.VideoCapture(video_path)
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        if fps == 0: fps = 30
        w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        out = cv2.VideoWriter(output_path, cv2.VideoWriter_fourcc(*'mp4v'), fps, (w, h))
        
        current_state = "open eyes"
        state_start_time = None
        frame_idx = 0

        while True:
            ret, frame = cap.read()
            if not ret: break
            
            frame_idx += 1
            virtual_time = frame_idx / fps 
            
            display_frame = frame.copy() # Lienzo limpio
            detected_state = "open eyes"

            # ==========================================
            # NIVEL 1: DETECTAR CUERPO Y ESQUELETO
            # ==========================================
            results_pose = vision.yolo_pose(frame, verbose=False)[0]
            
            if results_pose.boxes is not None and results_pose.keypoints is not None:
                for box_p, kpts in zip(results_pose.boxes, results_pose.keypoints):
                    if int(box_p.cls[0]) != 0: continue # Solo Personas
                    
                    # Dibujar Caja del Cuerpo (Naranja)
                    px1, py1, px2, py2 = map(int, box_p.xyxy[0])
                    cv2.rectangle(display_frame, (px1, py1), (px2, py2), (0, 165, 255), 2)
                    cv2.putText(display_frame, "Cuerpo", (px1, max(20, py1 - 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 165, 255), 2)
                    
                    # ==========================================
                    # NIVEL 2: CALCULAR ROSTRO USANDO KEYPOINTS
                    # ==========================================
                    # Los primeros 5 keypoints son faciales: [Nariz, OjoIzq, OjoDer, OrejaIzq, OrejaDer]
                    if len(kpts.xy) > 0 and len(kpts.xy[0]) >= 5:
                        face_pts = kpts.xy[0][0:5]
                        
                        valid_x = [int(pt[0].item()) for pt in face_pts if pt[0].item() > 0]
                        valid_y = [int(pt[1].item()) for pt in face_pts if pt[1].item() > 0]
                        
                        if len(valid_x) >= 2 and len(valid_y) >= 2:
                            min_x, max_x = min(valid_x), max(valid_x)
                            min_y, max_y = min(valid_y), max(valid_y)
                            
                            # Expandir márgenes matemáticamente para que encierre toda la cabeza
                            width = max(max_x - min_x, 20)
                            height = max(max_y - min_y, 20)
                            
                            margin_x = int(width * 0.7)
                            margin_y_top = int(height * 1.5) # Frente
                            margin_y_bottom = int(height * 1.5) # Barbilla
                            
                            h_f, w_f, _ = frame.shape
                            abs_fx1 = max(0, min_x - margin_x)
                            abs_fx2 = min(w_f, max_x + margin_x)
                            abs_fy1 = max(0, min_y - margin_y_top)
                            abs_fy2 = min(h_f, max_y + margin_y_bottom)
                            
                            # Dibujar Caja de la Cara (Amarilla)
                            cv2.rectangle(display_frame, (abs_fx1, abs_fy1), (abs_fx2, abs_fy2), (0, 255, 255), 2)
                            
                            face_crop = frame[abs_fy1:abs_fy2, abs_fx1:abs_fx2]
                            
                            if face_crop.size > 0:
                                # ==========================================
                                # NIVEL 3: CLASIFICAR OJOS DENTRO DEL ROSTRO
                                # ==========================================
                                detected_state = vision.detect_eye_state(face_crop)
                                color_est = (0, 255, 0) if detected_state == "open eyes" else (0, 0, 255)
                                cv2.putText(display_frame, detected_state.upper(), (abs_fx1, max(20, abs_fy1 - 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color_est, 2)
                                
                    break # Evaluamos 1 solo conductor por frame
            
            # ------------------------------------------
            # Lógica Temporal Actuarial
            # ------------------------------------------
            if detected_state in ["close eyes", "tura"]:
                if state_start_time is None:
                    state_start_time = virtual_time
                current_state = detected_state
            else:
                if state_start_time is not None:
                    duration = virtual_time - state_start_time
                    engine.penalize(duration, current_state)
                    state_start_time = None
                current_state = "open eyes"

            ongoing_duration = (virtual_time - state_start_time) if state_start_time else 0.0

            # ------------------------------------------
            # HUD Superior
            # ------------------------------------------
            cv2.rectangle(display_frame, (10, 10), (450, 130), (0, 0, 0), -1)
            hud_color = (0, 255, 0) if current_state == "open eyes" else (0, 0, 255)
            
            cv2.putText(display_frame, f"ESTADO: {current_state.upper()}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, hud_color, 2)
            cv2.putText(display_frame, f"Infraccion actual: {ongoing_duration:.1f}s", (20, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 1)
            cv2.putText(display_frame, f"Score Riesgo Total: {engine.score_riesgo}", (20, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,165,255), 2)
            
            out.write(display_frame)

        total_viaje_duration = frame_idx / fps
        cap.release()
        out.release()
        
        narrativa = reporter.generate_report(engine, total_viaje_duration)
        prima = engine.finalize_premium()
        
        with open(report_path, "w", encoding="utf-8") as f:
            f.write(f"REPORTE ACTUARIAL - VIAJE: {base_name}\n")
            f.write("="*50 + "\n")
            f.write(f"Narrativa Gemma: {narrativa}\n\n")
            f.write(f"[RESUMEN MATEMÁTICO]\n")
            f.write(f"- Duración total viaje: {total_viaje_duration:.1f} seg\n")
            f.write(f"- Segundos excedentes penalizados: {engine.tiempo_penalizacion_total:.1f} seg\n")
            f.write(f"- Numero de infracciones: {engine.eventos}\n")
            f.write(f"- Score de Riesgo Final: {engine.score_riesgo} puntos\n")
            f.write(f"- Prima Base: $50.00 USD\n")
            f.write(f"- PRIMA MENSUAL AJUSTADA: ${prima:.2f} USD\n\n")
            f.write("Log de Infracciones:\n")
            for log in engine.event_log:
                f.write(log + "\n")
                
        print(f"  [EXITO] Video guardado en 'clips_preprocesados/'")

    print("\n=== ¡Procesamiento Terminado! ===")

if __name__ == "__main__":
    main()