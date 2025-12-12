import os
import torch
import numpy as np
import open3d as o3d 
import getpass 
from PIL import Image
from transformers import DPTImageProcessor, DPTForDepthEstimation, DepthProImageProcessorFast, DepthProForDepthEstimation
from accelerate import Accelerator
from ultralytics import YOLO 
from multiprocessing import Process 
import matplotlib.pyplot as plt
import sys
import warnings

warnings.filterwarnings("ignore")

# ==========================================
# 1. Configuration (설정)
# ==========================================
class CFG:
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ACCELERATOR_DEVICE = Accelerator().device 

    # [모델 설정]
    DPT_LARGE_MODEL = "Intel/dpt-large" 
    DEPTH_PRO_MODEL = "apple/DepthPro-hf" 
    YOLO_MODEL_NAME = "yolov8n.pt" 
    CONFIDENCE_THRESHOLD = 0.5 
    
    # [파일 경로 설정]
    USER_NAME = getpass.getuser()
    BASE_PATH = os.path.join("C:\\Users", USER_NAME, "Desktop") 
    
    IMAGE_PATH_ROOMM = os.path.join(BASE_PATH, "roomm.png") # DPT-Large용
    IMAGE_PATH_ROM = os.path.join(BASE_PATH, "rom.jpg")     # DepthPro용

    # [3D 박스 크기 및 변환 설정]
    CAR_DIMENSIONS = {'length': 4.5, 'width': 1.8, 'height': 1.5}
    FOCAL_LENGTH_PIX = 887.67 
    DEPTH_SCALE = 1.0     
    TARGET_CLASSES_IDS = [2, 7] # car, truck만 탐지 (YOLO)

# --- 2. 모델 로드 및 유효성 검사 (생략) ---
if not os.path.exists(CFG.IMAGE_PATH_ROOMM):
    print(f"❌ 오류: '{CFG.IMAGE_PATH_ROOMM}' 파일을 찾을 수 없습니다. 경로를 확인해주세요.")
    # sys.exit(1) # 오류 시에도 실행은 계속 진행

# 이미지 로드 함수 (공통)
def load_image(image_path):
    try:
        return Image.open(image_path).convert("RGB")
    except Exception as e:
        print(f"❌ 이미지 로드 실패: {e}")
        return None

# --- 3. 3D 포인트 클라우드 생성 공통 로직 (이전과 동일) ---
def create_point_cloud(depth_map, color_image_pil, focal_length):
    height, width = color_image_pil.size
    depth_o3d = o3d.geometry.Image(depth_map.astype(np.float32))
    color_o3d = o3d.geometry.Image(np.asarray(color_image_pil, dtype=np.uint8))

    intrinsic = o3d.camera.PinholeCameraIntrinsic(
        width, height, focal_length, focal_length, width / 2, height / 2
    )
    
    rgbd_image = o3d.geometry.RGBDImage.create_from_color_and_depth(
        color_o3d, depth_o3d, convert_rgb_to_intensity=False, depth_scale=CFG.DEPTH_SCALE, depth_trunc=20.0
    )
    scene_pcd = o3d.geometry.PointCloud.create_from_rgbd_image(rgbd_image, intrinsic)
    
    scene_pcd.transform(np.array([[1, 0, 0, 0], [0, -1, 0, 0], [0, 0, -1, 0], [0, 0, 0, 1]])) 
    points = np.asarray(scene_pcd.points)
    points[:, 2] = -points[:, 2] 
    scene_pcd.points = o3d.utility.Vector3dVector(points)
    
    return scene_pcd, intrinsic.intrinsic_matrix


# --------------------------------------------------------------------------
# --- 4. 시각화 로직 1 (P1): DPT-Large (순수 PCD 시각화) ---
# --------------------------------------------------------------------------
def visualize_dpt_large_pcd_only():
    print(f"\n[P1] DPT-Large / 순수 포인트 클라우드 시작: {CFG.IMAGE_PATH_ROOMM}")
    try:
        device = CFG.DEVICE
        
        # 4-A. 깊이 맵 생성 (DPT-Large 로직)
        processor = DPTImageProcessor.from_pretrained(CFG.DPT_LARGE_MODEL)
        model = DPTForDepthEstimation.from_pretrained(CFG.DPT_LARGE_MODEL).to(device)
        
        image_pil = load_image(CFG.IMAGE_PATH_ROOMM)
        if image_pil is None: return

        inputs = processor(images=image_pil, return_tensors="pt").to(device)
        with torch.no_grad():
            outputs = model(**inputs)
            predicted_depth = outputs.predicted_depth

        prediction = torch.nn.functional.interpolate(predicted_depth.unsqueeze(1), size=image_pil.size[::-1], mode="bicubic", align_corners=False).squeeze()
        depth_map = prediction.cpu().numpy()
        
        depth_map = np.max(depth_map) - depth_map
        depth_map = depth_map / np.max(depth_map) * 5.0 # 최대 깊이를 5m로 가정
        
        # 4-B. 3D 포인트 클라우드 생성
        pcd, _ = create_point_cloud(depth_map, image_pil, image_pil.size[0] * 1.0) # Focal Length 가정 (width * 1.0)
        
        # 🌟 메쉬 생성 로직 제거, 순수 포인트 클라우드만 시각화
        print("✅ [P1] DPT-Large 포인트 클라우드 생성 완료.")
        o3d.visualization.draw_geometries([pcd], window_name="1. DPT-Large Full Point Cloud Only")
        
    except Exception as e:
        print(f"❌ [P1] DPT-Large 시각화 실패: {e}")

# --------------------------------------------------------------------------
# --- 5. 시각화 로직 2 (P2): DPT-Large + YOLO (roomm.png) ---
# --------------------------------------------------------------------------
def visualize_dpt_yolo_projection():
    print(f"\n[P2] DPT-Large + YOLO 투영 시작: {CFG.IMAGE_PATH_ROOMM}")
    try:
        device = CFG.DEVICE
        
        # 5-A. DPT 모델 및 깊이 맵 생성
        processor = DPTImageProcessor.from_pretrained(CFG.DPT_LARGE_MODEL)
        model = DPTForDepthEstimation.from_pretrained(CFG.DPT_LARGE_MODEL).to(device)
        
        image_pil = load_image(CFG.IMAGE_PATH_ROOMM)
        if image_pil is None: return

        inputs = processor(images=image_pil, return_tensors="pt").to(device)
        with torch.no_grad():
            outputs = model(**inputs)
            predicted_depth = outputs.predicted_depth

        prediction = torch.nn.functional.interpolate(predicted_depth.unsqueeze(1), size=image_pil.size[::-1], mode="bicubic", align_corners=False).squeeze()
        depth_map = prediction.cpu().numpy()
        
        depth_map = np.max(depth_map) - depth_map
        depth_map = depth_map / np.max(depth_map) * 15.0 # 최대 깊이를 15m로 가정
        
        # 5-B. 3D 포인트 클라우드 및 내부 파라미터 생성
        scene_pcd, M = create_point_cloud(depth_map, image_pil, image_pil.size[0] * 1.5)
        fx_orig, fy_orig, cx_orig, cy_orig = M[0, 0], M[1, 1], M[0, 2], M[1, 2]
        height, width = image_pil.size

        # 5-C. YOLO 인식 및 3D 박스 투영
        yolo_model = YOLO(CFG.YOLO_MODEL_NAME)
        results = yolo_model(image_pil, conf=CFG.CONFIDENCE_THRESHOLD, classes=CFG.TARGET_CLASSES_IDS, verbose=False) 
        
        geometries = [scene_pcd]
        
        for r in results:
            for box in r.boxes:
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
                class_name = yolo_model.names[int(box.cls[0].cpu().item())]

                if class_name in ['car', 'truck', 'bus']:
                    DIMENSIONS = CFG.CAR_DIMENSIONS 
                else: continue
                    
                cx_pix = int((x1 + x2) / 2)
                cy_pix = int((y1 + y2) / 2)
                
                if cy_pix >= height or cx_pix >= width: continue 
                z_depth = depth_map[cy_pix, cx_pix]
                
                if z_depth > 0.5:
                    x_3d = z_depth * (cx_pix - cx_orig) / fx_orig
                    y_3d = z_depth * (cy_pix - cy_orig) / fy_orig
                    center_3d_final = np.array([x_3d, -y_3d, z_depth]) 
                    extent = np.array([DIMENSIONS['width'], DIMENSIONS['height'], DIMENSIONS['length']])
                    
                    bbox_3d_obb = o3d.geometry.OrientedBoundingBox(center_3d_final, R=np.identity(3), extent=extent)
                    bbox_lines = o3d.geometry.LineSet.create_from_oriented_bounding_box(bbox_3d_obb)
                    bbox_lines.paint_uniform_color([1.0, 0.0, 0.0])
                    geometries.append(bbox_lines)
                    
        print("✅ [P2] DPT-YOLO 투영 완료.")
        o3d.visualization.draw_geometries(geometries, window_name="2. DPT-Large + YOLO Projection (LineSet)", zoom=0.5)

    except Exception as e:
        print(f"❌ [P2] DPT-YOLO 시각화 실패: {e}")


# --------------------------------------------------------------------------
# --- 6. 시각화 로직 3 (P3): DepthPro (rom.jpg) ---
# --------------------------------------------------------------------------
def visualize_depth_pro_pcd_only():
    print(f"\n[P3] DepthPro 포인트 클라우드 시작: {CFG.IMAGE_PATH_ROM}")
    try:
        device = CFG.ACCELERATOR_DEVICE
        
        # 6-A. 모델 로드 (Depth Pro)
        dp_processor = DepthProImageProcessorFast.from_pretrained(CFG.DEPTH_PRO_MODEL)
        dp_model = DepthProForDepthEstimation.from_pretrained(CFG.DEPTH_PRO_MODEL).to(device)
        dp_model.eval()
        
        image_pil = load_image(CFG.IMAGE_PATH_ROM)
        if image_pil is None: return

        # 6-B. 깊이 맵 생성
        inputs = dp_processor(images=image_pil, return_tensors="pt").to(device)
        with torch.no_grad():
            outputs = dp_model(**inputs)
        post_processed_output = dp_processor.post_process_depth_estimation(outputs, target_sizes=[image_pil.size[::-1]])
        depth_map = post_processed_output[0]["predicted_depth"].squeeze().cpu().numpy()
        
        # 6-C. 3D 포인트 클라우드 생성
        scene_pcd, _ = create_point_cloud(depth_map, image_pil, CFG.FOCAL_LENGTH_PIX)
        
        print("✅ [P3] DepthPro 포인트 클라우드 생성 완료.")
        o3d.visualization.draw_geometries([scene_pcd], window_name="3. DepthPro Full Point Cloud Only", zoom=0.5)

    except Exception as e:
        print(f"❌ [P3] DepthPro 시각화 실패: {e}")


if __name__ == "__main__":
    
    # 🌟🌟🌟 세 가지 시각화 함수를 사용자 요청 순서대로 별도의 프로세스로 실행 🌟🌟🌟
    
    print("--- 3가지 3D 시각화 파이프라인 동시 실행 시작 ---")
    
    # 1. DPT-Large (순수 포인트 클라우드)
    p1 = Process(target=visualize_dpt_large_pcd_only)
    
    # 2. DPT-Large + YOLO (3D 박스 투영)
    p2 = Process(target=visualize_dpt_yolo_projection)
    
    # 3. DepthPro (전체 포인트 클라우드만)
    p3 = Process(target=visualize_depth_pro_pcd_only)

    # 프로세스 시작
    p1.start()
    p2.start()
    p3.start()
    
    # 모든 프로세스가 종료될 때까지 대기
    p1.join()
    p2.join()
    p3.join()

    print("\n--- 모든 3D 뷰어 프로세스 종료 ---")