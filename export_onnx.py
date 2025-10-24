from mmdeploy.apis import torch2onnx
from mmdeploy.backend.sdk.export_info import export2SDK
import torch
from mmengine.logging.history_buffer import HistoryBuffer
import os

# Configuration globale pour le chargement des checkpoints
torch.serialization.add_safe_globals([HistoryBuffer])

# Correction pour torch.load
original_load = torch.load
def patched_load(*args, **kwargs):
    if 'weights_only' not in kwargs:
        kwargs['weights_only'] = False
    return original_load(*args, **kwargs)
torch.load = patched_load

# Paramètres de base
img = 'demo.jpg'
work_dir = '/home/ahmed/Documents/detect_huamns_test/'
save_file = 'rtmdet_l.onnx'
deploy_cfg = 'mmdeploy/configs/mmdet/detection/detection_onnxruntime_dynamic.py'
model_cfg = 'mmdetection/configs/rtmdet/rtmdet_l_8xb32-300e_coco.py'
model_checkpoint = 'checkpoints/rtmdet_l_8xb32-300e_coco_20220719_112030-5a0be7c4.pth'
device = 'cuda:0' if torch.cuda.is_available() else 'cpu'

try:
    # Exportation ONNX - UNIQUEMENT les paramètres supportés
    torch2onnx(
        img=img,
        work_dir=work_dir,
        save_file=save_file,
        deploy_cfg=deploy_cfg,
        model_cfg=model_cfg,
        model_checkpoint=model_checkpoint,
        device=device
    )

    # Vérification du fichier généré
    onnx_path = os.path.join(work_dir, save_file)
    if os.path.exists(onnx_path):
        file_size = os.path.getsize(onnx_path) / (1024 * 1024)
        print(f"Modèle ONNX créé: {save_file} ({file_size:.2f} MB)")
    else:
        print("Fichier ONNX non trouvé après exportation")

    # Export SDK
    export2SDK(
        deploy_cfg=deploy_cfg,
        model_cfg=model_cfg,
        work_dir=work_dir,
        pth=model_checkpoint,
        device=device,
    )

except Exception as e:
    print(f"Erreur: {str(e)}")

# Fonction de test rapide du modèle ONNX
def test_onnx_model(onnx_path):
    """Test rapide de validation du modèle ONNX"""
    try:
        import onnx
        model = onnx.load(onnx_path)
        onnx.checker.check_model(model)
        return True
    except Exception as e:
        print(f"Erreur de validation: {e}")
        return False

# Test du modèle si l'exportation a réussi
final_path = os.path.join(work_dir, save_file)
if os.path.exists(final_path):
    test_onnx_model(final_path)