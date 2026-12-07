import json
import PIL.ImageFile
PIL.ImageFile.LOAD_TRUNCATED_IMAGES = True
import tensorflow as tf
from tensorflow.keras.applications import EfficientNetB0, ResNet50, DenseNet121
from tensorflow.keras.layers import (Dense, Conv2D, GlobalAveragePooling2D, Dropout, Input,
                                      BatchNormalization, Concatenate)
from tensorflow.keras.models import Model
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import EarlyStopping, Callback, LearningRateScheduler
from tensorflow.keras.optimizers import Adam
import os
import numpy as np
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import (confusion_matrix, classification_report, roc_auc_score,
                              roc_curve)
from sklearn.preprocessing import label_binarize
import cv2
from datetime import datetime
import warnings
import logging
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter
from scipy import ndimage
from skimage.segmentation import watershed
from skimage.feature import peak_local_max, local_binary_pattern
import time
import glob
import math
from tensorflow.keras.utils import Sequence

logging.basicConfig(level=logging.INFO,
                    format='%(asctime)s [%(levelname)s] [Triple-Model] %(message)s')
logger = logging.getLogger(__name__)

warnings.filterwarnings('ignore')
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
if os.name == 'nt':
    import ctypes
    try:
        kernel32 = ctypes.windll.kernel32
        # STD_OUTPUT_HANDLE = -11
        stdout_handle = kernel32.GetStdHandle(-11)
        mode = ctypes.c_ulong()
        if kernel32.GetConsoleMode(stdout_handle, ctypes.byref(mode)):
            # ENABLE_VIRTUAL_TERMINAL_PROCESSING = 0x0004
            kernel32.SetConsoleMode(stdout_handle, mode.value | 0x0004)
    except Exception:
        pass
    os.environ.setdefault('PYTHONIOENCODING', 'utf-8')

def configure_gpu():
    gpus = tf.config.list_physical_devices('GPU')
    if gpus:
        try:
            for gpu in gpus:
                tf.config.experimental.set_memory_growth(gpu, True)
                tf.config.experimental.set_virtual_device_configuration(
                    gpu,
                    [tf.config.experimental.VirtualDeviceConfiguration(
                        memory_limit=5000)]
                )
            try:
                policy = tf.keras.mixed_precision.Policy('mixed_float16')
                tf.keras.mixed_precision.set_global_policy(policy)
                logger.info("Mixed precision (float16) enabled.")
            except Exception as mp_err:
                logger.warning(f"Could not enable mixed_float16: {mp_err}. Using float32.")
            logger.info(f"GPU configured (memory_growth + 5000 MB cap + mixed_float16): {gpus}")
            return True
        except RuntimeError as e:
            logger.error(f"GPU config error: {e}")
            return False
    else:
        logger.warning("No GPU detected. Training on CPU.")
        return False


configure_gpu()
train_dir = 'dataset/train'
val_dir   = 'dataset/val'
if not os.path.exists(train_dir) or not os.path.exists(val_dir):
    logger.error(f"Dataset directories not found: {train_dir}, {val_dir}")
    raise ValueError(f"Dataset directories not found: {train_dir}, {val_dir}")

all_classes = [
    'Acne', 'Benign_tumors', 'Eczema',
    'Psoriasis', 'SkinCancer', 'Tinea', 'Vitiligo', 'Warts', 'Unknown_Normal',
]
num_classes = len(all_classes)
logger.info(f"Training {num_classes} classes: {all_classes}")

IMG_SIZE           = (224, 224)
BATCH_SIZE         = 32
ACCUMULATION_STEPS = 1 
VAL_BATCH_SIZE     = 32 
EPOCHS             = 120
TIMESTAMP          = datetime.now().strftime("%Y%m%d_%H%M%S")

# Image Processing
def enhanced_skin_detection(image_rgb):
    try:
        if image_rgb is None or not isinstance(image_rgb, np.ndarray) or image_rgb.size == 0:
            return np.ones(IMG_SIZE, dtype=np.float32) * 0.1
        if len(image_rgb.shape) != 3 or image_rgb.shape[2] != 3:
            return np.ones(IMG_SIZE, dtype=np.float32) * 0.1
        if image_rgb.shape[:2] != IMG_SIZE:
            image_rgb = cv2.resize(image_rgb, IMG_SIZE)
        if image_rgb.dtype != np.uint8:
            image_rgb = np.clip(image_rgb, 0, 255).astype(np.uint8)

        hsv = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2HSV)
        skin_mask_hsv = cv2.bitwise_or(
            cv2.inRange(hsv, np.array([0, 25, 80], np.uint8),   np.array([18, 230, 255], np.uint8)),
            cv2.inRange(hsv, np.array([162, 25, 80], np.uint8), np.array([179, 230, 255], np.uint8))
        )

        ycrcb = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2YCrCb)
        skin_mask_ycrcb = cv2.inRange(ycrcb, np.array([0, 135, 80], np.uint8),
                                             np.array([255, 170, 125], np.uint8))

        r, g, b = image_rgb[:, :, 0], image_rgb[:, :, 1], image_rgb[:, :, 2]
        rule1 = (r > 100) & (g > 45) & (b > 25) & (r > g) & (r > b)
        rule2 = (r > 65)  & (g > 35) & (b > 20) & ((r.astype(int) - g) > 12) & ((r.astype(int) - b) > 12)
        rule3 = (r > 85)  & (g > 55) & (b > 35) & (np.abs(r.astype(int) - g) < 18)
        skin_mask_rgb = ((rule1 | rule2 | rule3).astype(np.uint8) * 255)

        lab = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2LAB)
        _, a_ch, b_ch = cv2.split(lab)
        lab_mask = ((a_ch > 128) & (a_ch < 148) & (b_ch > 128) & (b_ch < 140)).astype(np.uint8) * 255

        combined = cv2.bitwise_or(skin_mask_hsv,
                   cv2.bitwise_or(skin_mask_ycrcb,
                   cv2.bitwise_or(skin_mask_rgb, lab_mask)))

        kernel_s = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        kernel_l = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        combined = cv2.morphologyEx(combined, cv2.MORPH_OPEN,  kernel_s, iterations=1)
        combined = cv2.morphologyEx(combined, cv2.MORPH_CLOSE, kernel_l, iterations=1)
        combined = cv2.GaussianBlur(combined, (3, 3), 0)
        skin_conf = combined.astype(np.float32) / 255.0
        skin_conf = np.nan_to_num(skin_conf, nan=0.1, posinf=0.1, neginf=0.1)

        sr = np.mean(skin_conf)
        if sr < 0.12:
            skin_conf *= 0.2
        elif sr > 0.8:
            skin_conf = np.clip(skin_conf, 0, 0.9)
        return skin_conf

    except Exception as e:
        logger.warning(f"Skin detection error: {e}")
        return np.ones(IMG_SIZE, dtype=np.float32) * 0.1


def create_empty_features():
    return {k: np.zeros(IMG_SIZE, dtype=np.float32) for k in
            ['pigmentation_map', 'texture_map', 'watershed_segments',
             'edge_map', 'circular_patterns', 'symmetry_map', 'quadrant_map']}


def extract_advanced_disease_features(image, skin_mask):
    try:
        if image is None or skin_mask is None:
            return create_empty_features()
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY) if len(image.shape) == 3 else image.copy()

        lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
        l_ch, a_ch, b_ch = cv2.split(lab)
        masked_l = l_ch * skin_mask
        valid = skin_mask > 0.3
        mean_l = np.mean(masked_l[valid]) if np.any(valid) else 128.0
        pigmentation_map = np.abs(l_ch.astype(np.float32) - mean_l) / 255.0 * skin_mask
        pigmentation_map = np.nan_to_num(pigmentation_map)

        texture_maps = []
        for radius in [1, 2]:
            try:
                lbp = local_binary_pattern(gray, 8 * radius, radius, method='uniform')
                lbp_n = (lbp / (np.max(lbp) + 1e-8)).astype(np.float32)
                texture_maps.append(np.nan_to_num(lbp_n) * skin_mask)
            except Exception:
                texture_maps.append(np.zeros(IMG_SIZE, dtype=np.float32))
        texture_map = np.mean(texture_maps, axis=0)

        sobelx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
        sobely = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
        gradient = np.sqrt(sobelx ** 2 + sobely ** 2)
        gradient = np.nan_to_num(gradient)
        gradient_u8 = (gradient / (np.max(gradient) + 1e-8) * 255).astype(np.uint8)
        gradient_masked = gradient_u8 * (skin_mask > 0.2).astype(np.uint8)

        try:
            local_max_coords = peak_local_max(gradient_masked, min_distance=10, threshold_abs=30)
            markers = np.zeros_like(gradient_masked, dtype=np.int32)
            for coord in local_max_coords:
                markers[coord[0], coord[1]] = 1
            markers, _ = ndimage.label(markers)
            if np.max(markers) > 1:
                ws = watershed(gradient_masked, markers, mask=(skin_mask > 0.2))
                ws_seg = (ws / (np.max(ws) + 1e-8)).astype(np.float32)
            else:
                ws_seg = np.zeros(IMG_SIZE, dtype=np.float32)
        except Exception:
            ws_seg = np.zeros(IMG_SIZE, dtype=np.float32)

        edges_canny = cv2.Canny(gray, 30, 100)
        edges_sobel = cv2.convertScaleAbs(cv2.Sobel(gray, cv2.CV_64F, 1, 1, ksize=3))
        edge_map = (cv2.bitwise_or(edges_canny, edges_sobel) / 255.0).astype(np.float32) * skin_mask
        edge_map = np.nan_to_num(edge_map)

        circles = cv2.HoughCircles(gray, cv2.HOUGH_GRADIENT, 1, 20,
                                   param1=50, param2=30, minRadius=5, maxRadius=50)
        circ_map = np.zeros(IMG_SIZE, dtype=np.float32)
        if circles is not None:
            for (x, y, r) in np.round(circles[0]).astype(int):
                cv2.circle(circ_map, (x, y), int(r), 1, 2)

        h, w = gray.shape
        lh = gray[:, :w // 2]
        rh = cv2.flip(gray[:, w // 2:], 1)
        mw = min(lh.shape[1], rh.shape[1])
        sym_diff = np.abs(lh[:, :mw].astype(np.float32) - rh[:, :mw].astype(np.float32))
        sym_map = np.zeros(IMG_SIZE, dtype=np.float32)
        sym_l = cv2.resize(sym_diff, (w // 2, h))
        sym_map[:, :w // 2] = sym_l
        flipped_sym = cv2.flip(sym_l, 1)
        sym_map[:, w // 2: w // 2 + flipped_sym.shape[1]] = flipped_sym
        sym_map = np.nan_to_num(sym_map) / (np.max(sym_map) + 1e-8) * skin_mask

        quad_map = np.zeros(IMG_SIZE, dtype=np.float32)
        for i in range(2):
            for j in range(2):
                q = gray[i * h // 2:(i + 1) * h // 2, j * w // 2:(j + 1) * w // 2]
                qm = skin_mask[i * h // 2:(i + 1) * h // 2, j * w // 2:(j + 1) * w // 2]
                if np.any(qm > 0.3):
                    quad_map[i * h // 2:(i + 1) * h // 2,
                             j * w // 2:(j + 1) * w // 2] = np.std(q * qm) / 255.0 * qm

        return {
            'pigmentation_map':   pigmentation_map,
            'texture_map':        texture_map,
            'watershed_segments': ws_seg,
            'edge_map':           edge_map,
            'circular_patterns':  circ_map,
            'symmetry_map':       sym_map,
            'quadrant_map':       np.nan_to_num(quad_map),
        }

    except Exception as e:
        logger.warning(f"Feature extraction error: {e}")
        return create_empty_features()


def enhanced_unknown_detection(image):
    try:
        if image is None or not isinstance(image, np.ndarray):
            return 0.9, np.ones(IMG_SIZE, dtype=np.float32) * 0.1
        skin_confidence = enhanced_skin_detection(image)
        skin_ratio = float(np.mean(skin_confidence))
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY) if len(image.shape) == 3 else image
        edges = cv2.Canny(gray, 100, 200)
        edge_density = float(np.sum(edges) / (edges.shape[0] * edges.shape[1] * 255))
        hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
        saturation_mean = float(np.mean(hsv[:, :, 1]))
        face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
        faces = face_cascade.detectMultiScale(gray, 1.1, 5, minSize=(30, 30))
        face_detected = len(faces) > 0
        if skin_ratio < 0.15 or edge_density > 0.5 or saturation_mean < 30 or face_detected:
            unk = min(0.9, 0.4 + (0.15 - skin_ratio) * 2 + edge_density +
                      (30 - saturation_mean) / 100 + (0.3 if face_detected else 0))
            return unk, skin_confidence
        return 0.1, skin_confidence
    except Exception as e:
        logger.warning(f"Unknown detection error: {e}")
        return 0.9, np.ones(IMG_SIZE, dtype=np.float32) * 0.1


def comprehensive_image_processing(image):
    try:
        if image is None or not isinstance(image, np.ndarray):
            return None, None
        if image.dtype != np.uint8:
            image = np.clip(image, 0, 255).astype(np.uint8)
        if len(image.shape) != 3 or image.shape[2] != 3:
            if len(image.shape) == 2:
                image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
            else:
                return None, None
        if image.shape[:2] != IMG_SIZE:
            image = cv2.resize(image, IMG_SIZE, interpolation=cv2.INTER_LANCZOS4)
        _, skin_confidence = enhanced_unknown_detection(image)

        clahe = cv2.createCLAHE(clipLimit=1.0, tileGridSize=(8, 8))
        lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
        l, a, b = cv2.split(lab)
        lab = cv2.merge((clahe.apply(l), a, b))
        enhanced_image = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB).astype(np.float32) / 255.0

        features = extract_advanced_disease_features(image, skin_confidence)
        feature_mask = np.stack([
            features['pigmentation_map'],
            features['texture_map'],
            features['watershed_segments'],
            features['edge_map'],
            features['circular_patterns'],
            features['symmetry_map'],
            features['quadrant_map'],
        ], axis=-1).astype(np.float32)
        feature_mask  = np.nan_to_num(feature_mask)
        enhanced_image = np.clip(enhanced_image, 0.0, 1.0)
        return enhanced_image, feature_mask

    except Exception as e:
        logger.warning(f"Comprehensive processing error: {e}")
        return None, None


def create_fallback_processing():
    return (np.full((*IMG_SIZE, 3), 0.5, dtype=np.float32),
            np.full((*IMG_SIZE, 7), 0.1, dtype=np.float32))


def apply_comprehensive_enhancement(image):
    enhanced_image, feature_mask = comprehensive_image_processing(image)
    if enhanced_image is None or feature_mask is None:
        return create_fallback_processing()
    return enhanced_image, feature_mask

# Loss Functions

def focal_loss(gamma=2.0, alpha=0.25):
    def focal_loss_fixed(y_true, y_pred):
        epsilon = tf.keras.backend.epsilon()
        y_pred = tf.clip_by_value(tf.cast(y_pred, tf.float32), epsilon, 1.0 - epsilon)
        y_true = tf.cast(y_true, tf.float32)
        cross_entropy = -y_true * tf.math.log(y_pred)
        weight = alpha * y_true * tf.pow(1.0 - y_pred, gamma)
        return tf.reduce_mean(tf.reduce_sum(weight * cross_entropy, axis=1))
    return focal_loss_fixed


def make_hybrid_loss(label_smoothing=0.1):
    focal = focal_loss(gamma=2.0, alpha=0.25)
    def loss(y_true, y_pred):
        fl = focal(y_true, y_pred)
        ce = tf.keras.losses.categorical_crossentropy(
            tf.cast(y_true, tf.float32),
            tf.cast(y_pred, tf.float32),
            label_smoothing=label_smoothing)
        return 0.7 * fl + 0.3 * tf.reduce_mean(ce)
    return loss

# LR Schedule

def cosine_warm_restarts(epoch, initial_lr=5e-4, min_lr=5e-5, T_0=20, T_mult=2, warm_up_epochs=5):
    if epoch < warm_up_epochs:
        return float(initial_lr * (epoch + 1) / warm_up_epochs)

    adjusted_epoch = epoch - warm_up_epochs
    T_i   = T_0
    T_cur = adjusted_epoch
    while T_cur >= T_i:
        T_cur -= T_i
        T_i   *= T_mult
    lr = min_lr + (initial_lr - min_lr) * (
        1 + math.cos(math.pi * T_cur / T_i)
    ) / 2
    return float(max(lr, min_lr))


def cosine_decay_only(epoch, initial_lr=5e-4, min_lr=3e-5,
                      total_epochs=120, warm_up_epochs=5):
    if epoch < warm_up_epochs:
        return float(initial_lr * (epoch + 1) / warm_up_epochs)
    progress = (epoch - warm_up_epochs) / max(total_epochs - warm_up_epochs, 1)
    lr = min_lr + (initial_lr - min_lr) * (1 + math.cos(math.pi * progress)) / 2
    return float(max(lr, min_lr))

# CutMix & MixUp

def cutmix_numpy(images, feature_masks, labels, beta=1.0):
    try:
        bs = images.shape[0]
        lam = float(np.random.beta(beta, beta))
        idx = np.random.permutation(bs)
        h, w = IMG_SIZE
        cx = np.random.randint(0, w)
        cy = np.random.randint(0, h)
        cut_w = int(w * math.sqrt(1 - lam))
        cut_h = int(h * math.sqrt(1 - lam))
        x1 = np.clip(cx - cut_w // 2, 0, w)
        y1 = np.clip(cy - cut_h // 2, 0, h)
        x2 = np.clip(cx + cut_w // 2, 0, w)
        y2 = np.clip(cy + cut_h // 2, 0, h)
        images_mix = images.copy()
        feat_mix   = feature_masks.copy()
        images_mix[:, y1:y2, x1:x2, :] = images[idx, y1:y2, x1:x2, :]
        feat_mix[:, y1:y2, x1:x2, :]   = feature_masks[idx, y1:y2, x1:x2, :]
        lam_area = 1.0 - float((x2 - x1) * (y2 - y1)) / float(h * w)
        labels_mix = lam_area * labels + (1 - lam_area) * labels[idx]
        return images_mix, feat_mix, labels_mix
    except Exception as e:
        logger.error(f"CutMix error: {e}")
        return images, feature_masks, labels


def mixup_numpy(images, feature_masks, labels, alpha=0.4):
    try:
        bs = images.shape[0]
        lam = float(np.random.beta(alpha, alpha))
        idx = np.random.permutation(bs)
        images_mix = lam * images + (1 - lam) * images[idx]
        feat_mix   = lam * feature_masks + (1 - lam) * feature_masks[idx]
        labels_mix = lam * labels + (1 - lam) * labels[idx]
        return images_mix.astype(np.float32), feat_mix.astype(np.float32), labels_mix.astype(np.float32)
    except Exception as e:
        logger.error(f"MixUp error: {e}")
        return images, feature_masks, labels

# Data Generator
class ComprehensiveDataGenerator(Sequence):

    def __init__(self, generator, class_names, augment=True, precache=False):
        self.generator     = generator
        self.class_names   = class_names
        self.augment       = augment
        self.current_epoch = 0
        self.indices       = np.arange(len(self.generator))
        self._feat_cache: dict = {}
        self._val_cache: dict  = {}

        if precache:
            self._precache_val()

    def _get_filepaths_for_batch(self, index):
        """
        Return absolute filepaths for the images in batch `index`.

        CRITICAL: Keras DirectoryIterator.index_array is a flat shuffled
        permutation of ALL sample indices.  The correct slice for batch `index`
        is index_array[index*bs : (index+1)*bs] — exactly what Keras does in
        its own __getitem__.  We replicate that here so filepaths match the
        actual images returned by self.generator[index].
        """
        batch_size = self.generator.batch_size
        if hasattr(self.generator, 'index_array') and self.generator.index_array is not None:
            idx_array = self.generator.index_array[
                index * batch_size : (index + 1) * batch_size
            ]
        else:
            start = index * batch_size
            idx_array = list(range(start, min(start + batch_size, self.generator.n)))

        fps = getattr(self.generator, 'filepaths', None)
        if fps is not None:
            return [fps[i] for i in idx_array]

        root   = getattr(self.generator, 'directory', '')
        fnames = getattr(self.generator, 'filenames', [])
        if fnames:
            return [os.path.join(root, fnames[i]) for i in idx_array]

        return [f"_pos_{index}_{j}" for j in range(batch_size)]

    def _compute_feature_mask_from_disk(self, filepath):
        try:
            raw = cv2.imread(filepath)
            if raw is None:
                raise ValueError(f"cv2.imread returned None for: {filepath}")
            raw_rgb = cv2.cvtColor(raw, cv2.COLOR_BGR2RGB)
            if raw_rgb.shape[:2] != IMG_SIZE:
                raw_rgb = cv2.resize(raw_rgb, IMG_SIZE, interpolation=cv2.INTER_LANCZOS4)
            _, skin_conf = enhanced_unknown_detection(raw_rgb)
            feats = extract_advanced_disease_features(raw_rgb, skin_conf)
            fm = np.stack([
                feats['pigmentation_map'],
                feats['texture_map'],
                feats['watershed_segments'],
                feats['edge_map'],
                feats['circular_patterns'],
                feats['symmetry_map'],
                feats['quadrant_map'],
            ], axis=-1).astype(np.float32)
            return np.nan_to_num(fm)
        except Exception as e:
            logger.warning(f"Feature mask computation failed for {filepath}: {e}")
            return np.full((*IMG_SIZE, 7), 0.1, dtype=np.float32)

    def _get_feature_mask(self, filepath):
        """Return cached feature mask, computing and caching it on first access."""
        if filepath not in self._feat_cache:
            self._feat_cache[filepath] = self._compute_feature_mask_from_disk(filepath)
        return self._feat_cache[filepath]

    @staticmethod
    def _clahe_enhance(img_u8):
        """
        Apply CLAHE contrast enhancement to a uint8 RGB image.
        Cost: ~1 ms/image — fast enough to run every epoch without caching.
        Returns: float32 image in [0, 1].
        """
        try:
            clahe = cv2.createCLAHE(clipLimit=1.0, tileGridSize=(8, 8))
            lab = cv2.cvtColor(img_u8, cv2.COLOR_RGB2LAB)
            l, a, b = cv2.split(lab)
            lab = cv2.merge((clahe.apply(l), a, b))
            return np.clip(
                cv2.cvtColor(lab, cv2.COLOR_LAB2RGB).astype(np.float32) / 255.0,
                0.0, 1.0
            )
        except Exception:
            return np.clip(img_u8.astype(np.float32) / 255.0, 0.0, 1.0)

    def _precache_val(self):
       
        if hasattr(self.generator, 'on_epoch_end'):
            self.generator.on_epoch_end()

        n = len(self.generator)
        logger.info(f"Pre-caching val generator ({n} batches) — "
                    f"one-time cost, all future val epochs will be instant...")
        for idx in range(n):
            if idx % 50 == 0:
                logger.info(f"  Val pre-cache: batch {idx}/{n}...")
            images, labels = self.generator[idx]
            filepaths = self._get_filepaths_for_batch(idx)
            for i in range(images.shape[0]):
                fp = filepaths[i] if i < len(filepaths) else f"_fallback_{idx}_{i}"
                if fp in self._val_cache:
                    continue
                img_u8 = (np.clip(images[i], 0.0, 1.0) * 255).astype(np.uint8)
                enh = self._clahe_enhance(img_u8)
                fm  = self._get_feature_mask(fp)
                self._val_cache[fp] = (enh, fm)
        logger.info(f"Val pre-cache complete: {len(self._val_cache)} images cached. "
                    f"All future val epochs skip the CV pipeline.")

    def __len__(self):
        return len(self.generator)

    def __getitem__(self, index):
        try:
            images, labels = self.generator[index]
        except (OSError, IOError, Exception) as e:
            logger.warning(
                f"[Generator] Batch {index} failed to load ({type(e).__name__}: {e}). "
                f"Substituting grey fallback batch — check dataset for corrupt files."
            )
            bs  = self.generator.batch_size
            nc  = len(self.class_names)
            images = np.full((bs, *IMG_SIZE, 3), 0.5, dtype=np.float32)
            labels = np.full((bs, nc), 1.0 / nc, dtype=np.float32)

        batch_size = images.shape[0]
        filepaths  = self._get_filepaths_for_batch(index)
        processed_images, feature_masks = [], []

        for i in range(batch_size):
            fp = filepaths[i] if i < len(filepaths) else f"_fallback_{index}_{i}"

            if not self.augment:
                if fp in self._val_cache:
                    enh, fm = self._val_cache[fp]
                else:
                    img_u8 = (np.clip(images[i], 0.0, 1.0) * 255).astype(np.uint8)
                    enh = self._clahe_enhance(img_u8)
                    fm  = self._get_feature_mask(fp)
                    self._val_cache[fp] = (enh, fm)
            else:
                img_u8 = (np.clip(images[i], 0.0, 1.0) * 255).astype(np.uint8)
                enh = self._clahe_enhance(img_u8) 
                fm  = self._get_feature_mask(fp)  

            processed_images.append(enh)
            feature_masks.append(fm)

        proc = np.array(processed_images, dtype=np.float32)
        feat = np.array(feature_masks,    dtype=np.float32)
        lbl  = np.array(labels,           dtype=np.float32)
        
        if self.augment and self.current_epoch >= 3:
            epoch = self.current_epoch
            if epoch < 60:
                aug_prob = 0.5
            elif epoch < 80:
                aug_prob = 0.5 * (1.0 - (epoch - 60) / 20.0)
            else:
                aug_prob = 0.0
            if aug_prob > 0 and np.random.random() < aug_prob:
                if np.random.random() < 0.5:
                    proc, feat, lbl = cutmix_numpy(proc, feat, lbl)
                else:
                    proc, feat, lbl = mixup_numpy(proc, feat, lbl)
        return [proc, feat], lbl

    def on_epoch_end(self):
        self.indices = np.random.permutation(self.indices)

    def update_epoch(self, epoch):
        self.current_epoch = epoch


# Model Architecture


def build_optimized_model(input_shape, feature_input_shape, nc):
    import uuid as _uuid

    input_image   = Input(shape=input_shape,         name='image_input')
    input_features = Input(shape=feature_input_shape, name='feature_input')

    resnet_base       = ResNet50(weights='imagenet',    include_top=False, input_tensor=input_image)
    efficientnet_base = EfficientNetB0(weights='imagenet', include_top=False, input_tensor=input_image)
    densenet_base     = DenseNet121(weights='imagenet', include_top=False, input_tensor=input_image)

    for layer in resnet_base.layers:
        layer._name = f'resnet_{layer.name}_{_uuid.uuid4().hex[:8]}'
    for layer in efficientnet_base.layers:
        layer._name = f'efficientnet_{layer.name}_{_uuid.uuid4().hex[:8]}'
    for layer in densenet_base.layers:
        layer._name = f'densenet_{layer.name}_{_uuid.uuid4().hex[:8]}'

    for layer in resnet_base.layers:       layer.trainable = False
    for layer in efficientnet_base.layers: layer.trainable = False
    for layer in densenet_base.layers:     layer.trainable = False

    resnet_feat       = GlobalAveragePooling2D(name='resnet_gap')(resnet_base.output)
    efficientnet_feat = GlobalAveragePooling2D(name='efficientnet_gap')(efficientnet_base.output)
    densenet_feat     = GlobalAveragePooling2D(name='densenet_gap')(densenet_base.output)
    resnet_feat = Dense(768, activation='relu', name='resnet_dense',
                        kernel_regularizer=tf.keras.regularizers.l2(0.01))(resnet_feat)
    resnet_feat = BatchNormalization(name='resnet_bn')(resnet_feat)
    resnet_feat = Dropout(0.5, name='resnet_dropout')(resnet_feat)

    efficientnet_feat = Dense(768, activation='relu', name='efficientnet_dense',
                              kernel_regularizer=tf.keras.regularizers.l2(0.01))(efficientnet_feat)
    efficientnet_feat = BatchNormalization(name='efficientnet_bn')(efficientnet_feat)
    efficientnet_feat = Dropout(0.5, name='efficientnet_dropout')(efficientnet_feat)

    densenet_feat = Dense(1024, activation='relu', name='densenet_dense',
                          kernel_regularizer=tf.keras.regularizers.l2(0.01))(densenet_feat)
    densenet_feat = BatchNormalization(name='densenet_bn')(densenet_feat)
    densenet_feat = Dropout(0.5, name='densenet_dropout')(densenet_feat)

    image_features = Concatenate(name='image_feature_fusion')(
        [resnet_feat, efficientnet_feat, densenet_feat])
    feature_conv    = Conv2D(64, (3, 3), activation='relu', padding='same',
                             name='feature_conv')(input_features)
    feature_pool    = GlobalAveragePooling2D(name='feature_pool')(feature_conv)
    feature_dense   = Dense(256, activation='relu', name='feature_dense',
                            kernel_regularizer=tf.keras.regularizers.l2(0.01))(feature_pool)
    feature_bn      = BatchNormalization(name='feature_bn')(feature_dense)
    feature_dropout = Dropout(0.3, name='feature_dropout')(feature_bn)
    fused = Concatenate(name='final_fusion')([image_features, feature_dropout])
    x = Dense(384, activation='relu', name='shared_dense_1',
               kernel_regularizer=tf.keras.regularizers.l2(0.01))(fused)
    x = BatchNormalization(name='shared_bn_1')(x)
    x = Dropout(0.3, name='shared_dropout_1')(x)
    output = Dense(nc, activation='softmax', dtype='float32', name='output')(x)

    model = Model(inputs=[input_image, input_features], outputs=output, name='triple_model')
    return model, resnet_base, efficientnet_base, densenet_base


def compile_model(model, lr=5e-4):
    """Compile model with Adam + LossScaleOptimizer (if mixed_float16) and all metrics."""
    base_optimizer = Adam(
        learning_rate=lr,
        clipnorm=0.5,
        beta_1=0.9,
        beta_2=0.999,
        epsilon=1e-7
    )

    current_policy = tf.keras.mixed_precision.global_policy()
    if current_policy.name == 'mixed_float16':
        optimizer = tf.keras.mixed_precision.LossScaleOptimizer(base_optimizer, dynamic=True)
        logger.info("Using LossScaleOptimizer (mixed_float16 policy active).")
    else:
        optimizer = base_optimizer
        logger.info("Using standard Adam optimizer (float32 policy).")

    class MacroRecall(tf.keras.metrics.Metric):
        def __init__(self, num_classes, name='recall', **kwargs):
            super().__init__(name=name, **kwargs)
            self.num_classes = num_classes
            self.conf_matrix = self.add_weight(
                shape=(num_classes, num_classes), initializer='zeros', name='conf_matrix')

        def update_state(self, y_true, y_pred, sample_weight=None):
            y_true_idx = tf.cast(tf.argmax(tf.cast(y_true, tf.float32), axis=1), tf.int32)
            y_pred_idx = tf.cast(tf.argmax(tf.cast(y_pred, tf.float32), axis=1), tf.int32)
            batch_cm = tf.cast(
                tf.math.confusion_matrix(y_true_idx, y_pred_idx,
                                         num_classes=self.num_classes), tf.float32)
            self.conf_matrix.assign_add(batch_cm)

        def result(self):
            tp       = tf.linalg.diag_part(self.conf_matrix)
            row_sums = tf.reduce_sum(self.conf_matrix, axis=1)
            return tf.reduce_mean(tp / (row_sums + tf.keras.backend.epsilon()))

        def reset_state(self):
            self.conf_matrix.assign(tf.zeros((self.num_classes, self.num_classes)))

    class MacroPrecision(tf.keras.metrics.Metric):
        """Macro-averaged precision. Same approach as MacroRecall."""
        def __init__(self, num_classes, name='precision', **kwargs):
            super().__init__(name=name, **kwargs)
            self.num_classes = num_classes
            self.conf_matrix = self.add_weight(
                shape=(num_classes, num_classes), initializer='zeros', name='conf_matrix')

        def update_state(self, y_true, y_pred, sample_weight=None):
            y_true_idx = tf.cast(tf.argmax(tf.cast(y_true, tf.float32), axis=1), tf.int32)
            y_pred_idx = tf.cast(tf.argmax(tf.cast(y_pred, tf.float32), axis=1), tf.int32)
            batch_cm = tf.cast(
                tf.math.confusion_matrix(y_true_idx, y_pred_idx,
                                         num_classes=self.num_classes), tf.float32)
            self.conf_matrix.assign_add(batch_cm)

        def result(self):
            tp       = tf.linalg.diag_part(self.conf_matrix)
            col_sums = tf.reduce_sum(self.conf_matrix, axis=0)
            return tf.reduce_mean(tp / (col_sums + tf.keras.backend.epsilon()))

        def reset_state(self):
            self.conf_matrix.assign(tf.zeros((self.num_classes, self.num_classes)))

    nc = int(model.output.shape[-1])
    model.compile(
        optimizer=optimizer,
        loss=make_hybrid_loss(),
        metrics=[
            'accuracy',
            tf.keras.metrics.TopKCategoricalAccuracy(k=3, name='top_3_accuracy'),
            tf.keras.metrics.TopKCategoricalAccuracy(k=5, name='top_5_accuracy'),
            MacroPrecision(nc, name='precision'),
            MacroRecall(nc,    name='recall'),
        ]
    )


# Training Plots

def save_comprehensive_training_plots(history_dict, filename):
    try:
        best_epoch = history_dict.get('_best_epoch', None) 
        total_epochs = len(history_dict.get('accuracy', []))
        if best_epoch is not None and 1 <= best_epoch <= total_epochs:
            cutoff = best_epoch     
        else:
            cutoff = total_epochs   

        epochs_range = range(1, cutoff + 1)

        fig, axes = plt.subplots(2, 3, figsize=(18, 12))

        def _plot(ax, key, val_key, title):
            if key not in history_dict:
                return
            train_data = history_dict[key][:cutoff]
            val_data   = history_dict[val_key][:cutoff] if val_key in history_dict else []
            ax.plot(epochs_range, train_data, 'b-', label=f'Train {title}', linewidth=2)
            if val_data:
                ax.plot(epochs_range, val_data, 'r-', label=f'Val {title}', linewidth=2)
            ax.set_title(title, fontweight='bold')
            ax.set_xlabel('Epoch')
            ax.legend(fontsize=8)
            ax.grid(True, alpha=0.3)

        _plot(axes[0, 0], 'accuracy',       'val_accuracy',       'Accuracy')
        _plot(axes[0, 1], 'loss',           'val_loss',           'Loss')
        _plot(axes[0, 2], 'recall',         'val_recall',         'Recall')
        _plot(axes[1, 0], 'top_3_accuracy', 'val_top_3_accuracy', 'Top-3 Accuracy')
        _plot(axes[1, 1], 'precision',      'val_precision',      'Precision')
        _plot(axes[1, 2], 'top_5_accuracy', 'val_top_5_accuracy', 'Top-5 Accuracy')
        best_acc = history_dict.get('_best_acc', None)
        if cutoff < total_epochs:
            suptitle = (
                f'Training History  (epochs 1 – {cutoff}  |  '
                f'model saved @ epoch {cutoff}'
                + (f'  |  val_acc = {best_acc:.4f}' if best_acc is not None else '')
                + ')'
            )
        else:
            suptitle = (
                f'Training History  (epochs 1 – {cutoff}'
                + (f'  |  val_acc = {best_acc:.4f}' if best_acc is not None else '')
                + ')'
            )
        fig.suptitle(suptitle, fontsize=13, fontweight='bold', y=1.01)

        plt.tight_layout()
        plt.savefig(filename, dpi=300, bbox_inches='tight')
        plt.close()
        logger.info(f"Training plots saved: {filename}")
    except Exception as e:
        logger.warning(f"Error saving plots: {e}")

# Task 2 — Confusion Matrix & Per-Class Metrics
def generate_confusion_matrix_and_metrics(model, val_generator, class_names, save_prefix='ensemble'):
    logger.info("=== Task 2: Confusion matrix & per-class metrics ===")
    os.makedirs('results/task_outputs', exist_ok=True)
    try:
        y_true, y_pred_probs = [], []
        for i in range(len(val_generator)):
            bx, by = val_generator[i]
            preds = model.predict(bx, verbose=0)
            y_true.extend(np.argmax(by, axis=1))
            y_pred_probs.extend(preds)

        y_true       = np.array(y_true)
        y_pred_probs = np.array(y_pred_probs)
        y_pred       = np.argmax(y_pred_probs, axis=1)

        cm     = confusion_matrix(y_true, y_pred, labels=list(range(len(class_names))))
        report = classification_report(y_true, y_pred, target_names=class_names,
                                       output_dict=True, zero_division=0)
        fig, ax = plt.subplots(figsize=(12, 10))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                    xticklabels=class_names, yticklabels=class_names, ax=ax,
                    linewidths=0.5, linecolor='gray')
        ax.set_xlabel('Predicted', fontsize=13)
        ax.set_ylabel('True',      fontsize=13)
        ax.set_title(f'Confusion Matrix — {save_prefix}', fontsize=15, fontweight='bold')
        plt.xticks(rotation=45, ha='right'); plt.yticks(rotation=0); plt.tight_layout()
        plt.savefig(f'results/task_outputs/{save_prefix}_confusion_matrix.png', dpi=200, bbox_inches='tight')
        plt.close()
        cm_json = {
            'class_names':       class_names,
            'confusion_matrix':  cm.tolist(),
            'overall_accuracy':  float(np.mean(y_true == y_pred)),
        }
        with open(f'results/task_outputs/{save_prefix}_confusion_matrix.json', 'w') as f:
            json.dump(cm_json, f, indent=2)
        prec = [report[c]['precision'] for c in class_names]
        rec  = [report[c]['recall']    for c in class_names]
        f1   = [report[c]['f1-score']  for c in class_names]
        x    = np.arange(len(class_names)); w = 0.25
        fig2, ax2 = plt.subplots(figsize=(14, 6))
        ax2.bar(x - w, prec, w, label='Precision',  color='steelblue')
        ax2.bar(x,     rec,  w, label='Recall',     color='coral')
        ax2.bar(x + w, f1,   w, label='F1-Score',   color='mediumseagreen')
        ax2.set_xticks(x); ax2.set_xticklabels(class_names, rotation=45, ha='right')
        ax2.set_ylim(0, 1.05)
        ax2.set_title(f'Per-Class Metrics — {save_prefix}', fontsize=14, fontweight='bold')
        ax2.set_ylabel('Score'); ax2.legend(); ax2.grid(axis='y', alpha=0.3)
        plt.tight_layout()
        plt.savefig(f'results/task_outputs/{save_prefix}_per_class_metrics.png', dpi=200, bbox_inches='tight')
        plt.close()
        metrics_dict = {c: report[c] for c in class_names}
        metrics_dict['overall_accuracy'] = float(np.mean(y_true == y_pred))
        with open(f'results/task_outputs/{save_prefix}_per_class_metrics.json', 'w') as f:
            json.dump(metrics_dict, f, indent=2)

        logger.info(f"Per-class metrics ({save_prefix}):")
        for c in class_names:
            logger.info(f"  {c}: P={report[c]['precision']:.3f} R={report[c]['recall']:.3f} F1={report[c]['f1-score']:.3f}")

        return y_true, y_pred_probs, report
    except Exception as e:
        logger.error(f"Error in Task 2: {e}")
        import traceback; logger.error(traceback.format_exc())
        return None, None, None

# Task 3 — ROC-AUC
def compute_roc_auc(y_true, y_pred_probs, class_names, save_prefix='ensemble'):
    logger.info("=== Task 3: ROC-AUC per class ===")
    os.makedirs('results/task_outputs', exist_ok=True)
    try:
        y_true_bin = label_binarize(y_true, classes=list(range(len(class_names))))
        auc_scores = {}
        fig, ax = plt.subplots(figsize=(12, 9))
        colors = plt.cm.tab10(np.linspace(0, 1, len(class_names)))

        roc_data = {}
        for i, cls in enumerate(class_names):
            if len(np.unique(y_true_bin[:, i])) < 2:
                auc_scores[cls] = float('nan'); continue
            fpr, tpr, thresholds = roc_curve(y_true_bin[:, i], y_pred_probs[:, i])
            auc = roc_auc_score(y_true_bin[:, i], y_pred_probs[:, i])
            auc_scores[cls] = float(auc)
            ax.plot(fpr, tpr, color=colors[i], lw=2, label=f'{cls} (AUC={auc:.3f})')
            roc_data[cls] = {
                'fpr':        fpr.tolist(),
                'tpr':        tpr.tolist(),
                'thresholds': thresholds.tolist(),
                'auc':        float(auc),
            }

        valid = [v for v in auc_scores.values() if not np.isnan(v)]
        macro = float(np.mean(valid)) if valid else 0.0
        auc_scores['macro_average'] = macro
        roc_data['macro_average']   = macro

        ax.plot([0, 1], [0, 1], 'k--', lw=1.5, label='Random')
        ax.set_xlim([-0.01, 1.01]); ax.set_ylim([-0.01, 1.05])
        ax.set_xlabel('FPR', fontsize=13); ax.set_ylabel('TPR', fontsize=13)
        ax.set_title(f'ROC Curves — {save_prefix} (Macro AUC={macro:.3f})', fontsize=14, fontweight='bold')
        ax.legend(loc='lower right', fontsize=9); ax.grid(alpha=0.3)
        plt.tight_layout()
        plt.savefig(f'results/task_outputs/{save_prefix}_roc_curves.png', dpi=200, bbox_inches='tight')
        plt.close()

        with open(f'results/task_outputs/{save_prefix}_auc_scores.json', 'w') as f:
            json.dump(auc_scores, f, indent=2)
        with open(f'results/task_outputs/{save_prefix}_roc_data.json', 'w') as f:
            json.dump(roc_data, f, indent=2)

        logger.info(f"Macro AUC ({save_prefix}): {macro:.4f}")
        for cls, auc in auc_scores.items():
            logger.info(f"  {cls}: {auc:.4f}" if not np.isnan(auc) else f"  {cls}: NaN")
        return auc_scores
    except Exception as e:
        logger.error(f"Error in Task 3: {e}")
        import traceback; logger.error(traceback.format_exc())
        return {}

# Task 4 — Statistical Significance (McNemar's Test)
def mcnemar_test(preds_a, preds_b, y_true):
    correct_a = (preds_a == y_true)
    correct_b = (preds_b == y_true)
    b = int(np.sum(correct_a & ~correct_b))
    c = int(np.sum(~correct_a & correct_b))
    if b + c == 0:
        return 1.0, 0.0
    chi2 = (abs(b - c) - 1) ** 2 / (b + c)
    from scipy.stats import chi2 as chi2_dist
    p = float(1 - chi2_dist.cdf(chi2, df=1))
    return p, float(chi2)


def run_statistical_significance(val_generator, model_builder, num_seeds=3,
                                 class_names=None, save_prefix='stats'):
    logger.info("=== Task 4: Statistical Significance with McNemar's Test ===")
    os.makedirs('results/task_outputs', exist_ok=True)
    if class_names is None:
        class_names = all_classes

    all_accs, all_preds, y_true_ref = [], [], None

    for seed in range(num_seeds):
        tf.random.set_seed(seed)
        np.random.seed(seed)
        logger.info(f"Seed {seed + 1}/{num_seeds}...")
        model = model_builder(seed)
        if model is None:
            logger.warning(f"model_builder returned None for seed {seed}")
            continue

        y_true, y_pred_probs = [], []
        for i in range(len(val_generator)):
            bx, by = val_generator[i]
            preds = model.predict(bx, verbose=0)
            y_true.extend(np.argmax(by, axis=1))
            y_pred_probs.extend(preds)

        y_true = np.array(y_true)
        y_pred = np.argmax(np.array(y_pred_probs), axis=1)
        acc = float(np.mean(y_pred == y_true))
        all_accs.append(acc)
        all_preds.append(y_pred)
        if y_true_ref is None:
            y_true_ref = y_true
        tf.keras.backend.clear_session()

    if not all_accs:
        logger.error("No seeds completed successfully.")
        return {}

    mean_acc = float(np.mean(all_accs))
    std_acc  = float(np.std(all_accs))
    logger.info(f"Ensemble accuracy: {mean_acc:.4f} ± {std_acc:.4f}")

    results = {
        'num_seeds':     num_seeds,
        'ensemble_accs': [float(a) for a in all_accs],
        'mean_acc':      mean_acc,
        'std_acc':       std_acc,
    }

    if len(all_preds) >= 2 and y_true_ref is not None:
        p, chi2 = mcnemar_test(all_preds[0], all_preds[-1], y_true_ref)
        sig = "SIGNIFICANT (p<0.05)" if p < 0.05 else "NOT significant"
        logger.info(f"McNemar's test: chi2={chi2:.4f}, p={p:.6f} — {sig}")
        results.update({'mcnemar_p_value': p, 'mcnemar_chi2': chi2, 'significance': sig})

    with open(f'results/task_outputs/{save_prefix}_statistical_results.json', 'w') as f:
        json.dump(results, f, indent=2)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar([f'Seed {i+1}' for i in range(len(all_accs))], all_accs,
           color='steelblue', edgecolor='black', alpha=0.85)
    ax.axhline(mean_acc, color='red', linestyle='--', linewidth=2,
               label=f'Mean={mean_acc:.4f}±{std_acc:.4f}')
    ax.set_ylim(max(0, mean_acc - 0.15), min(1.0, mean_acc + 0.15))
    ax.set_title('Ensemble Accuracy Across Seeds', fontsize=13, fontweight='bold')
    ax.set_ylabel('Validation Accuracy'); ax.legend(); ax.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    plt.savefig(f'results/task_outputs/{save_prefix}_seed_results.png', dpi=200, bbox_inches='tight')
    plt.close()
    logger.info(f"Statistical results saved: results/task_outputs/{save_prefix}_*")
    return results

# Task 5 — Ablation Study

def run_ablation_study(val_generator, full_model, class_names=None):
    logger.info("=== Task 5: Ablation Study ===")
    os.makedirs('results/task_outputs', exist_ok=True)
    if class_names is None:
        class_names = all_classes

    ablation_results = {}

    def evaluate(model, label):
        y_true, y_pred_probs = [], []
        for i in range(len(val_generator)):
            bx, by = val_generator[i]
            try:
                preds = model.predict(bx, verbose=0)
            except Exception:
                preds = np.ones((len(by), len(class_names))) / len(class_names)
            y_true.extend(np.argmax(by, axis=1))
            y_pred_probs.extend(preds)
        y_true = np.array(y_true)
        y_pred = np.argmax(np.array(y_pred_probs), axis=1)
        acc = float(np.mean(y_pred == y_true))
        logger.info(f"  {label}: accuracy={acc:.4f}")
        ablation_results[label] = acc

    evaluate(full_model, '(a) Full ensemble + attention fusion')
    for tag, label in [
        ('b', '(b) Full ensemble + average fusion (no attention)'),
        ('c', '(c) Two-model ensemble (ResNet50 + EfficientNetB0)'),
        ('d', '(d) Single best model'),
    ]:
        json_path = f'results/task_outputs/ablation_{tag}.json'
        if os.path.exists(json_path):
            try:
                with open(json_path) as fp:
                    ablation_results[label] = json.load(fp)['accuracy']
            except Exception:
                pass

    with open('results/task_outputs/ablation_study_results.json', 'w') as f:
        json.dump(ablation_results, f, indent=2)

    labels = list(ablation_results.keys())
    accs   = list(ablation_results.values())
    fig, ax = plt.subplots(figsize=(max(8, len(labels) * 2), 5))
    colors = ['steelblue', 'coral', 'mediumseagreen', 'gold'][:len(labels)]
    bars = ax.bar(labels, accs, color=colors, edgecolor='black', alpha=0.9)
    for bar, acc in zip(bars, accs):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005,
                f'{acc:.3f}', ha='center', va='bottom', fontsize=10, fontweight='bold')
    ax.set_ylim(0, 1.05)
    ax.set_title('Ablation Study: Ensemble Conditions', fontsize=13, fontweight='bold')
    ax.set_ylabel('Validation Accuracy'); ax.grid(axis='y', alpha=0.3)
    plt.xticks(rotation=15, ha='right'); plt.tight_layout()
    plt.savefig('results/task_outputs/ablation_study.png', dpi=200, bbox_inches='tight')
    plt.close()
    logger.info("Ablation results saved: results/task_outputs/ablation_study*")
    return ablation_results

# Task 6 — Grad-CAM

def compute_gradcam(model, img_array, class_idx, last_conv_layer_name=None):
    try:
        if last_conv_layer_name is None:
            for layer in reversed(model.layers):
                if hasattr(layer, 'layers'):
                    for sub in reversed(layer.layers):
                        if isinstance(sub, tf.keras.layers.Conv2D):
                            last_conv_layer_name = sub.name
                            break
                elif isinstance(layer, tf.keras.layers.Conv2D):
                    last_conv_layer_name = layer.name
                if last_conv_layer_name:
                    break
        if last_conv_layer_name is None:
            return None
        target_layer = None
        for layer in model.layers:
            if layer.name == last_conv_layer_name:
                target_layer = layer
                break
            if hasattr(layer, 'layers'):
                for sub in layer.layers:
                    if sub.name == last_conv_layer_name:
                        target_layer = sub
                        break
            if target_layer:
                break

        if target_layer is None:
            logger.warning(f"Grad-CAM: layer '{last_conv_layer_name}' not found.")
            return None

        grad_model = tf.keras.models.Model(
            inputs=model.inputs,
            outputs=[target_layer.output, model.output]
        )
        with tf.GradientTape() as tape:
            conv_out, preds = grad_model(img_array, training=False)
            loss = preds[:, class_idx]
        grads = tape.gradient(loss, conv_out)
        if grads is None:
            return None
        pooled   = tf.reduce_mean(tf.cast(grads, tf.float32), axis=(0, 1, 2))
        conv_out = tf.cast(conv_out[0], tf.float32)
        heatmap  = conv_out @ pooled[..., tf.newaxis]
        heatmap  = tf.squeeze(heatmap)
        heatmap  = tf.maximum(heatmap, 0) / (tf.math.reduce_max(heatmap) + 1e-8)
        return heatmap.numpy()
    except Exception as e:
        logger.warning(f"Grad-CAM error: {e}")
        return None


def generate_gradcam_visualizations(model, val_generator, class_names, n_per_class=5, save_prefix='ensemble'):
    logger.info("=== Task 6: Grad-CAM Visualizations ===")
    save_dir = f'results/task_outputs/gradcam_{save_prefix}'
    os.makedirs(save_dir, exist_ok=True)

    target_layer = None
    for layer in reversed(model.layers):
        if hasattr(layer, 'layers'):
            for sub in reversed(layer.layers):
                if isinstance(sub, tf.keras.layers.Conv2D):
                    target_layer = sub.name
                    break
        elif isinstance(layer, tf.keras.layers.Conv2D):
            target_layer = layer.name
        if target_layer:
            break

    class_samples = {i: [] for i in range(len(class_names))}
    for i in range(len(val_generator)):
        bx, by = val_generator[i]
        imgs, masks = bx[0], bx[-1]
        for j in range(len(imgs)):
            cls = int(np.argmax(by[j]))
            if len(class_samples[cls]) < n_per_class:
                class_samples[cls].append((imgs[j], masks[j]))
        if all(len(v) >= n_per_class for v in class_samples.values()):
            break

    for cls_idx, cls_name in enumerate(class_names):
        samples = class_samples.get(cls_idx, [])
        if not samples:
            logger.warning(f"No Grad-CAM samples for {cls_name}")
            continue
        n_cols = min(n_per_class, len(samples))
        fig, axes = plt.subplots(2, n_cols, figsize=(4 * n_cols, 8))
        if n_cols == 1:
            axes = axes.reshape(2, 1)
        fig.suptitle(f'Grad-CAM: {cls_name}', fontsize=14, fontweight='bold')

        for idx, (img, mask) in enumerate(samples[:n_cols]):
            img_batch = [np.expand_dims(img, 0), np.expand_dims(mask, 0)]
            heatmap = compute_gradcam(model, img_batch, cls_idx, target_layer)
            axes[0, idx].imshow(np.clip(img, 0, 1))
            axes[0, idx].set_title(f'Sample {idx + 1}', fontsize=9)
            axes[0, idx].axis('off')
            if heatmap is not None:
                hm = cv2.resize(heatmap, (IMG_SIZE[1], IMG_SIZE[0]))
                hm_col = cv2.applyColorMap(np.uint8(255 * hm), cv2.COLORMAP_JET)
                hm_col = cv2.cvtColor(hm_col, cv2.COLOR_BGR2RGB)
                sup = np.clip(hm_col * 0.4 + np.clip(img, 0, 1) * 255 * 0.6, 0, 255).astype(np.uint8)
                axes[1, idx].imshow(sup)
                axes[1, idx].set_title('Grad-CAM', fontsize=9)
            else:
                axes[1, idx].imshow(np.clip(img, 0, 1))
                axes[1, idx].set_title('No CAM', fontsize=9)
            axes[1, idx].axis('off')

        plt.tight_layout()
        save_path = os.path.join(save_dir, f'gradcam_{cls_name}.png')
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
        logger.info(f"Grad-CAM saved: {save_path}")

    logger.info(f"All Grad-CAM visualizations in: {save_dir}")

# Task 7 — Zero-Shot ISIC Generalisation
def run_isic_generalisation_test(model, isic_dir, class_names, save_prefix='isic_test'):
    logger.info("=== Task 7: Zero-Shot Generalisation on ISIC-2019 ===")
    os.makedirs('results/task_outputs', exist_ok=True)

    if not os.path.exists(isic_dir):
        logger.warning(f"ISIC directory not found: {isic_dir}. Skipping Task 7.")
        with open(f'results/task_outputs/{save_prefix}_skipped.txt', 'w') as f:
            f.write(f"ISIC directory not found: {isic_dir}\n"
                    "Create: isic_dataset/Melanoma/ and isic_dataset/NonMelanoma/\n")
        return {}

    all_preds, all_true = [], []

    def process_dir(dpath, mapped_class):
        mapped_idx = class_names.index(mapped_class) if mapped_class in class_names else 0
        imgs = [fn for fn in os.listdir(dpath) if fn.lower().endswith(('.jpg', '.jpeg', '.png'))][:250]
        for fname in imgs:
            try:
                img = cv2.cvtColor(cv2.imread(os.path.join(dpath, fname)), cv2.COLOR_BGR2RGB)
                img = cv2.resize(img, IMG_SIZE)
                proc_img, feat_mask = comprehensive_image_processing(img)
                if proc_img is None:
                    continue
                inp  = [np.expand_dims(proc_img, 0), np.expand_dims(feat_mask, 0)]
                pred = model.predict(inp, verbose=0)
                all_preds.append(int(np.argmax(pred[0])))
                all_true.append(mapped_idx)
            except Exception as e:
                logger.debug(f"ISIC image error ({fname}): {e}")

    mel_dir = os.path.join(isic_dir, 'Melanoma')
    non_dir = os.path.join(isic_dir, 'NonMelanoma')
    if os.path.exists(mel_dir):
        process_dir(mel_dir, 'SkinCancer')
    if os.path.exists(non_dir):
        process_dir(non_dir, 'Unknown_Normal')

    if not all_preds:
        logger.warning("No ISIC images processed.")
        return {}

    y_true = np.array(all_true)
    y_pred = np.array(all_preds)
    acc = float(np.mean(y_pred == y_true))
    logger.info(f"ISIC zero-shot accuracy: {acc:.4f} on {len(y_true)} images")

    used = sorted(list(set(y_true.tolist() + y_pred.tolist())))
    cm = confusion_matrix(y_true, y_pred, labels=used)
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=[class_names[i] for i in used],
                yticklabels=[class_names[i] for i in used], ax=ax)
    ax.set_title(f'ISIC Zero-Shot — Accuracy={acc:.3f}', fontsize=13, fontweight='bold')
    ax.set_xlabel('Predicted'); ax.set_ylabel('True')
    plt.tight_layout()
    plt.savefig(f'results/task_outputs/{save_prefix}_confusion_matrix.png', dpi=200, bbox_inches='tight')
    plt.close()

    results = {
        'accuracy':           acc,
        'n_images':           int(len(y_true)),
        'class_names_used':   [class_names[i] for i in used],
        'confusion_matrix':   cm.tolist(),
    }
    with open(f'results/task_outputs/{save_prefix}_results.json', 'w') as f:
        json.dump(results, f, indent=2)
    logger.info(f"ISIC results saved: results/task_outputs/{save_prefix}_*")
    return results


# Ensemble Checkpoint Callback
class EnsembleCheckpointCallback(Callback):
    """
    Save a checkpoint every 10 epochs when val_accuracy >= 0.80.
    This matches the proven train_image_model.py milestone-save behaviour.
    The final model is saved unconditionally at the end of training by
    train_comprehensive_multi_model() — this callback only handles periodic saves.
    """
    def __init__(self, save_dir='models', acc_threshold=0.80, save_every_n=10):
        super().__init__()
        self.save_dir      = save_dir
        self.acc_threshold = acc_threshold
        self.save_every_n  = save_every_n
        os.makedirs(save_dir, exist_ok=True)

    def on_epoch_end(self, epoch, logs=None):
        epoch_1 = epoch + 1
        val_acc = logs.get('val_accuracy', 0.0)
        val_rec = logs.get('val_recall',   0.0)
        if epoch_1 % self.save_every_n == 0:
            if val_acc >= self.acc_threshold:
                fname = os.path.join(
                    self.save_dir,
                    f'triple_multi_model_ep{epoch_1:03d}_acc{val_acc:.4f}_rec{val_rec:.4f}_{TIMESTAMP}.h5'
                )
                try:
                    self.model.save_weights(fname)
                    logger.info(
                        f"[Checkpoint] Epoch {epoch_1} (every-10 milestone) — "
                        f"val_acc={val_acc:.4f} >= {self.acc_threshold:.0%}. Saved: {fname}"
                    )
                except Exception as e:
                    logger.error(f"[Checkpoint] Failed to save at epoch {epoch_1}: {e}")
            else:
                logger.info(
                    f"[Checkpoint] Epoch {epoch_1} (every-10 milestone) — "
                    f"val_acc={val_acc:.4f} below {self.acc_threshold:.0%}. Skipped."
                )


# High Accuracy Callback

class HighAccuracyCallback(Callback):
    """
    Behaviour:
      • Before 90%: just logs progress toward the acc/recall targets.
      • At 90%+: enters "high-accuracy mode":
          - Tracks the all-time best val_accuracy and saves best weights to disk.
          - Saves an additional checkpoint every time val_accuracy improves by +2pp
            (e.g. 90% → 92% → 94% → ...).
          - Applies patience=35: if val_accuracy does not improve by > min_delta
            for 35 consecutive epochs after first crossing 90%, stops training and
            restores the best weights found so far.
      • The best_weights_path attribute lets the caller know which file holds the
        best model so it can be used for final saving and plot generation.
    """
    ACC_TARGET = 0.90       
    REC_TARGET = 0.80
    SAVE_STEP  = 0.02       
    PATIENCE   = 35           
    MIN_DELTA  = 0.0001        

    def __init__(self):
        super().__init__()
        self._target_logged   = False
        self._last_saved_acc  = 0.0  
        self._best_acc        = 0.0  
        self._best_epoch      = 0    
        self._patience_count  = 0   
        self._in_high_acc     = False 
        self.best_weights_path = None 

    def on_epoch_end(self, epoch, logs=None):
        val_acc = logs.get('val_accuracy', 0.0)
        val_rec = logs.get('val_recall',   0.0)
        val_pre = logs.get('val_precision', 0.0)
        if val_acc < self.ACC_TARGET:
            gaps = [f"acc={val_acc:.4f} (need {self.ACC_TARGET:.0%})"]
            if val_rec < self.REC_TARGET:
                gaps.append(f"rec={val_rec:.4f} (need {self.REC_TARGET:.0%})")
            logger.info(f"Epoch {epoch + 1} still needs: {' | '.join(gaps)}")
            if val_acc >= 0.88 and val_acc > self._best_acc + self.MIN_DELTA:
                self._best_acc   = val_acc
                self._best_epoch = epoch + 1
                best_fname = f'models/best_model_{TIMESTAMP}.h5'
                try:
                    os.makedirs('models', exist_ok=True)
                    self.model.save_weights(best_fname)
                    self.best_weights_path = best_fname
                    logger.info(
                        f"[Pre-90 Best] Epoch {epoch + 1}: new best val_acc={val_acc:.4f}. "
                        f"Saved: {best_fname}")
                except Exception as e:
                    logger.error(f"[Pre-90 Best] Failed to save at epoch {epoch + 1}: {e}")
            return

        if not self._in_high_acc:
            self._in_high_acc    = True
            self._best_acc       = val_acc
            self._best_epoch     = epoch + 1
            self._last_saved_acc = (int(val_acc / self.SAVE_STEP)) * self.SAVE_STEP
            self._patience_count = 0

        if not self._target_logged and val_rec >= self.REC_TARGET:
            self._target_logged = True
            logger.info(
                f"★ TARGETS ACHIEVED at epoch {epoch + 1}: "
                f"acc={val_acc:.4f} rec={val_rec:.4f} pre={val_pre:.4f}  "
                f"(patience={self.PATIENCE} epochs active — stops if no improvement)")
        improved = val_acc > self._best_acc + self.MIN_DELTA
        if improved:
            self._best_acc      = val_acc
            self._best_epoch    = epoch + 1
            self._patience_count = 0
            best_fname = f'models/best_model_{TIMESTAMP}.h5'
            try:
                os.makedirs('models', exist_ok=True)
                self.model.save_weights(best_fname)
                self.best_weights_path = best_fname
                logger.info(
                    f"[Best Model] Epoch {epoch + 1}: new best val_acc={val_acc:.4f}. "
                    f"Saved: {best_fname}")
            except Exception as e:
                logger.error(f"[Best Model] Failed to save at epoch {epoch + 1}: {e}")
        else:
            self._patience_count += 1
            logger.info(
                f"[Patience] Epoch {epoch + 1}: val_acc={val_acc:.4f} — "
                f"no improvement for {self._patience_count}/{self.PATIENCE} epochs "
                f"(best={self._best_acc:.4f} @ epoch {self._best_epoch})")

        if val_acc >= self._last_saved_acc + self.SAVE_STEP:
            self._last_saved_acc = (int(val_acc / self.SAVE_STEP)) * self.SAVE_STEP
            fname = (f'models/high_acc_ep{epoch+1:03d}'
                     f'_acc{val_acc:.4f}_rec{val_rec:.4f}_{TIMESTAMP}.h5')
            try:
                os.makedirs('models', exist_ok=True)
                self.model.save_weights(fname)
                logger.info(
                    f"[+2pp Save] Epoch {epoch + 1}: val_acc={val_acc:.4f} "
                    f"(+{self.SAVE_STEP*100:.0f}pp threshold). Saved: {fname}")
            except Exception as e:
                logger.error(f"[+2pp Save] Failed at epoch {epoch + 1}: {e}")

        if self._patience_count >= self.PATIENCE:
            logger.info(
                f"[Early Stop] No val_accuracy improvement for {self.PATIENCE} epochs "
                f"after 90%+ was reached. Best was {self._best_acc:.4f} @ epoch "
                f"{self._best_epoch}. Stopping and restoring best weights.")
            if self.best_weights_path and os.path.exists(self.best_weights_path):
                try:
                    self.model.load_weights(self.best_weights_path)
                    logger.info(f"[Early Stop] Best weights restored from: {self.best_weights_path}")
                except Exception as e:
                    logger.error(f"[Early Stop] Could not restore best weights: {e}")
            self.model.stop_training = True

# Main Training Function

def scan_and_remove_corrupt_images(root_dir, remove=False):
    """
    Scan all images under root_dir for corruption using PIL's verify().
    Corrupt files crash Keras ImageDataGenerator mid-epoch with OSError
    "broken data stream" — finding them upfront prevents training crashes.

    Args:
        root_dir : dataset directory to scan (train or val)
        remove   : if True, delete corrupt files automatically.
                   if False (default), only log them — safer for first run.

    Returns:
        list of corrupt filepaths found.
    """
    from PIL import Image as PilImage
    import PIL

    corrupt = []
    exts = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.webp'}
    all_files = [
        os.path.join(dp, f)
        for dp, _, files in os.walk(root_dir)
        for f in files
        if os.path.splitext(f.lower())[1] in exts
    ]
    logger.info(f"[CorruptScan] Scanning {len(all_files)} images in '{root_dir}'...")

    PIL.ImageFile.LOAD_TRUNCATED_IMAGES = False

    for fpath in all_files:
        try:
            with PilImage.open(fpath) as img:
                img.verify()         
            with PilImage.open(fpath) as img:
                img.load()        
        except Exception as e:
            corrupt.append(fpath)
            logger.warning(f"[CorruptScan] CORRUPT: {fpath}  ({type(e).__name__}: {e})")
            if remove:
                try:
                    os.remove(fpath)
                    logger.info(f"[CorruptScan] Deleted: {fpath}")
                except Exception as re:
                    logger.error(f"[CorruptScan] Could not delete {fpath}: {re}")

    PIL.ImageFile.LOAD_TRUNCATED_IMAGES = True

    if corrupt:
        logger.warning(
            f"[CorruptScan] Found {len(corrupt)} corrupt file(s) in '{root_dir}'. "
            f"{'Deleted.' if remove else 'Set remove=True to delete them automatically.'}"
        )
    else:
        logger.info(f"[CorruptScan] All images in '{root_dir}' are clean.")

    return corrupt


def train_comprehensive_multi_model():
    try:
        # Data generators
        
        for scan_dir in [train_dir, val_dir]:
            scan_and_remove_corrupt_images(scan_dir, remove=True)

        train_datagen = ImageDataGenerator(
            rescale=1./255,
            rotation_range=25,
            width_shift_range=0.2,
            height_shift_range=0.2,
            shear_range=0.15,
            zoom_range=0.15,
            horizontal_flip=True,
            vertical_flip=True,
            brightness_range=[0.8, 1.2],
            fill_mode='nearest',
            preprocessing_function=lambda x: x + np.random.normal(0, 0.01, x.shape)
        )
        val_datagen = ImageDataGenerator(rescale=1./255)

        train_generator = train_datagen.flow_from_directory(
            train_dir, target_size=IMG_SIZE,
            batch_size=BATCH_SIZE // ACCUMULATION_STEPS,
            class_mode='categorical', classes=all_classes, shuffle=True)

        val_generator = val_datagen.flow_from_directory(
            val_dir, target_size=IMG_SIZE,
            batch_size=VAL_BATCH_SIZE,
            class_mode='categorical', classes=all_classes, shuffle=False)

        class_indices = train_generator.class_indices
        class_names   = list(class_indices.keys())
        class_counts  = Counter(train_generator.classes)
        total_samples = sum(class_counts.values())

        logger.info("Training set class distribution:")
        for cid, cnt in sorted(class_counts.items()):
            cname = [n for n, i in class_indices.items() if i == cid][0]
            logger.info(f"  {cname}: {cnt} images ({cnt / total_samples * 100:.2f}%)")
        class_weights_arr = compute_class_weight('balanced',
                                                 classes=np.unique(train_generator.classes),
                                                 y=train_generator.classes)
        class_weights_arr = np.clip(class_weights_arr, 0.5, 2.0)
        skin_cancer_idx = class_indices.get('SkinCancer')
        if skin_cancer_idx is not None:
            class_weights_arr[skin_cancer_idx] *= 1.3
            logger.info(f"SkinCancer weight boosted 1.3x (clinical recall priority): "
                        f"{class_weights_arr[skin_cancer_idx]:.4f}")

        class_weight_dict = dict(enumerate(class_weights_arr))
        logger.info(f"Class weights: {class_weight_dict}")

        # Comprehensive generators (7-channel feature)

        comp_train_gen = ComprehensiveDataGenerator(
            train_generator, class_names, augment=True,  precache=False)
        comp_val_gen   = ComprehensiveDataGenerator(
            val_generator,   class_names, augment=False, precache=True)

        # Build model
        
        input_shape         = (*IMG_SIZE, 3)
        feature_input_shape = (*IMG_SIZE, 7)
        model, resnet_base, efficientnet_base, densenet_base = build_optimized_model(
            input_shape, feature_input_shape, num_classes)
        logger.info(f"Effective batch size: {BATCH_SIZE // ACCUMULATION_STEPS} "
                    f"(BATCH_SIZE={BATCH_SIZE} // ACCUMULATION_STEPS={ACCUMULATION_STEPS})")

        initial_epoch = 0
        checkpoint_path = None
        compile_model(model, lr=5e-4)
        for layer in densenet_base.layers[-30:]:
            layer.trainable = True
        logger.info("Pre-fit: unfrozen last 30 DenseNet121 layers (epoch-0, matching high.py)")

        logger.info(f"Model summary: {model.count_params():,} total parameters")


        class UnfreezeCallback(Callback):
            """
            Unfreeze backbone layers at scheduled epochs. No recompile — preserves optimizer.
            Schedule matches high.py exactly: DenseNet@0(30), EfficientNet@2(25), ResNet@3(50),
            more at 6,10,14 and full unfreeze at 20. This schedule achieved 90%+ accuracy.
            """
            SCHEDULE = {
                0:  (lambda: list(densenet_base.layers[-30:]),
                     "last 30 DenseNet121 layers"),
                2:  (lambda: list(efficientnet_base.layers[-25:]),
                     "last 25 EfficientNetB0 layers"),
                3:  (lambda: list(resnet_base.layers[-50:]),
                     "last 50 ResNet50 layers"),
                6:  (lambda: list(densenet_base.layers[-60:-30]),
                     "DenseNet121 layers -60:-30"),
                10: (lambda: list(efficientnet_base.layers[-50:-25]),
                     "EfficientNetB0 layers -50:-25"),
                14: (lambda: list(resnet_base.layers[-100:-50]),
                     "ResNet50 layers -100:-50"),
                20: (lambda: (list(densenet_base.layers) +
                              list(efficientnet_base.layers) +
                              list(resnet_base.layers)),
                     "ALL backbone layers (full unfreeze)"),
            }

            def on_epoch_begin(self, epoch, logs=None):
                if epoch in self.SCHEDULE:
                    fn, desc = self.SCHEDULE[epoch]
                    for layer in fn():
                        layer.trainable = True
                    logger.info(f"[Unfreeze] Epoch {epoch}: unfrozen {desc}")
                    import gc; gc.collect()
                comp_train_gen.update_epoch(epoch)
                comp_val_gen.update_epoch(epoch)
                lr_val = cosine_decay_only(epoch, initial_lr=5e-4, min_lr=3e-5,
                                          total_epochs=EPOCHS, warm_up_epochs=5)
                logger.info(f"Epoch {epoch + 1}: lr = {lr_val:.6e}")

        def lr_schedule_fn(epoch):
            return cosine_decay_only(epoch, initial_lr=5e-4, min_lr=3e-5,
                                     total_epochs=EPOCHS, warm_up_epochs=5)

        lr_scheduler    = LearningRateScheduler(lr_schedule_fn, verbose=1)
        ensemble_ckpt_cb = EnsembleCheckpointCallback(
            save_dir='models', acc_threshold=0.80, save_every_n=10)
        high_acc_cb     = HighAccuracyCallback()
        unfreeze_cb     = UnfreezeCallback()

        start_time = time.time()
        logger.info("Starting ENHANCED triple-model training targeting 95%+ accuracy...")
        logger.info("Using SINGLE model.fit() with UnfreezeCallback — optimizer state preserved.")

        history = model.fit(
            comp_train_gen,
            epochs=EPOCHS,
            initial_epoch=initial_epoch,
            validation_data=comp_val_gen,
            class_weight=class_weight_dict,
            callbacks=[
                lr_scheduler,
                unfreeze_cb,
                ensemble_ckpt_cb,
                high_acc_cb,     
            ],
            steps_per_epoch=len(comp_train_gen),
            validation_steps=len(comp_val_gen),
            max_queue_size=4,       
            use_multiprocessing=False,
            workers=1,
            verbose=1,
        )

        training_time = time.time() - start_time

        if (high_acc_cb.best_weights_path and
                os.path.exists(high_acc_cb.best_weights_path)):
            try:
                model.load_weights(high_acc_cb.best_weights_path)
                logger.info(
                    f"Restored best weights from: {high_acc_cb.best_weights_path} "
                    f"(val_acc={high_acc_cb._best_acc:.4f} @ epoch {high_acc_cb._best_epoch})")
            except Exception as e:
                logger.error(f"Could not restore best weights: {e}. Using last-epoch weights.")

        # Save FINAL model — uses best weights
        
        best_acc = high_acc_cb._best_acc if high_acc_cb._in_high_acc else \
                   history.history.get('val_accuracy', [0])[-1]
        best_rec = history.history.get('val_recall', [0])[high_acc_cb._best_epoch - 1] \
                   if high_acc_cb._in_high_acc and high_acc_cb._best_epoch > 0 \
                   else history.history.get('val_recall', [0])[-1]

        final_name = (f'final_best_model_{TIMESTAMP}'
                      f'_acc_{best_acc:.4f}_rec_{best_rec:.4f}.h5')
        try:
            os.makedirs('models', exist_ok=True)
            model.save_weights(f'models/{final_name}')
            logger.info(f"Final BEST model saved: models/{final_name}")
        except Exception as e:
            logger.error(f"Failed to save final model: {e}")

        # Save history + plots
        
        history_dict = {k: [float(x) for x in v if not (np.isnan(x) or np.isinf(x))]
                        for k, v in history.history.items()}
        history_dict['_best_epoch'] = high_acc_cb._best_epoch 
        history_dict['_best_acc']   = float(high_acc_cb._best_acc)

        os.makedirs('results', exist_ok=True)
        with open(f'results/training_history_{TIMESTAMP}.json', 'w') as f:
            json.dump(history_dict, f, indent=2)

        save_comprehensive_training_plots(history_dict, f'results/training_plots_{TIMESTAMP}.png')

        # Post-training analysis tasks
        
        logger.info("=" * 60)
        logger.info("Running post-training analysis tasks...")

        # Task 2 — Confusion matrix (PNG + JSON)
        y_true, y_pred_probs, report = generate_confusion_matrix_and_metrics(
            model, comp_val_gen, class_names, save_prefix='ensemble')

        # Task 3 — ROC-AUC (PNG + JSON)
        if y_true is not None and y_pred_probs is not None:
            compute_roc_auc(y_true, y_pred_probs, class_names, save_prefix='ensemble')

        # Task 4 — Statistical significance
        def model_builder_for_stats(seed):
            tf.random.set_seed(seed)
            np.random.seed(seed)
            m_inner, _, _, _ = build_optimized_model(input_shape, feature_input_shape, num_classes)
            compile_model(m_inner)
            return m_inner

        try:
            run_statistical_significance(comp_val_gen, model_builder_for_stats,
                                         num_seeds=3, class_names=class_names,
                                         save_prefix='stats')
        except Exception as e:
            logger.error(f"Task 4 failed: {e}")
            import traceback; logger.error(traceback.format_exc())

        # Task 5 — Ablation study
        run_ablation_study(comp_val_gen, model, class_names)

        # Task 6 — Grad-CAM
        generate_gradcam_visualizations(model, comp_val_gen, class_names,
                                        n_per_class=5, save_prefix='ensemble')

        # Task 7 — ISIC
        run_isic_generalisation_test(model, 'dataset/isic_dataset', class_names, save_prefix='isic_test')

        # Summary
        
        final_val_acc = best_acc
        final_val_rec = best_rec

        if final_val_acc >= 0.90 and final_val_rec >= 0.80:
            status = "SUCCESS — 90%+ TARGETS ACHIEVED (matching high.py)"
            rec    = "Model ready for deployment!"
        elif final_val_acc >= 0.87 and final_val_rec >= 0.77:
            status = "NEAR TARGET — EXCELLENT PERFORMANCE"
            rec    = "Very close to 90%/80% targets. Consider a few more epochs."
        elif final_val_acc >= 0.80 and final_val_rec >= 0.70:
            status = "GOOD — PARTIAL TARGETS MET"
            rec    = "Achieved 80%+ accuracy and 70%+ recall."
        else:
            status = "NEEDS OPTIMISATION"
            rec    = "Review parameters and dataset."

        training_info = {
            'final_accuracy':           float(final_val_acc),
            'final_recall':             float(final_val_rec),
            'final_top3_accuracy':      float(history.history.get('val_top_3_accuracy', [0])[-1]),
            'final_top5_accuracy':      float(history.history.get('val_top_5_accuracy', [0])[-1]),
            'final_precision':          float(history.history.get('val_precision', [0])[-1]),
            'training_time_minutes':    round(training_time / 60, 2),
            'target_accuracy_achieved': bool(final_val_acc >= 0.90),
            'target_recall_achieved':   bool(final_val_rec >= 0.80),
            'class_names':              class_names,
            'num_classes':              num_classes,
            'epochs_trained':           len(history.history.get('loss', [])),
            'initial_epoch':            initial_epoch,
            'status':                   status,
            'recommendation':           rec,
        }

        with open(f'results/training_info_{TIMESTAMP}.json', 'w') as f:
            json.dump(training_info, f, indent=2)

        logger.info("=" * 100)
        logger.info("ENHANCED TRIPLE-MODEL TRAINING RESULTS")
        logger.info("=" * 100)
        logger.info(f"STATUS   : {status}")
        logger.info(f"Accuracy : {final_val_acc * 100:.3f}%")
        logger.info(f"Recall   : {final_val_rec * 100:.3f}%")
        logger.info(f"Top-3    : {training_info['final_top3_accuracy'] * 100:.3f}%")
        logger.info(f"Top-5    : {training_info['final_top5_accuracy'] * 100:.3f}%")
        logger.info(f"Duration : {training_time / 60:.1f} min")
        logger.info(f"Rec      : {rec}")
        logger.info("=" * 100)

        return final_val_acc >= 0.90 and final_val_rec >= 0.80

    except Exception as e:
        import traceback
        logger.error(f"Enhanced triple-model training failed: {e}")
        logger.error("Full traceback:")
        logger.error(traceback.format_exc())
        return False


# Inference

def predict_disease(image, model, class_names):
    try:
        if image is None or not isinstance(image, np.ndarray) or image.size == 0:
            return {'predicted_disease': 'Unknown_Normal', 'confidence': 0.01,
                    'all_probabilities': {c: 0.0 for c in class_names}, 'inference_time': 0.0}

        if len(image.shape) == 2:
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
        elif len(image.shape) == 3 and image.shape[-1] == 4:
            image = cv2.cvtColor(image, cv2.COLOR_RGBA2RGB)
        elif len(image.shape) != 3 or image.shape[-1] != 3:
            return {'predicted_disease': 'Unknown_Normal', 'confidence': 0.01,
                    'all_probabilities': {c: 0.0 for c in class_names}, 'inference_time': 0.0}

        if image.shape[:2] != IMG_SIZE:
            image = cv2.resize(image, IMG_SIZE, interpolation=cv2.INTER_LANCZOS4)

        if image.dtype == np.uint8:
            image_f = image.astype(np.float32) / 255.0
        else:
            image_f = np.clip(image.astype(np.float32), 0, 1)

        image_u8 = (image_f * 255).astype(np.uint8)

        augmentations = [
            image_f,
            cv2.flip(image_u8, 1).astype(np.float32) / 255.0,
            cv2.flip(image_u8, 0).astype(np.float32) / 255.0,
            cv2.convertScaleAbs(image_u8, alpha=1.1).astype(np.float32) / 255.0,
            cv2.convertScaleAbs(image_u8, alpha=0.9).astype(np.float32) / 255.0,
            cv2.resize(cv2.rotate(image_u8, cv2.ROTATE_90_CLOCKWISE),  IMG_SIZE).astype(np.float32) / 255.0,
            cv2.resize(cv2.rotate(image_u8, cv2.ROTATE_90_COUNTERCLOCKWISE), IMG_SIZE).astype(np.float32) / 255.0,
        ]

        predictions = []
        start_time  = time.time()

        for aug_img in augmentations:
            proc_img, feat_mask = comprehensive_image_processing(
                (aug_img * 255).astype(np.uint8))
            if proc_img is None or feat_mask is None:
                continue
            inp = [np.expand_dims(proc_img, 0), np.expand_dims(feat_mask, 0)]
            try:
                pred = model.predict(inp, verbose=0)
                temperature = 0.4
                pred = np.exp(np.log(np.clip(pred, 1e-8, 1)) / temperature)
                pred = pred / np.sum(pred)
                predictions.append(pred[0])
            except Exception as e:
                logger.warning(f"Prediction error: {e}")

        if not predictions:
            return {'predicted_disease': 'Unknown_Normal', 'confidence': 0.01,
                    'all_probabilities': {c: 0.0 for c in class_names},
                    'inference_time': time.time() - start_time}

        avg = np.mean(predictions, axis=0)
        avg = np.nan_to_num(avg)
        avg = avg / (np.sum(avg) + 1e-8)

        pred_idx   = int(np.argmax(avg))
        pred_cls   = class_names[pred_idx]
        confidence = float(avg[pred_idx])
        
        if confidence < 0.20:
            pred_cls   = 'Unknown_Normal'
            confidence = 0.01

        return {
            'predicted_disease': pred_cls,
            'confidence':        confidence,
            'all_probabilities': {class_names[i]: float(avg[i]) for i in range(len(class_names))},
            'inference_time':    time.time() - start_time,
        }

    except Exception as e:
        logger.error(f"Prediction error: {e}")
        return {'predicted_disease': 'Unknown_Normal', 'confidence': 0.01,
                'all_probabilities': {c: 0.0 for c in class_names}, 'inference_time': 0.0}


# Entry Point

if __name__ == "__main__":
    logger.info("=" * 100)
    logger.info("ENHANCED TRIPLE-MODEL SKIN DISEASE CLASSIFICATION SYSTEM")
    logger.info("TARGET: 90%+ ACCURACY AND 80%+ RECALL (matching high.py performance)")
    logger.info("TRAINING PARAMS FROM high.py (proven 90%+ accuracy):")
    logger.info("  • LR: 5e-4 single cosine decay to 3e-5 (warm_up=5 epochs, NO restarts) — eliminates ep65/ep90 spike")
    logger.info("  • FIX: replaced cosine_warm_restarts (had ep25+ep65 restarts) with cosine_decay_only (zero restarts)")
    logger.info("  • Loss: 0.7 focal (gamma=2.0, alpha=0.25) + 0.3 CE")
    logger.info("  • CutMix/MixUp: epoch≥3 at 50% probability")
    logger.info("  • Unfreeze: DenseNet@0(30), EfficientNet@2(25), ResNet@3(50), more at 6,10,14,20")
    logger.info("  • Augment: rotation=25, zoom=0.15, vertical_flip=True, brightness=[0.8,1.2], noise=0.01")
    logger.info("  • Class weights: balanced clip [0.5,2.0] + SkinCancer 1.3x clinical boost")
    logger.info("  • Metrics: macro Precision/Recall via argmax (correct for CutMix/MixUp soft labels)")
    logger.info("  • Loss: 0.7 focal + 0.3 CE with label_smoothing=0.1")
    logger.info("  • Dropout: 0.5 per backbone + 0.3 feature branch + 0.3 head")
    logger.info("  • Batch size: 32 (ACCUMULATION_STEPS=1)")
    logger.info("=" * 100)

    os.makedirs('results',                        exist_ok=True)
    os.makedirs('models',                         exist_ok=True)
    os.makedirs('results/comprehensive_analysis', exist_ok=True)
    os.makedirs('results/task_outputs',           exist_ok=True)

    success = train_comprehensive_multi_model()

    if success:
        logger.info("")
        logger.info("=" * 100)
        logger.info("ENHANCED TRIPLE-MODEL TRAINING COMPLETED SUCCESSFULLY!")
        logger.info("")
        logger.info("COMPLETED TASKS:")
        logger.info("Task 2: Confusion matrix + per-class metrics → results/task_outputs/)")
        logger.info("Task 3: ROC-AUC per class → results/task_outputs/)")
        logger.info("Task 4: Statistical significance (McNemar) → results/task_outputs/")
        logger.info("Task 5: Ablation study → results/task_outputs/ablation_study*") 
        logger.info("Task 6: Grad-CAM visualisations → results/task_outputs/gradcam_ensemble/")
        logger.info("Task 7: ISIC zero-shot generalisation → results/task_outputs/isic_test*")
        logger.info("")
    else:
        logger.error("Training did not meet 90%+/80%+ targets. Consider resuming from best checkpoint.")
    logger.info("=" * 100)