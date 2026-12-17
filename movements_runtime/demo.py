"""GUI-independent inputs, inference and durable inspection job records.

Torch and OpenCV are imported only for live inference, so replay needs Pillow
and the Python standard library only. All engine methods run on one worker.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import re
import time
import uuid
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
COLORS = {0: '#FFB45C', 1: '#44D9BC', 2: '#C6A0FF', 3: '#72AFFF'}
EXTENSIONS = {'.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff'}


def write_json(path, data):
    path = Path(path)
    temporary = path.with_name(path.name + '.' + uuid.uuid4().hex[:8] + '.tmp')
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding='utf-8')
    # Network drives and Windows readers can hold a short-lived replacement lock.
    for attempt in range(7):
        try:
            temporary.replace(path)
            return
        except PermissionError:
            if attempt == 6:
                raise
            time.sleep(.02 * 2**attempt)


def relative(path, root=ROOT):
    try:
        return Path(path).resolve().relative_to(Path(root).resolve()).as_posix()
    except ValueError:
        return str(Path(path).resolve())


@dataclass(frozen=True)
class Sample:
    sample_id: str
    image: str
    image_sha256: str = ''

    def path(self, root=ROOT):
        path = Path(self.image)
        return path if path.is_absolute() else Path(root) / path


def original_samples(samples):
    """Exclude the project's Gaussian copies, named <original>_gn<number>."""
    result = [s for s in samples if not re.search(r'_gn\d+$', Path(s.image).stem, re.IGNORECASE)]
    if not result:
        raise ValueError('증강본(_gn번호)을 제외한 원본 이미지가 없습니다.')
    return result


def load_manifest(root=ROOT):
    path = Path(root) / 'data/selected_manifest.jsonl'
    rows = [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]
    samples = [Sample(row['sample_id'], row['image'], row.get('image_sha256', '')) for row in rows]
    if not samples or len({s.sample_id for s in samples}) != len(samples):
        raise ValueError('이미지 목록이 비어 있거나 sample_id가 중복됩니다.')
    return samples


def load_folder(folder, recursive=True):
    folder = Path(folder).resolve()
    paths = folder.rglob('*') if recursive else folder.glob('*')
    files = [p for p in paths if p.is_file() and p.suffix.lower() in EXTENSIONS]
    def key(path):
        return [(0, int(part)) if part.isdigit() else (1, part.casefold())
                for part in re.split(r'(\d+)', path.relative_to(folder).as_posix())]
    files.sort(key=lambda p: (key(p), p.as_posix()))
    if not files:
        raise ValueError('선택한 폴더에 지원하는 이미지가 없습니다.')
    return [Sample(p.relative_to(folder).as_posix(), str(p)) for p in files]


def save_input_list(path, samples, root=ROOT):
    write_json(path, {'schema': 1, 'root_hint': str(root),
                     'samples': [asdict(s) for s in samples]})


def load_input_list(path):
    path = Path(path)
    content = path.read_text(encoding='utf-8-sig')
    if path.suffix.lower() == '.jsonl':
        rows = [json.loads(line) for line in content.splitlines() if line.strip()]
    else:
        data = json.loads(content)
        rows = data['samples'] if isinstance(data, dict) else data
    result = []
    for row in rows:
        sample = Sample(row['sample_id'], row['image'], row.get('image_sha256', ''))
        if not isinstance(sample.sample_id, str) or not sample.sample_id.strip():
            raise ValueError('sample_id가 비어 있습니다.')
        if not isinstance(sample.image, str) or not sample.image.strip():
            raise ValueError('이미지 경로가 비어 있습니다.')
        result.append(sample)
    if not result or len({s.sample_id for s in result}) != len(result):
        raise ValueError('목록이 비어 있거나 sample_id가 중복됩니다.')
    return result


# Older saved JSON input lists remain readable; presentation fields are ignored.
save_playlist = save_input_list
load_playlist = load_input_list


def load_replay(path, root=ROOT):
    records = {}
    samples = []
    for line in Path(path).read_text(encoding='utf-8').splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        sid = row['sample_id']
        if sid in records:
            raise ValueError('저장 결과에 중복 sample_id가 있습니다: ' + sid)
        if not isinstance(row.get('predictions'), list):
            raise ValueError('predictions 배열이 없는 저장 결과입니다.')
        records[sid] = row
        samples.append(Sample(sid, row['image']))
    if not samples:
        raise ValueError('저장 결과가 비어 있습니다.')
    return samples, records


@dataclass(frozen=True)
class Config:
    device: str = '0'
    conf: float = .25
    nms_iou: float = .5
    imgsz: int = 512

    def validate(self):
        if not (0 <= self.conf <= 1 and 0 <= self.nms_iou <= 1):
            raise ValueError('Confidence와 NMS IoU는 0~1이어야 합니다.')
        if self.imgsz <= 0 or self.imgsz % 32:
            raise ValueError('입력 크기는 양의 32 배수여야 합니다.')
        if self.device != 'cpu' and not self.device.isdigit():
            raise ValueError('장치는 cpu 또는 CUDA 번호(예: 0)를 입력하세요.')


@dataclass
class Frame:
    sample: Sample
    image: Image.Image
    predictions: list
    model_forward_ms: float | None = None
    pipeline_ms: float | None = None


class LiveEngine:
    def __init__(self, config, root=ROOT):
        self.config, self.root = config, Path(root)

    def prepare(self):
        self.config.validate()
        import cv2
        import torch
        from check_runtime import check
        from .model import load_model
        cv2.setNumThreads(1)
        torch.set_num_threads(4)
        self.runtime = check(self.config.device)
        self.device = torch.device(self.runtime['device'])
        self.model = load_model(self.root, self.device)
        self.stride = int(self.model.model[-1].stride.max())
        if self.config.imgsz % self.stride:
            raise ValueError('입력 크기가 모델 stride의 배수가 아닙니다.')
        with torch.inference_mode():
            warm = torch.zeros(1, 3, self.config.imgsz, self.config.imgsz, device=self.device)
            for _ in range(3):
                self.model(warm)
        if self.device.type == 'cuda':
            torch.cuda.synchronize(self.device)
        return self.runtime

    def predict(self, sample):
        import cv2
        import torch
        from .model import read_image, preprocess, detections
        path = sample.path(self.root)
        if sample.image_sha256 and hashlib.sha256(path.read_bytes()).hexdigest() != sample.image_sha256:
            raise ValueError('이미지 체크섬이 다릅니다: ' + str(path))
        started = time.perf_counter()
        image = read_image(path)
        tensor = preprocess(image, self.device, self.config.imgsz, self.stride)
        if self.device.type == 'cuda':
            torch.cuda.synchronize(self.device)
        before = time.perf_counter()
        with torch.inference_mode():
            raw = self.model(tensor)
        if self.device.type == 'cuda':
            torch.cuda.synchronize(self.device)
        forward_ms = 1000*(time.perf_counter()-before)
        with torch.inference_mode():
            decoded = detections(raw, tensor.shape[2:], image.shape, self.config.conf, self.config.nms_iou)
        if self.device.type == 'cuda':
            torch.cuda.synchronize(self.device)
        predictions = [{'bbox_xyxy': row[:4], 'confidence': row[4], 'class_id': int(row[5])}
                       for row in decoded.cpu().tolist()]
        pipeline_ms = 1000*(time.perf_counter()-started)
        rgb = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        return Frame(sample, rgb, predictions, forward_ms, pipeline_ms)


class ReplayEngine:
    def __init__(self, records, source, root=ROOT):
        self.records, self.source, self.root = records, Path(source), Path(root)

    def prepare(self):
        return {'device': None, 'gpu': None, 'replay_source': str(self.source),
                'source_sha256': hashlib.sha256(self.source.read_bytes()).hexdigest()}

    def predict(self, sample):
        row = self.records[sample.sample_id]
        with Image.open(sample.path(self.root)) as image:
            rgb = image.convert('RGB')
        if rgb.size != (row['width'], row['height']):
            raise ValueError('저장 결과와 입력 이미지의 크기가 다릅니다: ' + sample.sample_id)
        for pred in row['predictions']:
            values = [*pred['bbox_xyxy'], pred['confidence']]
            if len(pred['bbox_xyxy']) != 4 or not all(math.isfinite(v) for v in values):
                raise ValueError('유효하지 않은 예측 좌표입니다.')
            if pred['class_id'] not in COLORS or not 0 <= pred['confidence'] <= 1:
                raise ValueError('유효하지 않은 클래스 또는 신뢰도입니다.')
        # Deliberately omit historical timings: replay is not current inference.
        return Frame(sample, rgb, row['predictions'])


class Recorder:
    def __init__(self, root, samples, config, mode, runtime, base=None, input_policy=None):
        root = Path(root)
        base = Path(base) if base else root/'outputs'
        self.path = base/('inspection_'+datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')+'_'+uuid.uuid4().hex[:6])
        self.path.mkdir(parents=True, exist_ok=False)
        self.rows, self.seen = [], set()
        self.stream = (self.path/'predictions.jsonl').open('w', encoding='utf-8')
        self.started = time.perf_counter()
        metadata = json.loads((root/'weights/model.json').read_text(encoding='utf-8'))
        self.names = {int(k): v for k, v in metadata['names'].items()}
        self.info = {'status': 'running', 'mode': mode, 'model': metadata['model'],
                     'training_lambda': metadata['training_lambda'],
                     'checkpoint_sha256': metadata['tensor_checkpoint_sha256'] if mode == 'live' else None,
                     'expected_images': len(samples), 'processed_images': 0,
                     'empty_images': 0, 'images_with_detections': 0,
                     'settings': asdict(config) if mode == 'live' else None,
                     'input_policy': input_policy,
                     'runtime': runtime, 'started_at_utc': datetime.now(timezone.utc).isoformat(),
                     'dataset_scope': 'Configured input collection; no ground-truth accuracy evaluation is performed by this interface.',
                     'timing_note': 'Model/pipeline measurements exclude drawing and writes. Session time includes loading and operator pauses. Saved-result review has no current inference timing.',
                     'total_detections': 0,
                     'output': str(self.path)}
        save_input_list(self.path/'run_manifest.json', samples, root)
        write_json(self.path/'performance.json', self.info)

    def add(self, frame):
        if frame.sample.sample_id in self.seen:
            return
        self.seen.add(frame.sample.sample_id)
        width, height = frame.image.size
        row = {'sample_id': frame.sample.sample_id, 'image': frame.sample.image,
               'width': width, 'height': height, 'predictions': frame.predictions,
               'model_forward_ms': frame.model_forward_ms, 'pipeline_ms': frame.pipeline_ms}
        self.stream.write(json.dumps(row, ensure_ascii=False)+'\n')
        self.stream.flush()
        self.rows.append(row)
        self.info.update(processed_images=len(self.rows), session_seconds=time.perf_counter()-self.started,
                         empty_images=self.info['empty_images']+int(not frame.predictions),
                         images_with_detections=self.info['images_with_detections']+int(bool(frame.predictions)),
                         total_detections=self.info['total_detections']+len(frame.predictions))
        write_json(self.path/'performance.json', self.info)

    def finish(self, status, error=None):
        self.stream.close()
        self.info.update(status=status, error=error, session_seconds=time.perf_counter()-self.started,
                         finished_at_utc=datetime.now(timezone.utc).isoformat(),
                         total_detections=sum(len(r['predictions']) for r in self.rows))
        for name in ('model_forward_ms', 'pipeline_ms'):
            values = [r[name] for r in self.rows if r[name] is not None]
            self.info[name] = {'mean': sum(values)/len(values), 'count': len(values)} if values else None
        write_json(self.path/'performance.json', self.info)
        with (self.path/'per_image.csv').open('w', encoding='utf-8-sig', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=['sample_id', 'image', 'detections', 'model_forward_ms', 'pipeline_ms'])
            writer.writeheader()
            for row in self.rows:
                writer.writerow({key: len(row['predictions']) if key == 'detections' else row[key]
                                 for key in writer.fieldnames})
        with (self.path/'detections.csv').open('w', encoding='utf-8-sig', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=['sample_id', 'image', 'class_id', 'class_name',
                                                       'confidence', 'x1', 'y1', 'x2', 'y2'])
            writer.writeheader()
            for row in self.rows:
                for pred in row['predictions']:
                    writer.writerow({'sample_id': row['sample_id'], 'image': row['image'],
                                     'class_id': pred['class_id'], 'class_name': self.names[pred['class_id']],
                                     'confidence': pred['confidence'],
                                     **dict(zip(('x1', 'y1', 'x2', 'y2'), pred['bbox_xyxy']))})
        return self.info
