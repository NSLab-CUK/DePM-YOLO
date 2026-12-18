"""Shared inspection job controller and optional display-free HTTP interface."""
from __future__ import annotations
from collections import Counter
from dataclasses import asdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
import json
import math
from pathlib import Path
from types import SimpleNamespace
import random
import re
import secrets
import threading
import time
import traceback
from urllib.parse import parse_qs, urlsplit
from PIL import Image
from .demo import (ROOT, Config, LiveEngine, Recorder, ReplayEngine,
                   load_folder, load_manifest, load_input_list, load_replay, original_samples, write_json)

from .review_log import ReviewLog, STATES


EXPORT_NAMES = ('detections.csv', 'per_image.csv', 'per_image_metrics.csv', 'predictions.jsonl',
                'run_manifest.json', 'performance.json', 'gui_error.log')


BSCAN_NAME = re.compile(r"(?P<family>.+)[_-]BSCAN[_-]?(?P<section>[0-9]+)", re.IGNORECASE)


class BrowserSession:
    """One sequential analysis job; result inspection never moves its cursor."""
    def __init__(self, args, root=ROOT, output_base=None):
        self.root, self.args, self.output_base = Path(root), args, output_base
        self.condition = threading.Condition(threading.RLock())
        self.samples, self.all_samples, self.records = [], [], {}
        self.demo = bool(getattr(args, "demo", False))
        self.source_count, self.excluded_augmented, self.shuffle_seed = 0, 0, None
        self.mode, self.source = 'live', ''
        self.active = self.paused = self.stopping = self.closed = False
        self.worker = None
        self.run_id = self.revision = self.index = 0
        self.processing_index = -1
        self.current, self.history = None, {}
        self.follow_latest = True
        self.runtime, self.output, self.error = {}, '', ''
        self.phase, self.title, self.caption = 'idle', '분석 대기', '입력을 확인하고 분석을 시작하세요.'
        self.started = self.finished_elapsed = None
        self.total_detections = 0
        self.empty_images = 0
        self.class_counts = {str(i): 0 for i in range(4)}
        self.config = Config(device=args.device, conf=getattr(args, 'conf', .25))
        self.config.validate()
        model_metadata = json.loads((self.root/'weights/model.json').read_text(encoding='utf-8'))
        self.names = model_metadata['names']
        self.model = "DePM-YOLO"
        input_list = getattr(args, 'input_list', None) or getattr(args, 'playlist', None)
        source = 'replay' if args.replay else ('input_list' if input_list else ('folder' if args.folder else 'manifest'))
        self.configure(source, str(args.replay or input_list or args.folder or ''))

    def _reset(self):
        self.current, self.history = None, {}
        self.runtime, self.output, self.error = {}, '', ''
        self.index, self.processing_index = 0, -1
        self.phase, self.title = 'idle', '분석 대기'
        self.caption = '입력을 확인하고 분석을 시작하세요.'
        self.review_log = None
        self.order = "input"
        self.shuffle_seed = None
        self.started = self.finished_elapsed = None
        self.total_detections = 0
        self.empty_images = 0
        self.class_counts = {str(i): 0 for i in range(4)}
        self.follow_latest = True
        self.run_id += 1
        self.revision += 1

    @staticmethod
    def _saved_row(row):
        if int(row['width']) <= 0 or int(row['height']) <= 0:
            raise ValueError('저장 결과의 이미지 크기가 유효하지 않습니다.')
        for pred in row['predictions']:
            box = pred['bbox_xyxy']
            if len(box) != 4 or not all(math.isfinite(v) for v in [*box, pred['confidence']]):
                raise ValueError('저장 결과의 좌표가 유효하지 않습니다.')
            if pred['class_id'] not in range(4) or not 0 <= pred['confidence'] <= 1 or box[2] < box[0] or box[3] < box[1]:
                raise ValueError('저장 결과의 클래스 또는 점수가 유효하지 않습니다.')
        return {'sample_id': row['sample_id'], 'width': row['width'], 'height': row['height'],
                'predictions': row['predictions'], 'model_forward_ms': None, 'pipeline_ms': None}

    def configure(self, source, path=''):
        with self.condition:
            if self.active or (self.worker and self.worker.is_alive()):
                raise ValueError('현재 작업을 정지하고 저장이 끝난 뒤 입력을 변경하세요.')
            if source == 'replay':
                samples, records = load_replay(path, self.root)
                mode, origin = 'replay', str(Path(path).resolve())
            elif source == 'folder':
                samples, records, mode, origin = load_folder(path), {}, 'live', str(Path(path).resolve())
                rows = {}
            elif source in ('input_list', 'playlist'):
                samples, records, mode, origin = load_input_list(path), {}, 'live', str(Path(path).resolve())
                rows = {}
            elif source == 'manifest':
                samples, records, mode, origin = load_manifest(self.root), {}, 'live', 'data/selected_manifest.jsonl'
                rows = {}
            else:
                raise ValueError('지원하지 않는 입력 형식입니다.')
            source_count = len(samples)
            if mode == 'live':
                samples = original_samples(samples)
            if mode == 'replay':
                records = {s.sample_id: records[s.sample_id] for s in samples}
                rows = {i: self._saved_row(records[s.sample_id]) for i, s in enumerate(samples)}
            review_log = ReviewLog(Path(origin)) if mode == 'replay' and not self.demo else None
            self.samples, self.all_samples = list(samples), list(samples)
            self._index_scan_sections()
            self.source_count, self.excluded_augmented = source_count, source_count-len(samples)
            self.records, self.mode, self.source = records, mode, origin
            self._reset()
            if mode == 'replay':
                self.history = rows
                self.review_log = review_log
                self.empty_images = sum(not row['predictions'] for row in rows.values())
                self.index = next((i for i, row in rows.items() if row['predictions']), 0)
                self.current = rows[self.index] if rows[self.index]['predictions'] else None
                self.output = str(Path(origin).parent)
                self.phase, self.title = 'review', '저장 결과 조회'
                self.caption = '저장된 예측을 조회할 수 있습니다.'
                self.total_detections = sum(len(r['predictions']) for r in rows.values())
                for row in rows.values():
                    for pred in row['predictions']:
                        self.class_counts[str(pred['class_id'])] += 1

    def _index_scan_sections(self):
        groups = {}
        for index, sample in enumerate(self.samples):
            path = Path(sample.image)
            match = BSCAN_NAME.fullmatch(path.stem)
            if not match:
                continue
            key = (path.parent, match['family'])
            groups.setdefault(key, []).append((int(match['section']), index))

        self.scan_at = {}
        for (_, family), group in groups.items():
            counts = Counter(section for section, _ in group)
            sections = [
                {'index': index, 'label': (f'BSCAN_{section}' if counts[section] == 1
                                           else Path(self.samples[index].image).name)}
                for section, index in sorted(group)
            ]
            context = {'family': family, 'sections': sections}
            for _, index in group:
                self.scan_at[index] = context

    def state(self):
        with self.condition:
            sample = self.samples[self.index]
            elapsed = self.finished_elapsed if self.finished_elapsed is not None else (time.monotonic()-self.started if self.started is not None else None)
            exports = [name for name in EXPORT_NAMES if self.output and (Path(self.output)/name).is_file()]
            if self.phase == 'review' and Path(self.source).name != 'predictions.jsonl':
                exports = ['predictions.jsonl']
            if self.review_log and self.history:
                exports.append('review_queue.csv')
            visible = self._visible_indices()
            displayable = bool(self.current and (self.current['predictions'] or not self.follow_latest)) or (
                self.index not in self.history and (self.phase == 'idle' or not self.follow_latest))
            review_counts = dict.fromkeys(STATES, 0)
            if self.review_log:
                for index in self.history:
                    review_counts[self.review_log.latest(self.samples[index].sample_id)['status']] += 1
            model = self.model if self.mode == 'live' or self.demo else '저장된 예측'
            return {'run_id': self.run_id, 'revision': self.revision, 'active': self.active,
                    'paused': self.paused, 'phase': self.phase, 'title': self.title, 'caption': self.caption,
                    'mode': self.mode, 'index': self.index, 'processing_index': self.processing_index,
                    'total': len(self.samples), 'available': len(visible), 'processed': len(self.history),
                    'empty_images': self.empty_images, 'displayed_images': len(self.history)-self.empty_images,
                    'displayable': displayable,
                    'source_count': self.source_count, 'excluded_augmented': self.excluded_augmented,
                    'originals_only': self.mode == 'live', 'shuffle_seed': self.shuffle_seed,
                    'sample_id': sample.sample_id, 'filename': Path(sample.image).name, 'source': self.source,
                    'frame': self.current, 'scan': self.scan_at.get(self.index), 'runtime': dict(self.runtime),
                    'output': self.output, 'error': self.error,
                    'elapsed_seconds': elapsed, 'total_detections': self.total_detections,
                    'class_counts': dict(self.class_counts), 'follow_latest': self.follow_latest,
                    'can_previous': any(i < self.index for i in visible),
                    'can_next': any(i > self.index for i in visible),
                    'settings': asdict(self.config), 'names': self.names,
                    'exports': exports if not self.active else [], 'order': self.order, 'model': model,
                    'reviewable': bool(self.review_log and self.index in self.history),
                    'review': self.review_log.latest(sample.sample_id) if self.review_log else None,
                    'review_counts': review_counts}

    def image(self, run_id, index):
        with self.condition:
            if run_id != self.run_id or not 0 <= index < len(self.samples):
                raise ValueError('입력이 변경되었습니다. 최신 화면에서 다시 요청하세요.')
            path = self.samples[index].path(self.root)
            expected_size = ((self.records[self.samples[index].sample_id]['width'],
                              self.records[self.samples[index].sample_id]['height'])
                             if self.mode == 'replay' else None)
        with Image.open(path) as source:
            if expected_size and source.size != expected_size:
                raise ValueError('저장 결과와 입력 이미지의 크기가 다릅니다.')
            image = source.convert('RGB')
        buffer = BytesIO()
        image.save(buffer, format='PNG')
        return buffer.getvalue()

    def _visible_indices(self):
        return [i for i in range(len(self.samples)) if i not in self.history or self.history[i]['predictions']]

    def input_samples(self, include_empty=False):
        with self.condition:
            return list(self.samples) if include_empty else [self.samples[i] for i in self._visible_indices()]

    def items(self, query='', offset=0, limit=100, scope='visible'):
        with self.condition:
            if offset < 0 or not 1 <= limit <= 200:
                raise ValueError('잘못된 조회 범위입니다.')
            if scope not in {'visible', 'all', 'zero', *STATES}:
                raise ValueError('지원하지 않는 목록 필터입니다.')
            query = query.casefold()
            candidates = self._visible_indices() if scope == 'visible' else range(len(self.samples))
            indices = []
            for i in candidates:
                sample = self.samples[i]
                if query not in sample.sample_id.casefold() and query not in Path(sample.image).name.casefold():
                    continue
                if scope == 'zero' and (i not in self.history or self.history[i]['predictions']):
                    continue
                if scope in STATES and (not self.review_log or i not in self.history or
                                       self.review_log.latest(sample.sample_id)['status'] != scope):
                    continue
                indices.append(i)
            return {'run_id': self.run_id, 'total': len(indices), 'offset': offset,
                    'items': [{'index': i, 'sample_id': self.samples[i].sample_id,
                               'filename': Path(self.samples[i].image).name, 'processed': i in self.history,
                               'detections': len(self.history[i]['predictions']) if i in self.history else None,
                               'review_status': self.review_log.latest(self.samples[i].sample_id)['status']
                               if self.review_log and i in self.history else None}
                              for i in indices[offset:offset+limit]]}

    def export(self, name, run_id):
        with self.condition:
            if run_id != self.run_id or self.active or not self.output:
                raise ValueError('완료된 현재 작업의 결과만 다운로드할 수 있습니다.')
            if name == 'review_queue.csv' and self.review_log and self.history:
                return self.review_log.export(self.samples, self.history)
            if (name not in EXPORT_NAMES or
                    (self.phase == 'review' and Path(self.source).name != 'predictions.jsonl' and name != 'predictions.jsonl')):
                raise ValueError('지원하지 않는 결과 파일입니다.')
            path = (Path(self.source) if self.phase == 'review' and name == 'predictions.jsonl'
                    else Path(self.output)/name)
            return path.read_bytes()

    def save_review(self, data):
        with self.condition:
            if data['run_id'] != self.run_id or self.review_log is None:
                raise ValueError('현재 작업을 다시 선택하세요.')
            index = int(data['index'])
            if index not in self.history or self.samples[index].sample_id != data['sample_id']:
                raise ValueError('분석이 완료된 이미지를 선택하세요.')
            for key in ('status', 'operator', 'note'):
                if not isinstance(data[key], str):
                    raise ValueError('검토 기록 형식이 유효하지 않습니다.')
            self.review_log.save(data['sample_id'], int(data['version']), data['status'], data['operator'], data['note'])

    def start(self, options):
        with self.condition:
            if self.active or (self.worker and self.worker.is_alive()):
                raise ValueError('현재 작업이 마무리되는 중입니다.')
            config = Config(str(options.get('device', self.args.device)), float(options.get('conf', .25)),
                            float(options.get('nms_iou', .5)), int(options.get('imgsz', 512)))
            config.validate()
            mode = 'live' if options.get('force_live') else self.mode
            order = options.get('order', 'random')
            if order not in ('random', 'input'):
                raise ValueError('분석 순서를 선택하세요.')
            samples = original_samples(self.all_samples) if mode == 'live' else list(self.all_samples)
            self.mode = mode
            self._reset()
            self.samples = samples
            if self.mode == 'live':
                self.excluded_augmented = self.source_count-len(samples)
                self.order = order
                if order == 'random':
                    self.shuffle_seed = secrets.randbits(64)
                    random.Random(self.shuffle_seed).shuffle(self.samples)
            self._index_scan_sections()
            self.config = config
            self.active, self.paused, self.stopping = True, False, False
            self.started = time.monotonic()
            self.phase, self.title = 'preparing', '모델 준비 중' if self.mode == 'live' else '결과 확인 중'
            self.worker = threading.Thread(target=self._run, args=(config,), daemon=True, name='m3-inspection')
            self.worker.start()

    def _view(self, index, include_empty=False):
        if not 0 <= index < len(self.samples):
            raise ValueError('이미지 번호가 입력 범위를 벗어났습니다.')
        if not include_empty and index in self.history and not self.history[index]['predictions']:
            raise ValueError('검출이 없는 이미지는 표시 목록에서 제외됩니다.')
        self.index, self.current = index, self.history.get(index)
        self.revision += 1

    def action(self, name, index=None, run_id=None):
        with self.condition:
            if run_id is not None and run_id != self.run_id:
                raise ValueError('입력이 변경되었습니다. 목록을 다시 열어 주세요.')
            if name == 'pause':
                if self.active:
                    self.paused = not self.paused
            elif name == 'stop':
                self.stopping, self.paused = True, False
            elif name == 'follow':
                self.follow_latest = True
                detected = [i for i, row in self.history.items() if row['predictions']]
                if detected:
                    self._view(max(detected))
                else:
                    self.current = None
                    self.revision += 1
            elif name in ('next', 'previous', 'review', 'inspect'):
                if name in ('review', 'inspect'):
                    target = int(index)
                else:
                    candidates = [i for i in self._visible_indices()
                                  if (i > self.index if name == 'next' else i < self.index)]
                    if not candidates:
                        raise ValueError('조회할 이미지가 없습니다.')
                    target = min(candidates) if name == 'next' else max(candidates)
                self._view(target, include_empty=name == 'inspect')
                self.follow_latest = False
            else:
                raise ValueError('지원하지 않는 조작입니다.')
            self.condition.notify_all()

    def _run(self, config):
        recorder = None
        try:
            recorder = Recorder(self.root, self.samples, config, self.mode, {}, self.output_base,
                                input_policy={'originals_only': self.mode == 'live', 'source_images': self.source_count,
                                              'excluded_augmented': self.excluded_augmented,
                                              'augmentation_rule': r'_gn\d+$',
                                              'hide_empty_results': True,
                                              'order': self.order if self.mode == 'live' else 'saved',
                                              'shuffle_seed': self.shuffle_seed})
            with self.condition:
                self.output = str(recorder.path)
                self.review_log = ReviewLog(recorder.path/'predictions.jsonl', load=False) if not self.demo else None
            engine = LiveEngine(config, self.root) if self.mode == 'live' else ReplayEngine(self.records, self.source, self.root)
            runtime = engine.prepare()
            recorder.info.update(runtime=runtime, input_source=self.source, interface='inspection',
                                 display_note='Zero-detection results are available in the review queue. Automatic following shows detections. Review does not move the processing cursor.')
            write_json(recorder.path/'performance.json', recorder.info)
            with self.condition:
                self.runtime = runtime
                self.phase, self.title = 'running', '분석 중'
            for index, sample in enumerate(self.samples):
                with self.condition:
                    while self.paused and not self.stopping and not self.closed:
                        self.condition.wait(.2)
                    if self.stopping or self.closed:
                        break
                    self.processing_index = index
                frame = engine.predict(sample)
                recorder.add(frame)
                row = {'sample_id': sample.sample_id, 'width': frame.image.width, 'height': frame.image.height,
                       'predictions': frame.predictions, 'model_forward_ms': frame.model_forward_ms,
                       'pipeline_ms': frame.pipeline_ms}
                with self.condition:
                    self.history[index] = row
                    self.empty_images += not frame.predictions
                    self.total_detections += len(frame.predictions)
                    for pred in frame.predictions:
                        self.class_counts[str(pred['class_id'])] += 1
                    if not self.follow_latest and self.index == index:
                        self._view(index, include_empty=True)
                    elif frame.predictions and self.follow_latest:
                        self._view(index)
                    elif not frame.predictions and self.index == index:
                        detected = [i for i, r in self.history.items() if r['predictions']]
                        self.current = None
                        if detected:
                            self._view(max(detected))
                        else:
                            self.revision += 1
                    self.caption = f'분석 {len(self.history):,} / {len(self.samples):,}장 · 검출 0개 {self.empty_images:,}장 제외'
            status = ('interrupted' if self.closed else 'stopped') if self.stopping or self.closed else 'complete'
            recorder.finish(status)
            with self.condition:
                self.phase = status
                self.title = '분석 완료' if status == 'complete' else '작업 중지'
                self.caption = f'표시 {len(self.history)-self.empty_images:,}장 · 검출 0개 {self.empty_images:,}장 제외 · 결과 저장 완료'
        except Exception as error:
            detail = traceback.format_exc()
            print(detail, flush=True)
            if recorder:
                try:
                    recorder.finish('failed', str(error))
                    (recorder.path/'gui_error.log').write_text(detail, encoding='utf-8')
                except Exception:
                    print(traceback.format_exc(), flush=True)
            with self.condition:
                self.error, self.phase, self.title = str(error), 'failed', '분석 오류'
                self.caption = '오류를 확인하세요. 완료된 이미지의 결과는 작업 폴더에 남아 있습니다.'
        finally:
            with self.condition:
                self.finished_elapsed = time.monotonic()-self.started
                self.active, self.paused = False, False
                self.condition.notify_all()

    def close(self):
        with self.condition:
            self.closed, self.stopping = True, True
            self.condition.notify_all()
        if self.worker:
            self.worker.join()


def make_handler(session):
    asset_root = Path(__file__).parent/'web_ui'
    assets = {'/': ('index.html', 'text/html; charset=utf-8'),
              '/app.js': ('app.js', 'text/javascript; charset=utf-8'),
              '/scenario.js': ('scenario.js', 'text/javascript; charset=utf-8'),
              '/style.css': ('style.css', 'text/css; charset=utf-8')}
    scenario_file = asset_root/'scenario.json'
    replay_path = session.root/json.loads(scenario_file.read_text(encoding='utf-8'))['predictions']
    video_dir = session.root/'demo'
    recorded_assets = {'/demo/': ('index.html', 'text/html; charset=utf-8'),
                       '/demo/demo.mp4': ('demo.mp4', 'video/mp4'),
                       '/demo/poster.jpg': ('poster.jpg', 'image/jpeg')}
    demo_lock = threading.Lock()
    demo_session = None
    demo_scenario = None

    def get_demo():
        nonlocal demo_session, demo_scenario
        with demo_lock:
            if demo_session is None:
                scenario = json.loads(scenario_file.read_text(encoding='utf-8'))
                args = SimpleNamespace(device='0', replay=replay_path, folder=None, demo=True)
                candidate = BrowserSession(args, root=session.root)
                indices = {sample.sample_id: i for i, sample in enumerate(candidate.samples)}
                for scene in scenario['scenes']:
                    scene['index'] = indices[scene['sample_id']]
                demo_session, demo_scenario = candidate, scenario
            return demo_session, demo_scenario

    def route(path):
        if path.startswith('/demo/'):
            return path[len('/demo'):], True
        return path, False
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            if not self.path.startswith(('/api/state', '/api/image', '/demo/api/state', '/demo/api/image')):
                super().log_message(format, *args)

        def send(self, data, content_type='application/json; charset=utf-8', status=200, filename=None):
            if isinstance(data, (dict, list)):
                data = json.dumps(data, ensure_ascii=False, allow_nan=False).encode('utf-8')
            self.send_response(status)
            self.send_header('Content-Type', content_type)
            self.send_header('Content-Length', str(len(data)))
            self.send_header('Cache-Control', 'no-store')
            self.send_header('X-Content-Type-Options', 'nosniff')
            if filename:
                self.send_header('Content-Disposition', 'attachment; filename="'+filename+'"')
            self.end_headers()
            try:
                self.wfile.write(data)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def send_video(self, path):
            size = path.stat().st_size
            range_header = self.headers.get('Range')
            start, end = 0, size-1
            if range_header:
                match = re.fullmatch(r'bytes=(\d*)-(\d*)', range_header)
                if match and any(match.groups()):
                    first, last = match.groups()
                    if first:
                        start = int(first)
                        end = min(int(last), end) if last else end
                    else:
                        start = max(size-int(last), 0)
                if not match or not any(match.groups()) or start > end:
                    self.send_response(416)
                    self.send_header('Content-Range', f'bytes */{size}')
                    self.send_header('Content-Length', '0')
                    self.end_headers()
                    return

            length = end-start+1
            self.send_response(206 if range_header else 200)
            self.send_header('Content-Type', 'video/mp4')
            self.send_header('Accept-Ranges', 'bytes')
            self.send_header('Content-Length', str(length))
            if range_header:
                self.send_header('Content-Range', f'bytes {start}-{end}/{size}')
            self.end_headers()
            try:
                with path.open('rb') as file:
                    file.seek(start)
                    while length:
                        chunk = file.read(min(length, 65536))
                        if not chunk:
                            break
                        self.wfile.write(chunk)
                        length -= len(chunk)
            except (ConnectionAbortedError, ConnectionResetError, BrokenPipeError):
                pass

        def do_GET(self):
            url = urlsplit(self.path)
            query = parse_qs(url.query)
            try:
                if url.path in recorded_assets and (url.path != '/demo/' or not replay_path.is_file()):
                    filename, kind = recorded_assets[url.path]
                    if kind == 'video/mp4':
                        self.send_video(video_dir/filename)
                    else:
                        self.send((video_dir/filename).read_bytes(), kind)
                    return
                path, is_demo = route(url.path)
                if path in assets:
                    filename, kind = assets[path]
                    content = (asset_root/filename).read_bytes()
                    if path == '/' and not is_demo:
                        html = content.decode('utf-8')
                        if not (session.root/'data/selected_manifest.jsonl').is_file():
                            html = html.replace('<button data-source="manifest">', '<button hidden data-source="manifest">')
                        if not replay_path.is_file():
                            html = html.replace('>촬영 모드</a>', '>시연 영상</a>')
                        content = html.encode('utf-8')
                    self.send(content, kind)
                    return
                if is_demo and not replay_path.is_file():
                    self.send({'error': '저장된 결과가 없습니다.'}, status=404)
                    return
                job, scenario = get_demo() if is_demo else (session, None)
                if path == '/scenario.json' and is_demo:
                    self.send({'scenes': scenario['scenes']})
                elif path == '/api/state':
                    self.send(job.state())
                elif path == '/api/image':
                    self.send(job.image(int(query['run'][0]), int(query['index'][0])), 'image/png')
                elif path == '/api/items':
                    self.send(job.items(query.get('q', [''])[0], int(query.get('offset', ['0'])[0]),
                                        scope=query.get('scope', ['visible'])[0]))
                elif path in ('/api/inputs', '/api/playlist'):
                    with job.condition:
                        samples = job.input_samples(include_empty=query.get('all') == ['1'])
                        self.send({'schema': 1, 'samples': [asdict(s) for s in samples]}, filename='input_list.json')
                elif path == '/api/export':
                    name = query['name'][0]
                    self.send(job.export(name, int(query['run'][0])), 'application/octet-stream', filename=name)
                else:
                    self.send({'error': '없는 경로입니다.'}, status=404)
            except Exception as error:
                self.send({'error': str(error)}, status=400)

        def do_POST(self):
            try:
                path, is_demo = route(urlsplit(self.path).path)
                if path != '/api/action':
                    self.send({'error': '없는 경로입니다.'}, status=404)
                    return
                origin = self.headers.get('Origin')
                if origin and urlsplit(origin).netloc != self.headers.get('Host'):
                    self.send({'error': '같은 브라우저 주소에서 요청하세요.'}, status=403)
                    return
                length = int(self.headers.get('Content-Length', 0))
                if not 0 < length <= 65536 or self.headers.get('Content-Type', '').split(';')[0] != 'application/json':
                    raise ValueError('JSON 요청이 필요합니다.')
                data = json.loads(self.rfile.read(length))
                if is_demo:
                    demo, _ = get_demo()
                    if data['action'] != 'inspect':
                        raise ValueError('촬영 모드에서는 지정된 저장 결과만 조회할 수 있습니다.')
                    demo.action('inspect', data['index'])
                elif data['action'] == 'start':
                    session.start(data)
                elif data['action'] == 'configure':
                    session.configure(data['source'], data.get('path', ''))
                elif data['action'] == 'save_review':
                    session.save_review(data)
                else:
                    session.action(data['action'], data.get('index'), data.get('run_id'))
                self.send({'ok': True})
            except Exception as error:
                self.send({'error': str(error)}, status=400)
    return Handler


def main(args):
    session = BrowserSession(args)
    try:
        server = ThreadingHTTPServer((args.host, args.port), make_handler(session))
    except OSError as error:
        print('분석 서버를 열 수 없습니다: '+str(error), flush=True)
        return 1
    server.daemon_threads = True
    print(f'MOVEMENTS 관로 분석 준비 완료: http://{args.host}:{server.server_port}/', flush=True)
    print('원격 SSH 환경은 로컬 포트 전달 후 Windows 브라우저에서 접속하세요.', flush=True)
    print(f'입력 원본 {len(session.samples):,}장 · 증강 {session.excluded_augmented:,}장 제외 · 종료 Ctrl+C', flush=True)
    try:
        server.serve_forever(poll_interval=.2)
    except KeyboardInterrupt:
        print('\n현재 작업을 마치고 기록을 저장합니다…', flush=True)
    finally:
        server.server_close()
        session.close()
    return 0
