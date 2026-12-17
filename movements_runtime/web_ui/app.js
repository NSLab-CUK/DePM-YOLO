'use strict';

const $ = id => document.getElementById(id);
const demoMode = location.pathname.startsWith('/demo/');
const api = demoMode ? '/demo/api' : '/api';
const colors = ['#FFB45C', '#44D9BC', '#C6A0FF', '#72AFFF'];
const reviewLabels = {pending: '미검토', reviewed: '검토 완료', recheck: '재확인'};
const canvases = [$('original'), $('result'), $('roi')];
const transforms = new Map();

let state, shown, picture, loadingKey, imageKey, selected;
let classFocus = null;
let zoom = 1, center = [.5, .5], drag;
let pollPromise, actionPending, configured, fileTimer, fileRequest = 0, fileOffset = 0;
let reviewTarget, reviewOperator = '', scanKey = '';
let notice = '', noticeUntil = 0;

$('app').classList.toggle('demo-mode', demoMode);

async function readJson(url, options) {
  const response = await fetch(url, options);
  const data = await response.json();
  if (!response.ok) throw new Error(data.error || '요청을 처리하지 못했습니다.');
  return data;
}

function message(text) {
  notice = text;
  noticeUntil = Date.now() + 8000;
  $('message').textContent = text;
  $('message').classList.add('error');
}

async function postAction(data) {
  if (actionPending) throw new Error('이전 요청을 처리 중입니다.');
  actionPending = true;
  try {
    await readJson(api + '/action', {
      method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(data)
    });
    notice = '';
    if (pollPromise) await pollPromise;
    await poll();
  } finally {
    actionPending = false;
  }
}

async function request(data) {
  try {
    await postAction(data);
    return true;
  } catch (error) {
    message(error.message);
    return false;
  }
}

function visible() {
  return (shown?.frame?.predictions || []).map((prediction, index) => [index, prediction])
    .filter(([, prediction]) => classFocus === null || prediction.class_id === classFocus);
}

function filterClass(value) {
  classFocus = value;
  document.querySelectorAll('[data-class]').forEach(button => {
    const active = button.dataset.class === String(value ?? 'all');
    button.classList.toggle('active', active);
    button.setAttribute('aria-pressed', active);
  });
  updateFrame();
}

function boxLabel(ctx, text, x, y, width, height, color, occupied) {
  ctx.font = 'bold 14px sans-serif';
  const tw = ctx.measureText(text).width + 10, th = 21;
  const lx = Math.max(0, Math.min(x, width - tw));
  const base = Math.max(0, y - th - 3);
  let ly = base;
  for (let step = 0; step < occupied.length + 1; step++) {
    if (!occupied.some(v => lx < v[2] && lx + tw > v[0] && ly < v[3] && ly + th > v[1])) break;
    ly = Math.min(height - th, base + (th + 3) * (step + 1));
  }
  occupied.push([lx, ly, lx + tw, ly + th]);
  ctx.fillStyle = color;
  ctx.fillRect(lx, ly, tw, th);
  ctx.fillStyle = '#0b111c';
  ctx.textAlign = 'left';
  ctx.fillText(text, lx + 5, ly + 15);
}

function paint(canvas, boxes, roi = false) {
  const w = canvas.clientWidth, h = canvas.clientHeight;
  if (!w || !h) return;
  const dpr = window.devicePixelRatio || 1;
  canvas.width = Math.round(w * dpr);
  canvas.height = Math.round(h * dpr);
  const ctx = canvas.getContext('2d');
  ctx.scale(dpr, dpr);
  ctx.fillStyle = '#0a121d';
  ctx.fillRect(0, 0, w, h);
  if (!picture || !shown) return;

  let scale = Math.min(w / picture.width, h / picture.height) * zoom;
  let [cx, cy] = center;
  let predictions = visible();
  if (roi) {
    const prediction = shown.frame?.predictions[selected];
    if (!prediction) {
      ctx.fillStyle = '#a4b6cb';
      ctx.font = '14px sans-serif';
      ctx.textAlign = 'center';
      ctx.fillText('확대할 검출 없음', w / 2, h / 2);
      return;
    }
    const [x1, y1, x2, y2] = prediction.bbox_xyxy;
    scale = Math.min(w, h) / (Math.max(x2 - x1, y2 - y1, 20) * 3.5);
    cx = (x1 + x2) / (2 * picture.width);
    cy = (y1 + y2) / (2 * picture.height);
    predictions = [[selected, prediction]];
  }

  const ox = w / 2 - cx * picture.width * scale;
  const oy = h / 2 - cy * picture.height * scale;
  transforms.set(canvas, {scale, ox, oy, w, h});
  ctx.drawImage(picture, ox, oy, picture.width * scale, picture.height * scale);
  if (!boxes) return;
  const occupied = [];
  for (const [index, prediction] of predictions) {
    const [x1, y1, x2, y2] = prediction.bbox_xyxy;
    const x = ox + x1 * scale, y = oy + y1 * scale;
    const color = colors[prediction.class_id];
    ctx.strokeStyle = color;
    ctx.lineWidth = index === selected ? 3 : 2;
    ctx.strokeRect(x, y, (x2 - x1) * scale, (y2 - y1) * scale);
    if (!roi && $('labels').checked) {
      boxLabel(ctx, shown.names[prediction.class_id] + ' ' + prediction.confidence.toFixed(2), x, y, w, h, color, occupied);
    }
  }
}

function render() {
  paint($('original'), false);
  paint($('result'), $('boxes').checked);
  paint($('roi'), $('roiBoxes').checked, true);
}

function updateFrame() {
  const list = visible();
  const frame = shown?.frame;
  if (!list.some(([index]) => index === selected)) selected = list[0]?.[0] ?? null;
  const total = frame?.predictions.length ?? 0;
  $('counts').textContent = frame ? (total ? '전체 ' + total + '개 · 표시 ' + list.length + '개' : '검출 0개 · 원본 검토 가능') : '분석 결과 대기';
  $('detections').replaceChildren();
  for (const [index, prediction] of list) {
    const row = document.createElement('tr');
    row.tabIndex = 0;
    row.classList.toggle('selected', index === selected);
    row.style.color = colors[prediction.class_id];
    for (const text of [shown.names[prediction.class_id], prediction.confidence.toFixed(3)]) {
      const cell = document.createElement('td');
      cell.textContent = text;
      row.append(cell);
    }
    row.onclick = () => { selected = index; updateFrame(); };
    row.onkeydown = event => {
      if (event.key === 'Enter' || event.key === ' ') {
        event.preventDefault();
        event.stopPropagation();
        row.click();
        $('detections').children[list.findIndex(([i]) => i === index)]?.focus();
      }
    };
    $('detections').append(row);
  }
  const prediction = frame?.predictions[selected];
  $('roiTitle').textContent = prediction ? '선택 확대 · ' + shown.names[prediction.class_id] + ' · ' + prediction.confidence.toFixed(3) : '선택 영역 확대';
  $('roiPixels').hidden = !prediction;
  if (prediction) {
    const [x1, y1, x2, y2] = prediction.bbox_xyxy.map(value => Math.round(value));
    $('roiPixels').textContent = '원본 좌표(px)  X ' + x1 + '–' + x2 + '  /  Y ' + y1 + '–' + y2;
  }
  $('timing').textContent = frame?.pipeline_ms != null
    ? '파이프라인 ' + frame.pipeline_ms.toFixed(1) + ' ms · 모델 ' + frame.model_forward_ms.toFixed(1) + ' ms'
    : shown?.mode === 'replay' ? '저장된 예측 결과' : '파이프라인 — ms · 모델 — ms';
  render();
}

function clock(seconds) {
  if (seconds == null) return '—';
  const t = Math.floor(seconds);
  return [Math.floor(t / 3600), Math.floor(t / 60) % 60, t % 60].map(v => String(v).padStart(2, '0')).join(':');
}

function frameKey(s) { return s ? [s.run_id, s.index, s.revision].join(':') : ''; }

function exportLink(id, name, s) {
  const anchor = $(id);
  const enabled = s.exports.includes(name);
  anchor.classList.toggle('disabled', !enabled);
  anchor.setAttribute('aria-disabled', !enabled);
  if (enabled) {
    anchor.href = api + '/export?run=' + s.run_id + '&name=' + encodeURIComponent(name);
    anchor.download = name;
  } else {
    anchor.removeAttribute('href');
  }
}

function reviewStatus(s) {
  const current = frameKey(s) === imageKey && s.reviewable;
  const entry = current ? s.review : null;
  const label = $('reviewLabel');
  label.dataset.status = entry?.status || 'pending';
  label.textContent = entry ? reviewLabels[entry.status] : '검토 대기';
  const meta = entry?.operator
    ? entry.operator + ' · ' + new Date(entry.updated_at).toLocaleString('ko-KR')
    : '';
  $('reviewMeta').textContent = meta;
  $('reviewMeta').title = meta;
  $('editReview').disabled = !current;
  $('save').disabled = frameKey(s) !== imageKey || !s.frame;
}

function displayScan(s) {
  const scan = s?.scan;
  const key = scan ? [s.run_id, s.index].join(':') : '';
  $('scanTrace').hidden = !scan;
  if (key === scanKey) return;
  scanKey = key;
  if (!scan) return;

  $('scanFamily').textContent = scan.family;
  $('scanCurrent').textContent = scan.sections.find(item => item.index === s.index)?.label ?? '';
  $('scanPickerWrap').hidden = scan.sections.length < 2;
  const picker = $('scanPicker');
  const sections = $('scanSections');
  picker.replaceChildren();
  sections.replaceChildren();
  for (const item of scan.sections) {
    const option = new Option(item.label, item.index, false, item.index === s.index);
    picker.append(option);
    const label = document.createElement('span');
    label.className = 'section-label';
    label.textContent = item.label;
    if (item.index === s.index) label.setAttribute('aria-current', 'true');
    sections.append(label);
  }
  sections.hidden = scan.sections.length < 2;
  picker.onchange = async () => {
    if (!await request({action: 'inspect', index: Number(picker.value), run_id: s.run_id})) {
      picker.value = String(s.index);
    }
  };
}

function showImage(s) {
  if ((shown && shown.run_id !== s.run_id) || !s.displayable) {
    shown = null;
    picture = null;
    imageKey = '';
    displayScan(null);
    updateFrame();
  }
  if (!s.displayable) {
    displayScan(null);
    $('filename').textContent = s.empty_images ? '검출 0개 이미지도 검토 목록에서 확인할 수 있습니다.' : '분석 결과 대기';
    return;
  }
  const key = frameKey(s);
  if (key === imageKey || key === loadingKey) return;
  loadingKey = key;
  const image = new Image();
  image.onload = () => {
    if (loadingKey === key) loadingKey = '';
    if (frameKey(state) !== key || !state.displayable) return;
    picture = image;
    shown = s;
    imageKey = key;
    selected = null;
    zoom = 1;
    center = [.5, .5];
    $('filename').textContent = s.filename;
    $('filename').title = s.sample_id + ' · ' + s.filename;
    displayScan(s);
    updateFrame();
    reviewStatus(state);
  };
  image.onerror = () => {
    if (loadingKey === key) loadingKey = '';
    if (frameKey(state) === key) message('원본 이미지를 읽지 못했습니다. 입력 경로를 확인하세요.');
  };
  image.src = api + '/image?run=' + s.run_id + '&index=' + s.index;
}

function displayState(s) {
  state = s;
  if (!configured) {
    for (const [id, value] of Object.entries({gpu: s.settings.device, conf: s.settings.conf, nms: s.settings.nms_iou, imgsz: s.settings.imgsz})) {
      $(id).value = value;
    }
    configured = true;
  }
  $('mode').textContent = demoMode ? '촬영 · 저장 결과' : s.mode === 'replay' ? '저장 결과 조회' : '현장 검사';
  $('model').textContent = s.model;
  $('device').textContent = s.runtime.gpu || s.runtime.device || (s.mode === 'replay' ? '저장 결과' : '장치 준비 전');
  $('title').textContent = s.paused ? '분석 일시정지' : s.title;
  $('status').textContent = s.error || (s.active ? '결과 자동 저장 중' : '');
  $('followStatus').textContent = s.follow_latest ? '최신 검출 자동 표시' : '선택 이미지 조회 중';
  $('scope').textContent = s.mode === 'live' ? '원본 ' + s.total.toLocaleString() + '장 · 증강 ' + s.excluded_augmented.toLocaleString() + '장 제외'
    : '저장 결과 ' + s.total.toLocaleString() + '장';
  $('inputCount').textContent = s.total.toLocaleString() + '장';
  $('processedLabel').textContent = s.mode === 'replay' ? '분석 기록' : '분석 완료';
  $('processedCount').textContent = s.processed.toLocaleString() + ' / ' + s.total.toLocaleString();
  $('detectionCount').textContent = s.total_detections.toLocaleString() + '개';
  $('reviewSummary').textContent = s.review_counts.reviewed.toLocaleString() + ' / ' + s.review_counts.recheck.toLocaleString();
  $('elapsed').textContent = clock(s.elapsed_seconds);
  $('progressText').textContent = '검출 있음 ' + s.displayed_images.toLocaleString() + '장 · 0개 ' + s.empty_images.toLocaleString() + '장';
  $('progress').value = s.processed / s.total;
  $('play').textContent = s.active ? (s.paused ? '분석 재개' : '일시정지') : s.processed ? '새 분석' : '분석 시작';
  $('play').disabled = s.phase === 'preparing';
  $('stop').disabled = !s.active;
  $('previous').disabled = !s.can_previous;
  $('next').disabled = !s.can_next;
  $('follow').classList.toggle('active', s.follow_latest);
  document.querySelectorAll('.settings button,.settings input,.settings select').forEach(element => element.disabled = s.active);
  const recentNotice = notice && Date.now() < noticeUntil;
  $('message').classList.toggle('error', !!s.error || !!recentNotice);
  $('message').textContent = s.error || (recentNotice ? notice : s.output ? '결과 위치  ' + s.output : '입력  ' + s.source);
  $('message').title = $('message').textContent;
  exportLink('csvExport', s.exports.includes('detections.csv') ? 'detections.csv' : 'per_image.csv', s);
  exportLink('jsonExport', 'predictions.jsonl', s);
  exportLink('reviewExport', 'review_queue.csv', s);
  if (demoMode) {
    exportLink('demoCsv', 'detections.csv', s);
    exportLink('demoJson', 'predictions.jsonl', s);
    exportLink('demoManifest', 'run_manifest.json', s);
  }
  showImage(s);
  reviewStatus(s);
}

function poll() {
  if (!pollPromise) {
    pollPromise = readJson(api + '/state').then(displayState)
      .catch(error => message('서버 연결을 확인하세요. ' + error.message))
      .finally(() => { pollPromise = null; });
  }
  return pollPromise;
}

$('play').onclick = () => state?.active ? request({action: 'pause'}) : request({
  action: 'start', force_live: true, order: $('order').value, device: $('gpu').value,
  conf: Number($('conf').value), nms_iou: Number($('nms').value), imgsz: Number($('imgsz').value)
});
for (const id of ['previous', 'next', 'stop', 'follow']) $(id).onclick = () => request({action: id});
document.querySelectorAll('[data-source]').forEach(button => {
  button.onclick = () => {
    if (button.dataset.source !== 'manifest' && !$('path').value.trim()) {
      $('path').focus();
      message('서버에서 읽을 수 있는 입력 경로를 넣어 주세요.');
      return;
    }
    request({action: 'configure', source: button.dataset.source, path: $('path').value.trim()});
  };
});
document.querySelectorAll('[data-class]').forEach(button => {
  button.onclick = () => filterClass(button.dataset.class === 'all' ? null : Number(button.dataset.class));
});
for (const id of ['boxes', 'labels', 'roiBoxes']) $(id).onchange = render;
$('fit').onclick = () => { zoom = 1; center = [.5, .5]; render(); };
$('settingsToggle').onclick = () => {
  $('settingsToggle').setAttribute('aria-expanded', !$('app').classList.toggle('compact'));
};
$('full').onclick = async () => {
  try {
    if (document.fullscreenElement) await document.exitFullscreen();
    else await document.documentElement.requestFullscreen();
  } catch (error) { message(error.message); }
};
document.addEventListener('fullscreenchange', () => {
  $('full').textContent = document.fullscreenElement ? '전체 화면 종료' : '전체 화면';
});
$('save').onclick = () => {
  if (!shown?.frame) return;
  const link = document.createElement('a');
  link.href = $('result').toDataURL('image/png');
  const filename = shown.filename;
  const dot = filename.lastIndexOf('.');
  link.download = (dot > 0 ? filename.slice(0, dot) : filename) + '_result.png';
  link.click();
};

function clearFileRows() {
  $('fileRows').replaceChildren();
  $('fileCount').textContent = '조회 중';
  $('filePrevious').disabled = true;
  $('fileNext').disabled = true;
}

async function loadFiles() {
  const query = new URLSearchParams({q: $('fileQuery').value, offset: fileOffset, scope: $('fileScope').value});
  const ticket = ++fileRequest;
  clearFileRows();
  try {
    const data = await readJson(api + '/items?' + query);
    if (ticket !== fileRequest || !$('fileDialog').open) return;
    $('fileRows').replaceChildren();
    $('fileCount').textContent = data.total.toLocaleString() + '개';
    for (const item of data.items) {
      const row = document.createElement('tr');
      const button = document.createElement('button');
      button.className = 'open-file';
      button.textContent = item.filename;
      button.title = item.sample_id;
      button.onclick = async () => {
        if (await request({action: 'inspect', index: item.index, run_id: data.run_id})) $('fileDialog').close();
      };
      for (const value of [item.index + 1, button, item.processed ? reviewLabels[item.review_status] || '분석 완료' : '분석 대기', item.detections ?? '—']) {
        const cell = document.createElement('td');
        if (value === button) cell.append(button); else cell.textContent = value;
        row.append(cell);
      }
      $('fileRows').append(row);
    }
    $('filePrevious').disabled = fileOffset === 0;
    $('fileNext').disabled = fileOffset + 100 >= data.total;
  } catch (error) {
    if (ticket === fileRequest && $('fileDialog').open) $('fileCount').textContent = error.message;
  }
}

$('files').onclick = () => { $('fileDialog').showModal(); loadFiles(); };
$('closeFiles').onclick = () => $('fileDialog').close();
$('fileQuery').oninput = () => {
  clearTimeout(fileTimer);
  fileRequest++;
  fileOffset = 0;
  clearFileRows();
  fileTimer = setTimeout(loadFiles, 180);
};
$('fileScope').onchange = () => { fileOffset = 0; loadFiles(); };
$('filePrevious').onclick = () => { fileOffset = Math.max(0, fileOffset - 100); loadFiles(); };
$('fileNext').onclick = () => { fileOffset += 100; loadFiles(); };

$('editReview').onclick = () => {
  if (!state?.reviewable || frameKey(state) !== imageKey) return;
  reviewTarget = {run_id: state.run_id, index: state.index, sample_id: state.sample_id, version: state.review.version};
  $('reviewFile').textContent = state.sample_id + ' · ' + state.filename;
  $('reviewOperator').value = reviewOperator || state.review.operator || '';
  $('reviewDecision').value = state.review.status === 'pending' ? 'reviewed' : state.review.status;
  $('reviewNote').value = state.review.note || '';
  $('reviewError').textContent = '';
  $('reviewDialog').showModal();
};
$('closeReview').onclick = () => $('reviewDialog').close();
$('reviewForm').onsubmit = async event => {
  event.preventDefault();
  const status = $('reviewDecision').value;
  const operator = $('reviewOperator').value.trim();
  const note = $('reviewNote').value.trim();
  if (status === 'recheck' && !note) {
    $('reviewError').textContent = '재확인이 필요한 이유를 입력하세요.';
    $('reviewNote').focus();
    return;
  }
  $('submitReview').disabled = true;
  try {
    await postAction({action: 'save_review', ...reviewTarget, status, operator, note});
    reviewOperator = operator;
    $('reviewDialog').close();
  } catch (error) {
    $('reviewError').textContent = error.message;
  } finally {
    $('submitReview').disabled = false;
  }
};

for (const canvas of canvases.slice(0, 2)) {
  canvas.addEventListener('wheel', event => {
    if (!picture || !shown) return;
    const view = transforms.get(canvas);
    if (!view) return;
    event.preventDefault();
    const rect = canvas.getBoundingClientRect();
    const x = event.clientX - rect.left, y = event.clientY - rect.top;
    const px = (x - view.ox) / view.scale, py = (y - view.oy) / view.scale;
    const old = zoom;
    zoom = Math.max(1, Math.min(8, zoom * (event.deltaY < 0 ? 1.2 : 1 / 1.2)));
    const scale = view.scale * zoom / old;
    center = [(px - (x - view.w / 2) / scale) / picture.width, (py - (y - view.h / 2) / scale) / picture.height]
      .map(c => Math.max(0, Math.min(1, c)));
    render();
  }, {passive: false});
  canvas.onpointerdown = event => {
    canvas.setPointerCapture(event.pointerId);
    drag = {canvas, x: event.clientX, y: event.clientY, center: [...center]};
  };
  canvas.onpointermove = event => {
    if (!drag || drag.canvas !== canvas || !picture) return;
    const view = transforms.get(canvas);
    if (!view) return;
    center = [drag.center[0] - (event.clientX - drag.x) / view.scale / picture.width,
              drag.center[1] - (event.clientY - drag.y) / view.scale / picture.height].map(c => Math.max(0, Math.min(1, c)));
    render();
  };
  canvas.onpointerup = event => {
    if (drag && canvas === $('result') && Math.abs(event.clientX - drag.x) + Math.abs(event.clientY - drag.y) < 6) {
      const rect = canvas.getBoundingClientRect(), view = transforms.get(canvas);
      if (view) {
        const x = (event.clientX - rect.left - view.ox) / view.scale;
        const y = (event.clientY - rect.top - view.oy) / view.scale;
        const hit = visible().find(([, prediction]) => {
          const [a, b, c, d] = prediction.bbox_xyxy;
          const tolerance = 7 / view.scale;
          return x >= a - tolerance && x <= c + tolerance && y >= b - tolerance && y <= d + tolerance;
        });
        if (hit) { selected = hit[0]; updateFrame(); }
      }
    }
    drag = null;
  };
  canvas.onpointercancel = () => { drag = null; };
  canvas.ondblclick = () => $('fit').click();
}

window.addEventListener('keydown', event => {
  if (demoMode || $('fileDialog').open || $('reviewDialog').open ||
      ['INPUT', 'TEXTAREA', 'SELECT', 'BUTTON', 'A'].includes(event.target.tagName)) return;
  const id = {Space: 'play', ArrowLeft: 'previous', ArrowRight: 'next', F8: 'settingsToggle'}[event.code];
  if (id) { event.preventDefault(); $(id).click(); }
});

canvases.forEach(canvas => new ResizeObserver(render).observe(canvas));
poll();
setInterval(poll, 350);
