'use strict';

if (demoMode) {
  let scenes = [], current = 0, timer, playing = false, transitioning = false;

  function syncControls() {
    $('sceneProgress').textContent = (current + 1) + ' / ' + scenes.length;
    $('scenePrevious').disabled = transitioning || current === 0;
    $('sceneNext').disabled = transitioning || current >= scenes.length - 1;
    $('scenePlay').disabled = transitioning || !scenes.length;
    $('scenePlay').textContent = playing ? '일시정지' : current === scenes.length - 1 ? '처음부터 재생' : '자동 재생';
  }

  function stop() {
    clearTimeout(timer);
    playing = false;
    syncControls();
  }

  function schedule() {
    clearTimeout(timer);
    if (!playing) return;
    timer = setTimeout(() => {
      if (current < scenes.length - 1) showScene(current + 1);
      else stop();
    }, scenes[current].seconds * 1000);
  }

  async function showScene(index) {
    if (transitioning || index < 0 || index >= scenes.length) return;
    transitioning = true;
    clearTimeout(timer);
    syncControls();
    try {
      const scene = scenes[index];
      await postAction({action: 'inspect', index: scene.index});
      for (let attempt = 0; attempt < 160 && (imageKey !== frameKey(state) || shown?.sample_id !== scene.sample_id); attempt++) {
        await new Promise(resolve => setTimeout(resolve, 25));
      }
      if (imageKey !== frameKey(state) || shown?.sample_id !== scene.sample_id) {
        throw new Error('이 장면의 원본 이미지를 불러오지 못했습니다.');
      }
      $('boxes').checked = scene.show_boxes !== false;
      $('roiBoxes').checked = scene.show_boxes !== false;
      filterClass(scene.class_id ?? null);
      $('sceneTitle').textContent = scene.title;
      $('sceneCaption').textContent = scene.caption;
      $('app').dataset.spotlight = scene.spotlight;
      $('demoEvidence').hidden = scene.spotlight !== 'export';
      if (scene.spotlight === 'intro') {
        $('intakeFilename').textContent = shown.filename;
        $('intakeSample').textContent = shown.sample_id;
        $('intakeDimensions').textContent = shown.frame.width + ' × ' + shown.frame.height + ' px';
      }
      $('demoHandoff').hidden = !scene.handoff;
      if (scene.handoff) {
        const detection = shown.frame?.predictions[selected];
        $('handoffCandidate').textContent = detection
          ? shown.names[detection.class_id] + ' 후보 · ' + detection.confidence.toFixed(3)
          : shown.filename;
        $('handoffRequest').textContent = scene.handoff;
      }
      current = index;
      schedule();
    } catch (error) {
      stop();
      $('sceneCaption').textContent = error.message;
    } finally {
      transitioning = false;
      syncControls();
    }
  }

  function togglePlay() {
    if (transitioning || !scenes.length) return;
    if (playing) { stop(); return; }
    playing = true;
    if (current === scenes.length - 1) showScene(0);
    else schedule();
    syncControls();
  }

  function jump(delta) {
    if (transitioning) return;
    stop();
    showScene(current + delta);
  }

  function toggleCapture() {
    const active = $('app').classList.toggle('capture');
    $('capture').setAttribute('aria-pressed', active);
    if (active) document.activeElement?.blur();
  }

  $('scenePrevious').onclick = () => jump(-1);
  $('sceneNext').onclick = () => jump(1);
  $('scenePlay').onclick = togglePlay;
  $('capture').onclick = toggleCapture;
  window.addEventListener('keydown', event => {
    if (event.repeat || ['INPUT', 'TEXTAREA', 'SELECT'].includes(event.target.tagName)) return;
    if (event.code === 'KeyC') { event.preventDefault(); toggleCapture(); }
    if (event.code === 'ArrowLeft') { event.preventDefault(); jump(-1); }
    if (event.code === 'ArrowRight') { event.preventDefault(); jump(1); }
    if (event.code === 'Space' && !['BUTTON', 'A'].includes(event.target.tagName)) {
      event.preventDefault();
      togglePlay();
    }
  });

  syncControls();
  readJson('/demo/scenario.json').then(data => {
    scenes = data.scenes;
    return showScene(0);
  }).catch(error => { $('sceneCaption').textContent = error.message; });
}
