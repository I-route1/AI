'use strict';

const get = (id) => document.getElementById(id);
const subjectNames = ['국어', '수학', '영어', '과학', '사회', '기타'];
const panels = ['attention', 'ocr'];
const maximumImageBytes = 6 * 1024 * 1024;
const attentionActive = new Set(['measuring', 'starting', 'stopping', 'awaiting_understanding', 'saving']);
const ocrActive = new Set(['capturing', 'preview_stopping', 'grading', 'saving']);
const statusLabels = {
  idle: ['대기', ''],
  measuring: ['측정 중', 'green'],
  stopping: ['종료 중', 'blue'],
  awaiting_understanding: ['이해도 입력', 'blue'],
  previewing: ['촬영 준비', 'blue'],
  preview_stopping: ['카메라 종료 중', 'blue'],
  capturing: ['촬영 중', 'blue'],
  captured: ['촬영 완료', 'green'],
  grading: ['채점 중', 'blue'],
  saving: ['저장 중', 'blue'],
  saved: ['저장 완료', 'green'],
  unsaved: ['저장 실패', 'red'],
  no_samples: ['측정 기록 없음', ''],
  camera_error: ['연결 안 됨', 'red'],
  error: ['확인 필요', 'red'],
};
const state = {
  panel: 'attention',
  online: false,
  connectionChecked: false,
  status: { attention: { state: 'idle' }, ocr: { state: 'idle' } },
  pending: { attention: null, ocr: null },
  messages: { attention: '', ocr: '' },
  students: [],
  templates: [],
  listsLoading: true,
  listErrors: {},
  imageFile: null,
  imageUrl: null,
  needsOcrPreview: false,
  startingOcrPreview: false,
  stoppingOcrPreview: false,
  dismissedOcrRecord: null,
  revision: 0,
};

function text(id, value) {
  const element = get(id);
  if (element.textContent !== String(value)) element.textContent = value;
}

function pill(id, label, tone = '') {
  const element = get(id);
  text(id, label);
  if (element.dataset.tone !== tone) element.dataset.tone = tone;
}

function setNotice(id, title, message, tone = '') {
  get(id).dataset.tone = tone;
  text(`${id}-title`, title);
  text(`${id}-message`, message);
}

function setOptions(select, choices, placeholder) {
  const selected = select.value;
  select.replaceChildren(new Option(placeholder, ''), ...choices.map(({ id, name }) => new Option(name, String(id))));
  if (choices.some(({ id }) => String(id) === selected)) select.value = selected;
}

function fillSubjects(id, selected) {
  const select = get(id);
  for (const subject of subjectNames) select.add(new Option(subject, subject));
  select.value = selected;
}

async function request(path, options) {
  let response;
  try {
    response = await fetch(path, { cache: 'no-store', ...options });
  } catch {
    throw new Error('Pi 로컬 서비스에 연결할 수 없습니다. 잠시 후 다시 시도해 주세요.');
  }
  const data = await response.json().catch(() => null);
  if (!response.ok || data === null) {
    throw new Error(data?.error || '요청을 완료하지 못했습니다. 잠시 후 다시 시도해 주세요.');
  }
  return data;
}

function selectPanel(panel) {
  if (state.panel !== panel) {
    if (state.panel === 'ocr') stopOcrPreview();
    state.needsOcrPreview = panel === 'ocr';
  }
  state.panel = panel;
  for (const name of panels) {
    const selected = name === panel;
    get(`${name}-panel`).hidden = !selected;
    get(`${name}-tab`).setAttribute('aria-selected', String(selected));
    get(`${name}-tab`).tabIndex = selected ? 0 : -1;
  }
  text('page-title', panel === 'attention' ? '학습 집중도 측정' : '학습지 채점');
  text('page-description', panel === 'attention'
    ? '학생과 과목을 선택하고 학습 중 집중 상태를 확인하세요.'
    : 'Pi 카메라로 학습지를 찍고 문항 템플릿 기준으로 채점하세요.');
  render();
  void prepareOcrPreview();
}

async function loadLists() {
  state.listsLoading = true;
  state.listErrors = {};
  render();
  const [students, templates] = await Promise.allSettled([
    request('/api/students', { signal: AbortSignal.timeout(12000) }),
    request('/api/ocr/templates', { signal: AbortSignal.timeout(12000) }),
  ]);
  if (students.status === 'fulfilled' && Array.isArray(students.value)) {
    state.students = students.value;
  } else {
    state.listErrors.students = students.reason?.message || '학원 학생 목록을 불러오지 못했습니다.';
  }
  if (templates.status === 'fulfilled' && Array.isArray(templates.value)) {
    state.templates = templates.value;
  } else {
    state.listErrors.templates = templates.reason?.message || '문항 템플릿을 불러오지 못했습니다.';
  }
  state.listsLoading = false;
  const studentPlaceholder = state.students.length ? '학생 선택' : '등록된 학생 없음';
  for (const panel of panels) setOptions(get(`${panel}-student`), state.students, studentPlaceholder);
  setOptions(get('ocr-template'), state.templates, state.templates.length ? '문항 템플릿 선택' : '문항 템플릿 없음');
  render();
}

async function pollStatus() {
  const revision = state.revision;
  try {
    const data = await request('/api/status', { signal: AbortSignal.timeout(4000) });
    if (revision === state.revision) state.status = data;
    state.online = true;
  } catch {
    state.online = false;
  } finally {
    state.connectionChecked = true;
    render();
    void prepareOcrPreview();
    window.setTimeout(pollStatus, 650);
  }
}

async function act(panel, actionState, url, payload) {
  if (state.pending[panel]) return;
  state.pending[panel] = actionState;
  state.messages[panel] = '';
  state.revision += 1;
  render();
  try {
    const data = await request(url, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    });
    if (data && typeof data.state === 'string') state.status[panel] = data;
    state.online = true;
    return data;
  } catch (error) {
    state.messages[panel] = error.message;
  } finally {
    state.revision += 1;
    state.pending[panel] = null;
    render();
  }
}

function timeLabel(value) {
  const safeSeconds = Number.isFinite(value) ? Math.max(0, Math.floor(value)) : 0;
  const minutes = Math.floor(safeSeconds / 60);
  const seconds = safeSeconds % 60;
  return `${String(minutes).padStart(2, '0')}:${String(seconds).padStart(2, '0')}`;
}

function restoreSelection(id, value) {
  if (value == null) return;
  const field = get(id);
  const selected = String(value);
  if ([...field.options].some((option) => option.value === selected)) field.value = selected;
}

function percentage(value) {
  return Math.max(0, Math.min(100, Math.round(value * 100)));
}

function renderRatios(attention, showPosture) {
  for (const name of ['focused', 'unfocused', 'drowsy', 'upright']) {
    const value = attention[`${name}Ratio`];
    const sampleCount = name === 'upright' ? attention.postureSampleCount : attention.sampleCount;
    const valid = Number.isFinite(value) && sampleCount > 0;
    get(`${name}-bar`).value = valid ? percentage(value) : 0;
    text(`${name}-value`, valid ? `${percentage(value)}%` : '—');
  }
  get('upright-row').hidden = !showPosture;
  const noFace = Number.isInteger(attention.noFaceCount) ? `얼굴 미검출 ${attention.noFaceCount}개 제외` : '얼굴 미검출 구간 제외';
  const posture = Number.isInteger(attention.forwardHeadCount) ? `${attention.forwardHeadCount}회` : '—';
  const sampleNote = attention.sampleCount > 0 ? `유효 표본 ${attention.sampleCount}개 · ${noFace}` : '집중도는 얼굴이 검출된 구간으로 계산합니다.';
  text('sample-note', `${sampleNote}${showPosture ? ` · 거북목 주의 ${posture}` : ''}`);
}

function renderAttention() {
  const attention = state.status.attention;
  const pending = state.pending.attention;
  const phase = pending ?? attention.state;
  const active = phase === 'measuring';
  const starting = phase === 'starting';
  const stopping = phase === 'stopping';
  const awaiting = phase === 'awaiting_understanding';
  const saving = phase === 'saving';
  const cameraError = phase === 'camera_error';
  const ended = ['saved', 'unsaved', 'no_samples', 'stopping', 'saving', 'awaiting_understanding'].includes(phase);
  const locking = attentionActive.has(phase);
  const elapsed = timeLabel(attention.elapsedSeconds);
  const latest = attention.latestLabel === '집중하지않음' ? '집중 안 함' : attention.latestLabel || '—';
  const faceMissing = active && (latest === '얼굴 미검출' || latest === '얼굴 없음');
  const message = state.messages.attention;
  const button = get('attention-action');

  if (locking) {
    restoreSelection('attention-student', attention.studentId);
    restoreSelection('attention-subject', attention.subject);
  }
  get('attention-student').disabled = locking || state.listsLoading || state.students.length === 0;
  get('attention-subject').disabled = locking;
  button.classList.toggle('danger', active);
  button.classList.toggle('primary', !active);
  const cameraBusy = ['previewing', 'preview_stopping', 'capturing'].includes(state.status.ocr.state) || state.startingOcrPreview;
  button.disabled = Boolean(pending) || stopping || awaiting || saving || (!active && (!state.online || (phase !== 'unsaved' &&
    (!get('attention-student').value || cameraBusy))));
  text('attention-action', starting ? '측정 시작 중…' : stopping ? '측정 종료 중…' : saving ? '저장 중…' :
    active ? '측정 종료' : awaiting ? '이해도 입력' : phase === 'unsaved' ? '다시 저장' :
    ended ? '새 측정' : cameraError ? '카메라 다시 확인' : '측정 시작');
  pill('attention-badge', ...(statusLabels[phase] || ['준비 중', 'blue']));
  pill('camera-badge', cameraError ? '연결 안 됨' : active ? '기기에서 확인 중' : starting ? '카메라 시작 중' : '카메라 꺼짐',
    cameraError ? 'red' : active || starting ? 'blue' : '');
  text('attention-time', elapsed);
  text('camera-time', elapsed);
  text('attention-result-title', ended ? '측정 결과' : '현재 집중 상태');
  const resultShown = ended && Number.isInteger(attention.concentrationScore);
  const understandingShown = resultShown && Number.isInteger(attention.understandingScore);
  get('attention-metrics').dataset.results = String(understandingShown);
  get('understanding-metric').hidden = !understandingShown;
  if (understandingShown) text('understanding-result', `${attention.understandingScore} / 5`);
  text('attention-label-title', resultShown ? '집중도' : '감지 상태');
  text('attention-label', resultShown ? `${attention.concentrationScore} / 5` : faceMissing ? '얼굴 없음' : latest);
  const cameraIcon = active ? '/assets/8f8ab.svg' : '/assets/2dfc5.svg';
  if (get('camera-placeholder-icon').getAttribute('src') !== cameraIcon) get('camera-placeholder-icon').src = cameraIcon;
  get('camera-placeholder').dataset.tone = faceMissing ? 'amber' : '';
  text('camera-title', cameraError ? '카메라를 찾을 수 없어요' : faceMissing ? '얼굴이 안 보여요' :
    active ? '카메라 연결 중' : starting ? '카메라 시작 중' : ended ? '측정이 종료됐습니다' : '카메라 대기 중');
  text('camera-description', cameraError ? 'Pi 카메라 케이블을 확인한 뒤 다시 시도해 주세요.' :
    faceMissing ? '카메라 앞에 바르게 앉아 주세요. 이 구간은 집중도 계산에서 빠져요.' :
    active || starting ? '카메라 영상이 준비되면 여기에 표시됩니다.' : ended ? '카메라가 꺼졌습니다.' :
    '측정을 시작하면 여기서 영상과 감지 상태를 확인할 수 있습니다.');
  get('camera-label').hidden = !active || latest === '—';
  if (active) pill('camera-label', faceMissing ? '얼굴 미검출' : latest, faceMissing ? 'amber' : latest === '집중' ? 'green' : 'dark');
  get('camera-note').querySelector('span').textContent = active
    ? '얼굴이 화면을 벗어나면 얼굴 미검출로 표시합니다.' : '측정 시작과 종료에 맞춰 카메라가 켜지고 꺼집니다.';
  renderRatios(attention, active || ended);
  if (message && !pending) setNotice('attention-notice', '측정 상태를 확인해 주세요', message, 'red');
  else if (phase === 'saved') setNotice('attention-notice', '저장 완료', '앱에서 학생의 집중도와 이해도 기록을 확인할 수 있습니다.', 'green');
  else if (phase === 'unsaved') setNotice('attention-notice', '서버 연결을 확인해 주세요', attention.message || '측정 결과가 남아 있습니다. 다시 저장을 눌러 주세요.', 'red');
  else if (saving) setNotice('attention-notice', '서버에 저장 중', '측정 요약을 전송하고 있습니다.', 'blue');
  else if (stopping) setNotice('attention-notice', '카메라 종료 중', '카메라를 끄고 측정 결과를 정리하고 있습니다.', 'blue');
  else if (awaiting) setNotice('attention-notice', '이해도를 골라 주세요', '이해도와 집중도 결과를 함께 저장합니다.');
  else if (phase === 'no_samples') setNotice('attention-notice', '측정 기록 없음', attention.message || '얼굴이 검출된 구간이 없어 저장하지 않았습니다.');
  else if (cameraError) setNotice('attention-notice', '카메라 연결이 필요해요', attention.message || '카메라를 연결한 뒤 다시 확인해 주세요.', 'red');
  else if (phase === 'error') setNotice('attention-notice', '카메라 상태를 확인해 주세요', attention.message || '측정을 시작할 수 없습니다.', 'red');
  else if (cameraBusy) setNotice('attention-notice', '학습지 카메라 사용 중', '촬영이 끝난 뒤 집중도를 측정해 주세요.');
  else if (active || starting) setNotice('attention-notice', '저장 안내', '측정 종료를 누르면 이해도를 입력한 뒤 서버에 저장됩니다.');
  else setNotice('attention-notice', '측정할 준비가 됐나요?', '측정을 시작하면 현재 감지 상태와 비율이 표시됩니다.');
  updatePreview();
  syncUnderstandingDialog();
}

function previewEnabled() {
  return state.panel === 'attention' && !document.hidden && state.online && state.pending.attention !== 'stopping' &&
    state.status.attention.state === 'measuring' && state.status.attention.previewReady;
}

function updatePreview() {
  const image = get('camera-frame');
  if (!previewEnabled()) {
    if (image.hasAttribute('src')) image.removeAttribute('src');
    image.hidden = true;
    get('camera-placeholder').hidden = false;
  } else {
    if (!image.hidden) get('camera-placeholder').hidden = get('camera-placeholder').dataset.tone !== 'amber';
    if (!image.hasAttribute('src') || (image.complete && Date.now() - previewRequestedAt > 450)) {
      previewRequestedAt = Date.now();
      image.src = `/camera.jpg?t=${previewRequestedAt}`;
    }
  }
}

let previewRequestedAt = 0;
get('camera-frame').addEventListener('load', () => {
  if (!previewEnabled()) return;
  get('camera-frame').hidden = false;
  get('camera-placeholder').hidden = get('camera-placeholder').dataset.tone !== 'amber';
});

function selectedUnderstanding() {
  return Number(get('understanding-form').querySelector('input:checked')?.value);
}

function showUnderstandingDialog() {
  const dialog = get('understanding-dialog');
  if (dialog.open) return;
  get('understanding-form').reset();
  dialog.showModal();
  syncUnderstandingDialog();
}

function syncUnderstandingDialog() {
  const dialog = get('understanding-dialog');
  const attention = state.status.attention;
  const active = attention.state === 'measuring' || attention.state === 'awaiting_understanding';
  if (state.panel === 'attention' && !state.pending.attention && attention.state === 'awaiting_understanding' && !dialog.open) {
    showUnderstandingDialog();
  }
  if (!dialog.open) return;
  if (!active || state.panel !== 'attention') {
    dialog.close();
    return;
  }
  const name = get('attention-student').selectedOptions[0]?.textContent || '';
  const subject = attention.subject || get('attention-subject').value;
  const elapsed = `${timeLabel(attention.elapsedSeconds)} 측정`;
  const focus = attention.sampleCount > 0 ? `집중 ${percentage(attention.focusedRatio)}%` : '';
  text('understanding-summary', [get('attention-student').value ? name : '', subject, elapsed, focus].filter(Boolean).join(' · '));
  get('understanding-save').disabled = Boolean(state.pending.attention) || !selectedUnderstanding();
  get('understanding-cancel').disabled = Boolean(state.pending.attention);
  const message = state.messages.attention;
  get('understanding-error').hidden = !message;
  text('understanding-error', message);
}

function continueMeasurement() {
  if (state.pending.attention) return;
  get('understanding-dialog').close();
  if (state.status.attention.state === 'awaiting_understanding') {
    void act('attention', 'starting', '/api/attention/resume', {});
  }
}

get('understanding-form').addEventListener('change', syncUnderstandingDialog);
get('understanding-cancel').addEventListener('click', continueMeasurement);
get('understanding-dialog').addEventListener('cancel', (event) => {
  event.preventDefault();
  continueMeasurement();
});
get('understanding-form').addEventListener('submit', (event) => {
  event.preventDefault();
  const understandingScore = selectedUnderstanding();
  if (!understandingScore || state.pending.attention) return;
  const awaiting = state.status.attention.state === 'awaiting_understanding';
  get('understanding-dialog').close();
  void act('attention', awaiting ? 'saving' : 'stopping',
    awaiting ? '/api/attention/complete' : '/api/attention/stop', { understandingScore });
});
get('camera-frame').addEventListener('error', () => {
  get('camera-frame').hidden = true;
  get('camera-placeholder').hidden = false;
});

let renderedQuestions = '';
function renderQuestions(questions) {
  const key = JSON.stringify(questions);
  if (key === renderedQuestions) return;
  renderedQuestions = key;
  const rows = questions.map((question, index) => {
    const row = document.createElement('tr');
    const recognized = question.recognized?.trim() || '';
    const values = [index + 1, recognized || '인식된 글자 없음', question.expected || '—',
      Number.isFinite(question.similarity) ? `${percentage(question.similarity)}%` : '—',
      question.is_correct ? '정답' : recognized ? '오답' : '미응답'];
    values.forEach((value, cellIndex) => {
      const cell = document.createElement('td');
      cell.textContent = value;
      if (cellIndex === 4) cell.className = question.is_correct ? 'correct' : 'incorrect';
      row.append(cell);
    });
    return row;
  });
  get('ocr-rows').replaceChildren(...rows);
}

function currentOcr() {
  const actual = state.status.ocr;
  return actual.state === 'saved' && state.dismissedOcrRecord === (actual.recordId ?? actual.submissionId ?? 'saved')
    ? { state: 'idle' } : actual;
}

function attentionOwnsCamera() {
  const phase = state.pending.attention ?? state.status.attention.state;
  return ['starting', 'measuring', 'stopping'].includes(phase);
}

function canShowOcr() {
  return state.panel === 'ocr' && !document.hidden && state.online;
}

async function prepareOcrPreview() {
  if (!state.needsOcrPreview || !canShowOcr() || attentionOwnsCamera() || state.pending.ocr ||
    state.startingOcrPreview || state.stoppingOcrPreview || state.imageFile || currentOcr().state !== 'idle') return;
  state.needsOcrPreview = false;
  state.startingOcrPreview = true;
  try {
    await act('ocr', 'previewing', '/api/ocr/preview/start', {});
  } finally {
    state.startingOcrPreview = false;
    if (!canShowOcr()) stopOcrPreview();
    render();
  }
}

function stopOcrPreview() {
  if (state.stoppingOcrPreview || state.status.ocr.state !== 'previewing') return;
  state.stoppingOcrPreview = true;
  void request('/api/ocr/preview/stop', {
    method: 'POST', headers: { 'Content-Type': 'application/json' }, body: '{}', keepalive: true,
  }).then((value) => {
    if (state.status.ocr.state === 'previewing') {
      state.revision += 1;
      state.status.ocr = value;
    }
  }).catch(() => {}).finally(() => {
    state.stoppingOcrPreview = false;
    render();
  });
}

let ocrPreviewRequestedAt = 0;
function updateOcrImages(ocr) {
  const photo = get('worksheet-image');
  const live = get('worksheet-live');
  const imageSource = state.imageUrl || (ocr.captureId ? `/api/ocr/photo.jpg?captureId=${encodeURIComponent(ocr.captureId)}` : '');
  const liveEnabled = canShowOcr() && !state.imageFile && ocr.state === 'previewing' && ocr.previewReady;

  if (!liveEnabled) {
    live.hidden = true;
    live.removeAttribute('src');
  } else if (!live.hasAttribute('src') || (live.complete && Date.now() - ocrPreviewRequestedAt > 450)) {
    ocrPreviewRequestedAt = Date.now();
    live.src = `/api/ocr/preview.jpg?t=${ocrPreviewRequestedAt}`;
  }

  if (!canShowOcr() || !imageSource) {
    photo.hidden = true;
    photo.removeAttribute('src');
  } else if (imageSource !== photo.getAttribute('src')) {
    photo.hidden = true;
    photo.src = imageSource;
  }
  get('worksheet-guide').hidden = Boolean(imageSource) && !photo.hidden;
}

get('worksheet-live').addEventListener('load', () => {
  if (canShowOcr() && currentOcr().state === 'previewing' && !state.imageFile) get('worksheet-live').hidden = false;
});
get('worksheet-live').addEventListener('error', () => { get('worksheet-live').hidden = true; });
window.addEventListener('pagehide', stopOcrPreview);
document.addEventListener('visibilitychange', () => {
  if (document.hidden) stopOcrPreview();
  else if (state.panel === 'ocr') state.needsOcrPreview = true;
  render();
  void prepareOcrPreview();
});

function renderOcr() {
  const ocr = currentOcr();
  const pending = state.pending.ocr;
  const phase = pending ?? ocr.state;
  const active = Boolean(pending) || ocrActive.has(phase);
  const demo = state.status.demoMode === true;
  const message = state.messages.ocr;
  const ready = Boolean(ocr.captureId || (demo && state.imageFile));
  const reviewed = ready && !get('worksheet-image').hidden;
  const previewReady = phase === 'previewing' && ocr.previewReady;
  const canCapture = state.online && !attentionOwnsCamera() && !state.stoppingOcrPreview && (phase !== 'previewing' || previewReady);
  const hasResult = Number.isInteger(ocr.score) && Number.isInteger(ocr.total) && ocr.total > 0 && phase !== 'grading';
  const button = get('ocr-action');
  const retake = get('ocr-retake');
  get('ocr-student').disabled = active || state.listsLoading || state.students.length === 0;
  get('ocr-subject').disabled = active;
  get('ocr-file').disabled = active || !demo;
  get('ocr-template').disabled = active || state.listsLoading || state.templates.length === 0;
  get('worksheet-demo').hidden = !demo;
  get('worksheet-demo').parentElement.dataset.demo = String(demo);
  get('worksheet-picker').setAttribute('aria-disabled', String(active));
  const pickerIcon = active ? '/assets/0e5d1.svg' : '/assets/3d51f.svg';
  const pickerImage = get('worksheet-picker').querySelector('img');
  if (pickerImage.getAttribute('src') !== pickerIcon) pickerImage.src = pickerIcon;
  button.disabled = active || (phase === 'unsaved' ? !state.online : phase !== 'saved' && (ready
    ? !state.online || !reviewed || !get('ocr-student').value || !get('ocr-template').value : !canCapture));
  retake.hidden = !ready || hasResult || active;
  retake.disabled = !canCapture && !state.imageFile;
  text('ocr-action', phase === 'grading' ? '채점 중…' : phase === 'saving' ? '저장 중…' : phase === 'capturing' ? '촬영 중…' :
    phase === 'saved' ? '새 학습지' : phase === 'unsaved' ? '다시 저장' : ready ? '채점하기' : '학습지 촬영');
  pill('ocr-badge', ...(phase === 'previewing' ? statusLabels.idle : statusLabels[phase] || statusLabels.idle));
  pill('worksheet-badge', ready ? state.imageFile ? '시연용 이미지' : '촬영 완료' : previewReady ? '카메라 켜짐' :
    phase === 'camera_error' ? '연결 안 됨' : active || phase === 'previewing' ? '카메라 확인 중' : '카메라 꺼짐',
    ready ? 'green' : phase === 'camera_error' ? 'red' : previewReady ? 'blue' : '');
  text('worksheet-name', state.imageFile?.name || '학습지 이미지 선택');
  get('worksheet-stage').dataset.unavailable = String(!previewReady && !ready);
  text('worksheet-caption', ready ? state.imageFile ? '선택한 사진' : '찍힌 사진' : phase === 'camera_error' ? '카메라 연결을 확인해 주세요' :
    attentionOwnsCamera() ? '집중도 측정 중에는 카메라를 함께 사용할 수 없어요' :
    phase === 'previewing' && !previewReady ? '카메라를 준비하고 있습니다' : '학습지를 점선 안에 맞춰 주세요');
  const demoNote = demo ? ' 시연 모드에서는 이미지 파일로도 채점할 수 있어요.' : '';
  text('worksheet-note', (ready ? '글자가 흐리거나 잘렸으면 다시 찍기를 눌러 주세요.' :
    '촬영한 사진은 Pi 안에서만 채점하고, 서버에는 채점 결과만 보내요.') + demoNote);
  get('ocr-empty').hidden = hasResult;
  get('ocr-results').hidden = !hasResult;
  if (hasResult) {
    text('ocr-score', `${ocr.score} / ${ocr.total}`);
    renderQuestions(Array.isArray(ocr.questions) ? ocr.questions : []);
    get('ocr-notice').hidden = !['saved', 'unsaved', 'saving'].includes(phase) && !message;
    if (message) setNotice('ocr-notice', '채점 상태를 확인해 주세요', message, 'red');
    else if (phase === 'saved') setNotice('ocr-notice', '저장 완료', '앱에서 문항별 인식 결과를 확인할 수 있습니다.', 'green');
    else if (phase === 'unsaved') setNotice('ocr-notice', '서버 연결을 확인해 주세요', ocr.message || '채점 결과가 남아 있습니다. 다시 저장을 눌러 주세요.', 'red');
    else if (phase === 'saving') setNotice('ocr-notice', '서버에 저장 중', '채점 결과와 오답 기록을 전송하고 있습니다.', 'blue');
  } else {
    text('ocr-empty-title', phase === 'camera_error' && !ready ? '카메라 연결이 필요해요' :
      message || phase === 'error' ? '학습지를 확인해 주세요' :
      phase === 'grading' ? '답안 글자를 읽고 있습니다' : phase === 'capturing' ? '학습지를 촬영하고 있습니다' :
      ready ? '사진을 확인해 주세요' : '학습지를 찍어 주세요');
    text('ocr-empty-message', message || (phase === 'camera_error' && !ready ? ocr.message || 'Pi의 USB 카메라 연결을 확인해 주세요.' :
      phase === 'error' ? ocr.message || '채점하지 못했습니다.' : phase === 'grading' ? '채점이 끝나면 결과를 서버에 저장합니다.' :
      ready ? '채점하기를 누르면 문항별 인식 글자와 판정이 표시됩니다.' : '촬영한 뒤 사진을 확인하고 채점할 수 있어요.'));
  }
  updateOcrImages(ocr);
}

function render() {
  const demo = state.status.demoMode === true;
  if (!demo && state.imageFile) clearImage();
  pill('connection-badge', !state.connectionChecked ? '연결 확인 중' : state.online ? demo ? '시연 모드' : 'Pi 연결됨' : '연결 끊김',
    state.online ? demo ? '' : 'green' : state.connectionChecked ? 'red' : '');
  const listMessage = state.listErrors.students || (state.panel === 'ocr' ? state.listErrors.templates : '') ||
    (!state.listsLoading && !state.students.length ? '학원에 등록된 학생이 없습니다.' : '') ||
    (!state.listsLoading && state.panel === 'ocr' && !state.templates.length ? 'Pi에 등록된 문항 템플릿이 없습니다.' : '');
  get('list-notice').hidden = !listMessage;
  text('list-message', listMessage);
  get('reload-lists').disabled = state.listsLoading;
  renderAttention();
  renderOcr();
}

function clearImage() {
  if (state.imageUrl) URL.revokeObjectURL(state.imageUrl);
  state.imageUrl = null;
  state.imageFile = null;
  get('worksheet-image').removeAttribute('src');
  get('worksheet-image').hidden = true;
}

function setImage() {
  clearImage();
  if (state.status.demoMode !== true) return;
  const file = get('ocr-file').files[0];
  state.messages.ocr = '';
  if (file) {
    if (!['image/jpeg', 'image/png'].includes(file.type) || file.size > maximumImageBytes || file.size === 0) {
      state.messages.ocr = '6MB 이하의 JPG 또는 PNG 학습지 이미지를 선택해 주세요.';
      get('ocr-file').value = '';
    } else {
      state.imageFile = file;
      state.imageUrl = URL.createObjectURL(file);
      get('worksheet-image').src = state.imageUrl;
      stopOcrPreview();
    }
  }
  render();
}

get('worksheet-image').addEventListener('load', () => {
  if (!canShowOcr()) return;
  const image = get('worksheet-image');
  if (state.imageFile && image.naturalWidth * image.naturalHeight > 12000000) {
    clearImage();
    get('ocr-file').value = '';
    state.messages.ocr = '1200만 화소 이하의 학습지 이미지를 선택해 주세요.';
    render();
    return;
  }
  image.hidden = false;
  render();
});
get('worksheet-image').addEventListener('error', () => {
  if (state.imageFile) {
    clearImage();
    get('ocr-file').value = '';
    state.messages.ocr = '학습지 이미지를 열 수 없습니다. 다른 파일을 선택해 주세요.';
  } else if (canShowOcr() && currentOcr().captureId) {
    get('worksheet-image').hidden = true;
    state.messages.ocr = '촬영한 사진을 불러오지 못했습니다. 다시 찍기를 눌러 주세요.';
  }
  render();
});
get('ocr-file').addEventListener('change', setImage);

function readDataUrl(file) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.addEventListener('load', () => resolve(reader.result));
    reader.addEventListener('error', () => reject(new Error('학습지 파일을 읽을 수 없습니다. 다시 선택해 주세요.')));
    reader.readAsDataURL(file);
  });
}

get('attention-form').addEventListener('submit', (event) => {
  event.preventDefault();
  if (get('attention-action').disabled) return;
  const phase = state.status.attention.state;
  if (phase === 'measuring') {
    showUnderstandingDialog();
  } else if (phase === 'unsaved') void act('attention', 'saving', '/api/attention/retry', {});
  else void act('attention', 'starting', '/api/attention/start', {
    studentId: Number(get('attention-student').value),
    subject: get('attention-subject').value,
  });
});

get('ocr-retake').addEventListener('click', () => {
  if (get('ocr-retake').disabled) return;
  if (state.imageFile && state.status.demoMode) {
    clearImage();
    get('ocr-file').value = '';
    get('ocr-file').click();
    render();
  } else {
    void act('ocr', 'capturing', '/api/ocr/capture', {});
  }
});

get('ocr-form').addEventListener('submit', async (event) => {
  event.preventDefault();
  if (get('ocr-action').disabled) return;
  const current = state.status.ocr;
  if (current.state === 'unsaved') {
    void act('ocr', 'saving', '/api/ocr/retry', {});
    return;
  }
  const recordKey = current.recordId ?? current.submissionId ?? 'saved';
  if (current.state === 'saved' && state.dismissedOcrRecord !== recordKey) {
    state.dismissedOcrRecord = recordKey;
    state.messages.ocr = '';
    clearImage();
    get('ocr-file').value = '';
    state.needsOcrPreview = true;
    render();
    void prepareOcrPreview();
    return;
  }
  const file = state.status.demoMode ? state.imageFile : null;
  if (!file && !current.captureId) {
    void act('ocr', 'capturing', '/api/ocr/capture', {});
    return;
  }
  const selection = {
    studentId: Number(get('ocr-student').value),
    subject: get('ocr-subject').value,
    templateId: get('ocr-template').value,
  };
  if (!file) {
    void act('ocr', 'grading', '/api/ocr', { ...selection, captureId: current.captureId });
    return;
  }
  state.pending.ocr = 'grading';
  state.messages.ocr = '';
  render();
  try {
    const image = await readDataUrl(file);
    state.pending.ocr = null;
    await act('ocr', 'grading', '/api/ocr', { ...selection, image });
  } catch (error) {
    state.pending.ocr = null;
    state.messages.ocr = error.message;
    render();
  }
});

for (const panel of panels) {
  get(`${panel}-tab`).addEventListener('click', () => selectPanel(panel));
  get(`${panel}-tab`).addEventListener('keydown', (event) => {
    const index = panels.indexOf(panel);
    const destinations = { ArrowRight: panels[(index + 1) % panels.length], ArrowLeft: panels[(index + panels.length - 1) % panels.length], Home: panels[0], End: panels[panels.length - 1] };
    if (!(event.key in destinations)) return;
    event.preventDefault();
    selectPanel(destinations[event.key]);
    get(`${state.panel}-tab`).focus();
  });
  get(`${panel}-form`).addEventListener('change', () => {
    state.messages[panel] = '';
    render();
  });
}
get('ocr-template').addEventListener('change', () => { state.messages.ocr = ''; render(); });
get('reload-lists').addEventListener('click', loadLists);

fillSubjects('attention-subject', '수학');
fillSubjects('ocr-subject', '국어');
render();
void pollStatus();
void loadLists();
