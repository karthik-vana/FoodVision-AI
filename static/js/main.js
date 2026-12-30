'use strict';

const $ = (id) => document.getElementById(id);
const all = (selector) => document.querySelectorAll(selector);
function node(tag, text) {
  const el = document.createElement(tag);
  if (text !== undefined) el.textContent = text;
  return el;
}
const theme = document.documentElement;
function themeLabel() {
  $('theme').setAttribute(
    'aria-label',
    'Switch to ' + (theme.dataset.theme === 'dark' ? 'light' : 'dark') + ' theme',
  );
}
themeLabel();
$('theme').onclick = () => {
  theme.dataset.theme = theme.dataset.theme === 'dark' ? 'light' : 'dark';
  try {
    localStorage.setItem('theme', theme.dataset.theme);
  } catch {
    /* Session-only preference. */
  }
  themeLabel();
};

let foods, models, currentFile, imageURL, request, prediction, activeFood;
let revision = 0;
const formats = { 'image/jpeg': 'jpg', 'image/png': 'png', 'image/webp': 'webp', 'image/bmp': 'bmp' };
const numeric = new Intl.NumberFormat('en', { maximumFractionDigits: 1 });
function notice(text, retry) {
  const area = $('alert');
  area.hidden = !text;
  area.textContent = text || '';
  if (retry) {
    const button = node('button', 'Retry');
    button.onclick = retry;
    area.append(button);
  }
  if (text) area.scrollIntoView({ block: 'nearest' });
}

async function loadCatalog() {
  notice();
  try {
    const response = await fetch('/api/foods', { signal: AbortSignal.timeout(15000) });
    if (!response.ok) throw Error();
    const data = await response.json();
    foods = data.foods;
    models = data.models;
    const groups = [
      ['FoodVision', ['plus', 'foodvision']],
      ['Retrained networks', Object.keys(models).filter((key) => key.endsWith('_refit'))],
      ['Original networks', ['vgg16', 'resnet', 'custom_cnn']],
      ['Text comparison', ['clip']],
    ];
    $('model').replaceChildren();
    for (const [label, keys] of groups) {
      const group = node('optgroup');
      group.label = label;
      for (const key of keys) {
        if (models[key]) group.append(new Option(models[key], key, false, key === data.default));
      }
      if (group.children.length) $('model').append(group);
    }
    if (models[data.default]) $('model').value = data.default;
    updateModelPicker();
    if (!models[data.default])
      notice('Photo analysis is unavailable. You can still explore the food library.', loadCatalog);
    return true;
  } catch {
    notice('The food library could not load. Check your connection and retry.', loadCatalog);
    return false;
  }
}
let initial = loadCatalog();
async function ready() {
  if (!foods) await initial;
  if (!foods) return loadCatalog();
  return true;
}

all('[data-close]').forEach((button) => (button.onclick = () => button.closest('dialog').close()));
all('[data-help]').forEach((button) => (button.onclick = () => $('help').showModal()));
function openAbout() {
  $('about').showModal();
  $('about').scrollTop = 0;
}
all('[data-about]').forEach((button) => (button.onclick = openAbout));
if (location.pathname === '/about') openAbout();
all('[data-library]').forEach(
  (button) =>
    (button.onclick = async () => {
      if (!(await ready())) return;
      $('library').showModal();
      libraryMode(false);
    }),
);
function renderLibrary() {
  const query = $('filter').value.trim().toLowerCase().replaceAll('_', ' ');
  const list = $('foods');
  list.replaceChildren();
  for (const [key, food] of Object.entries(foods)) {
    if (!food.name.toLowerCase().includes(query)) continue;
    const button = node('button');
    const img = node('img');
    img.onerror = () => {
      img.onerror = null;
      img.src = '/static/gallery/' + key + '/1.webp';
    };
    img.src = food.photo;
    img.alt = '';
    img.loading = 'lazy';
    button.append(img, food.name);
    button.onclick = () => {
      if (photoMode) return showGallery(key);
      $('library').close();
      cancelPending();
      if (!currentFile) {
        $('modelLabel').hidden = true;
        $('photo').src = food.photo;
        $('photo').alt = food.name;
        $('quality').textContent = 'Food library illustration';
      }
      showNutrition(key, 'Selected manually');
    };
    list.append(button);
  }
  $('empty').hidden = !!list.children.length;
}
$('filter').oninput = renderLibrary;

function showWorkspace() {
  notice();
  $('workspace').hidden = false;
  $('intro').hidden = $('examples').hidden = true;
}
function focusHeading(id) {
  $(id).focus({ preventScroll: true });
  if (innerWidth <= 740 && id === 'dish') $(id).scrollIntoView({ block: 'center' });
  else window.scrollTo(0, 0);
}
function cancelPending() {
  revision++;
  request?.abort();
  request = null;
  busy(false);
}
function clearPhoto() {
  cancelPending();
  if (imageURL) URL.revokeObjectURL(imageURL);
  currentFile = prediction = imageURL = null;
  $('photo').removeAttribute('src');
  $('quality').className = '';
  $('grams').value = 100;
  $('options').replaceChildren();
  $('predictions').open = false;
}
$('reset').onclick = () => {
  clearPhoto();
  notice();
  $('workspace').hidden = true;
  $('intro').hidden = $('examples').hidden = false;
  document.querySelector('[data-upload]').focus({ preventScroll: true });
  window.scrollTo(0, 0);
};
all('[data-upload]').forEach((button) => (button.onclick = () => $('upload').click()));
for (const input of [$('upload'), $('camera')]) {
  input.onchange = () => {
    const file = input.files[0];
    input.value = '';
    if (file) prepare(file);
  };
}
function inspect(img) {
  const w = img.naturalWidth,
    h = img.naturalHeight;
  if (Math.min(w, h) < 64 || Math.max(w, h) > 8192 || w * h > 16000000)
    throw Error('Choose a photo at least 64 px per side and up to 16 megapixels.');
  const canvas = node('canvas');
  canvas.width = canvas.height = 96;
  const ctx = canvas.getContext('2d');
  ctx.drawImage(img, 0, 0, 96, 96);
  const data = ctx.getImageData(0, 0, 96, 96).data;
  let light = 0,
    edges = 0;
  for (let i = 0; i < data.length; i += 4) {
    light += (data[i] + 2 * data[i + 1] + data[i + 2]) / 4;
    if (i % 384) edges += Math.abs(data[i + 1] - data[i - 3]);
  }
  light /= 96 * 96;
  if (light < 42) return 'Too dark. Try more light.';
  if (light > 228) return 'Very bright. Avoid glare.';
  if (edges / 9120 < 5) return 'Low detail. Check focus or move closer.';
  if (Math.min(w, h) < 200) return 'Small image. A larger photo may work better.';
  return '';
}
async function prepare(file, automatic = false) {
  if (!formats[file.type]) return notice('Choose a JPEG, PNG, WebP or BMP file.');
  const limit = Number(document.body.dataset.limit);
  if (!file.size || file.size > limit * 1024 * 1024)
    return notice(`Choose a non-empty photo up to ${limit} MB.`);
  cancelPending();
  const version = revision;
  const url = URL.createObjectURL(file);
  const test = new Image();
  test.src = url;
  try {
    await test.decode();
    const quality = inspect(test);
    if (!(await ready()) || version !== revision) return;
    clearPhoto();
    currentFile = file;
    updateModelPicker();
    imageURL = url;
    $('photo').src = url;
    $('photo').alt = 'Meal selected for analysis';
    $('quality').textContent = quality || 'Lighting and detail look good';
    $('quality').className = quality ? 'warn' : '';
    $('review').hidden = false;
    $('nutrition').hidden = true;
    $('reviewTitle').textContent = 'Ready to scan?';
    $('message').textContent =
      'Center one dish in the photo for a better match. Your photo is discarded after analysis.';
    $('analyze').textContent = 'Analyze photo';
    $('analyze').hidden = false;
    showWorkspace();
    focusHeading('reviewTitle');
    if (automatic) analyze();
  } catch (error) {
    if (version === revision)
      notice(
        error.name === 'Error'
          ? error.message
          : 'Cannot read this image. Export it as a JPEG or PNG and retry.',
      );
  } finally {
    if (url !== imageURL) URL.revokeObjectURL(url);
  }
}
all('[data-sample]').forEach(
  (button) =>
    (button.onclick = async () => {
      const version = ++revision;
      try {
        const response = await fetch(button.querySelector('img').src);
        if (!response.ok) throw Error();
        const blob = await response.blob();
        if (version === revision) prepare(new File([blob], 'sample.jpg', { type: blob.type }), true);
      } catch {
        notice('Could not load the sample. Check your connection and retry.', () => button.click());
      }
    }),
);
let depth = 0;
window.addEventListener('dragenter', (e) => {
  if (e.dataTransfer.types.includes('Files') && !document.querySelector('dialog[open]')) {
    depth++;
    $('drop').hidden = false;
  }
});
window.addEventListener('dragover', (e) => e.preventDefault());
window.addEventListener('dragleave', () => {
  if (--depth <= 0) {
    depth = 0;
    $('drop').hidden = true;
  }
});
window.addEventListener('drop', (e) => {
  e.preventDefault();
  depth = 0;
  $('drop').hidden = true;
  if (document.querySelector('dialog[open]')) return;
  if (e.dataTransfer.files.length !== 1) return notice('Drop one image at a time.');
  prepare(e.dataTransfer.files[0]);
});

function busy(value) {
  $('scan').hidden = $('cancel').hidden = !value;
  $('analyze').disabled = $('model').disabled = value;
  $('review').setAttribute('aria-busy', String(value));
}
function choices() {
  const el = $('options');
  el.className = 'choices';
  el.replaceChildren();
  for (const item of prediction.alternatives) {
    const button = node('button', foods[item.food].name);
    button.append(node('span', percent(item.confidence)));
    button.onclick = () => showNutrition(item.food, 'Selected from suggestions');
    el.append(button);
  }
}
const percent = (score) => numeric.format(score * 100) + '%';
async function analyze() {
  if (!currentFile || request) return;
  $('review').hidden = false;
  $('nutrition').hidden = true;
  $('analyze').hidden = false;
  $('compare').hidden = true;
  prediction = null;
  const payload = new FormData();
  payload.append('image', currentFile, 'meal.' + formats[currentFile.type]);
  if ($('model').value) payload.append('model', $('model').value);
  const control = new AbortController();
  const version = revision;
  request = control;
  const timeout = setTimeout(() => control.abort(), 45000);
  busy(true);
  $('reviewTitle').textContent = 'Analyzing your photo…';
  $('message').textContent = 'Checking for a supported dish and comparing possible matches.';
  $('analyze').textContent = 'Analyzing…';
  try {
    const response = await fetch('/predict', { method: 'POST', body: payload, signal: control.signal });
    const result = await response.json();
    if (revision !== version) return;
    if (!response.ok) throw Error(result.error || 'Analysis failed. Please retry.');
    prediction = result;
    if (result.alternatives.length) {
      const best = result.alternatives[0];
      const confidence = result.decision === 'uncertain' ? ' · Tentative' : '';
      showNutrition(best.food, models[result.model] + ' · ' + percent(best.confidence) + ' score' + confidence);
    } else {
      $('analyze').hidden = true;
      $('reviewTitle').textContent = 'No clear match';
      $('message').textContent =
        (result.decision === 'nonfood'
          ? 'This may not be food. '
          : 'This dish may be outside our library. ') +
        'Try a closer photo of one dish, or choose a food manually.';
      focusHeading('reviewTitle');
    }
  } catch (err) {
    if (version !== revision) return;
    $('reviewTitle').textContent = 'Couldn’t finish the scan';
    $('message').textContent =
      err.name === 'Error' ? err.message : 'The request timed out or lost its connection. Please retry.';
    $('analyze').textContent = 'Retry analysis';
    focusHeading('reviewTitle');
  } finally {
    clearTimeout(timeout);
    if (version === revision) {
      request = null;
      busy(false);
    }
  }
}
$('analyze').onclick = analyze;
function updateModelPicker() {
  const key = $('model').value;
  $('modelLabel').hidden = !currentFile || Object.keys(models).length <= 1;
  const tips = {
    plus: 'Recommended for accuracy. Combines a full photo with a center crop. Takes a little longer.',
    foodvision: 'Faster scan using a classifier trained on all 34 dishes.',
    clip: 'Compares the photo directly with text descriptions.',
    vgg16: 'Original VGG16 network. Less accurate than FoodVision Plus on the test photos.',
    vgg16_refit: 'New classifier trained on 510 photos using the original VGG16 features.',
    resnet_refit: 'New classifier trained on 510 photos using the original ResNet50 features.',
    resnet: 'Original ResNet50 network. Poor results in testing, even at high scores.',
    custom_cnn: 'Original Custom CNN. Useful for comparing results. Accuracy was low in testing.',
  };
  $('modelNote').textContent = tips[key] || '';
  if (key.endsWith('_refit') || ['vgg16', 'resnet', 'custom_cnn'].includes(key)) {
    $('modelNote').textContent += ' The first scan may take longer.';
  }
  $('compare').hidden = !prediction || key === prediction.model;
}
$('model').onchange = updateModelPicker;
$('compare').onclick = analyze;
$('cancel').onclick = () => {
  cancelPending();
  $('reviewTitle').textContent = 'Analysis canceled';
  $('message').textContent = 'The server may finish processing a photo already sent.';
  $('analyze').textContent = 'Retry analysis';
  $('analyze').focus();
};

function showNutrition(key, method) {
  showWorkspace();
  activeFood = foods[key];
  $('nutrition').hidden = false;
  $('review').hidden = true;
  $('method').textContent = method;
  updateModelPicker();
  $('dish').textContent = activeFood.name;
  $('predictions').hidden = !prediction?.alternatives.length;
  if (prediction) choices();
  all('#nutrition details').forEach((item) => (item.open = false));
  const ingredients = activeFood.ingredients;
  $('basis').textContent =
    ingredients.length === 1
      ? 'USDA FoodData Central, SR Legacy. Reference food per 100 g.'
      : 'Illustrative recipe per 100 g using USDA FoodData Central ingredients. Substitutions and proportions are assumptions.';
  $('sources').replaceChildren(
    ...ingredients.map((item) => {
      const line = node('li', item.grams + ' g · ');
      const link = node('a', item.name);
      link.href = 'https://fdc.nal.usda.gov/food-details/' + item.fdc_id + '/nutrients';
      link.target = '_blank';
      link.rel = 'noopener noreferrer';
      line.append(link);
      return line;
    }),
  );
  $('disclaimer').textContent =
    (prediction ? 'Check the dish before using these estimates. ' : '') +
    'Portion weight starts at 100 g. Recipes vary. These estimates cannot determine allergens or medical needs.';
  if (!$('grams').checkValidity()) $('grams').value = 100;
  recalculate();
  focusHeading('dish');
}
function recalculate() {
  const amount = $('grams');
  const valid = amount.checkValidity();
  $('range').hidden = valid;
  $('values').hidden = !valid;
  $('less').disabled = amount.valueAsNumber === 1;
  $('more').disabled = amount.valueAsNumber === 2000;
  if (!valid) return;
  const values = activeFood.per_100g;
  const grams = amount.valueAsNumber / 100;
  $('cal').textContent = numeric.format(Math.round(values.calories_kcal * grams));
  $('macros').replaceChildren();
  ['Protein', 'Carbs', 'Fat'].forEach((label, index) => {
    const v = values[label.toLowerCase() + '_g'];
    const item = node('span', label);
    item.append(node('strong', numeric.format(v * grams) + ' g'));
    $('macros').append(item);
    all('.bars i')[index].style.flexGrow = v * (index === 2 ? 9 : 4);
  });
  $('micros').replaceChildren();
  for (const [id, name, unit] of [
    ['fiber_g', 'Fiber', 'g'],
    ['sugar_g', 'Sugars', 'g'],
    ['calcium_mg', 'Calcium', 'mg'],
    ['iron_mg', 'Iron', 'mg'],
    ['potassium_mg', 'Potassium', 'mg'],
    ['vitamin_a_ug_rae', 'Vitamin A', 'µg RAE'],
    ['vitamin_c_mg', 'Vitamin C', 'mg'],
  ]) {
    $('micros').append(
      node('dt', name),
      node('dd', id in values ? numeric.format(values[id] * grams) + ' ' + unit : 'Unavailable'),
    );
  }
}
$('grams').oninput = recalculate;
for (const [id, amount] of [
  ['less', -25],
  ['more', 25],
]) {
  $(id).onclick = () => {
    const weight = $('grams').valueAsNumber;
    const start = Number.isFinite(weight) ? Math.round(weight) : 100;
    $('grams').value = Math.min(2000, Math.max(1, start + amount));
    recalculate();
  };
}
const camera = $('viewfinder');
const video = $('video');
let cameraSession = 0;
function stopCamera() {
  cameraSession++;
  video.srcObject?.getTracks().forEach((track) => track.stop());
  video.srcObject = null;
  $('capture').disabled = true;
}
camera.onclose = stopCamera;
$('snap').onclick = async () => {
  if (!navigator.mediaDevices?.getUserMedia) return $('camera').click();
  const session = ++cameraSession;
  camera.showModal();
  $('camStatus').textContent = 'Allow camera access to frame your meal.';
  try {
    const stream = await navigator.mediaDevices.getUserMedia({
      video: { facingMode: { ideal: 'environment' } },
      audio: false,
    });
    if (!camera.open || session !== cameraSession) return stream.getTracks().forEach((t) => t.stop());
    video.srcObject = stream;
    await video.play();
    if (session !== cameraSession) return;
    $('capture').disabled = false;
    $('camStatus').textContent = 'Center one dish in the frame.';
  } catch {
    if (session !== cameraSession) return;
    stopCamera();
    $('camStatus').textContent =
      'Camera unavailable. Allow camera access in your browser or use the photo picker.';
  }
};
$('capture').onclick = () => {
  const canvas = node('canvas');
  canvas.width = video.videoWidth;
  canvas.height = video.videoHeight;
  canvas.getContext('2d').drawImage(video, 0, 0);
  camera.close();
  canvas.toBlob(
    (blob) =>
      blob
        ? prepare(new File([blob], 'meal.jpg', { type: 'image/jpeg' }))
        : notice('Unable to capture. Try again.'),
    'image/jpeg',
    0.9,
  );
};
$('fallback').onclick = () => {
  camera.close();
  $('camera').click();
};
window.addEventListener('pagehide', () => {
  if (camera.open) camera.close();
  stopCamera();
  clearPhoto();
  $('workspace').hidden = true;
  $('intro').hidden = $('examples').hidden = false;
});

// Gallery labels are for browsing only. Only the file bytes and model reach inference.
let photoMode = false;
let libraryVersion = 0;
let draggedExample = null;
const dropTarget = $('galleryDrop');
function libraryMode(photos) {
  photoMode = photos;
  libraryVersion++;
  $('gallery').hidden = true;
  $('libraryList').hidden = false;
  $('filter').value = '';
  $('lookup').setAttribute('aria-pressed', String(!photos));
  $('examplesMode').setAttribute('aria-pressed', String(photos));
  $('libraryHint').textContent = photos
    ? 'Choose a dish to try 10 photos in the analyzer.'
    : 'Choose a dish to see nutrition estimates.';
  renderLibrary();
  $('foods').scrollTop = 0;
  $('filter').focus();
}
$('lookup').onclick = () => libraryMode(false);
$('examplesMode').onclick = () => libraryMode(true);
$('backFoods').onclick = () => libraryMode(true);
$('library').onclose = () => {
  libraryVersion++;
  endDrag();
};
function endDrag() {
  draggedExample = null;
  dropTarget.classList.remove('over');
}
async function chooseExample(url) {
  if (!$('library').open || $('gallery').hidden) return;
  const version = ++libraryVersion;
  $('galleryHint').textContent = 'Loading photo…';
  try {
    const response = await fetch(url, { signal: AbortSignal.timeout(15000) });
    if (!response.ok) throw Error();
    const blob = await response.blob();
    if (libraryVersion !== version) return;
    $('library').close();
    await prepare(new File([blob], 'example.webp', { type: 'image/webp' }));
  } catch {
    if (version === libraryVersion)
      $('galleryHint').textContent = 'Could not load the photo. Select it again to retry.';
  }
}
dropTarget.ondragover = (event) => {
  if (!draggedExample) return;
  event.preventDefault();
  event.dataTransfer.dropEffect = 'copy';
  dropTarget.classList.add('over');
};
dropTarget.ondragleave = () => dropTarget.classList.remove('over');
dropTarget.ondrop = (event) => {
  event.preventDefault();
  event.stopPropagation();
  if (draggedExample) chooseExample(draggedExample);
  endDrag();
};
async function showGallery(key) {
  const version = ++libraryVersion;
  const name = foods[key].name;
  $('libraryList').hidden = true;
  $('gallery').hidden = false;
  $('galleryTitle').textContent = name;
  $('galleryTitle').focus();
  $('galleryHint').textContent = 'Loading examples…';
  $('tiles').replaceChildren();
  $('credits').open = false;
  $('credits').hidden = true;
  $('creditList').replaceChildren();
  const path = '/static/gallery/' + key + '/';
  try {
    const response = await fetch(path + 'index.json', { signal: AbortSignal.timeout(15000) });
    if (!response.ok) throw Error();
    const rows = await response.json();
    if (version !== libraryVersion) return;
    for (const [index, item] of rows.entries()) {
      const url = path + (index + 1) + '.webp';
      const btn = node('button');
      btn.setAttribute('aria-label', 'Use ' + name + ' photo ' + (index + 1));
      const photo = node('img');
      photo.src = url;
      photo.alt = '';
      photo.draggable = false;
      btn.draggable = true;
      btn.ondragstart = (event) => {
        draggedExample = url;
        event.dataTransfer.setData('text/plain', url);
        event.dataTransfer.effectAllowed = 'copy';
      };
      btn.ondragend = endDrag;
      btn.onclick = () => chooseExample(url);
      btn.append(photo, node('span', String(index + 1)));
      $('tiles').append(btn);
      const li = node('li');
      const attribution = node('a', item.author || 'Wikimedia Commons');
      attribution.href = item.source;
      attribution.target = '_blank';
      attribution.rel = 'noopener noreferrer';
      li.append(attribution, ' · ');
      const license = node(item.license_url ? 'a' : 'span', item.license);
      if (item.license_url) {
        license.href = item.license_url;
        license.target = '_blank';
        license.rel = 'noopener noreferrer';
      }
      li.append(license);
      $('creditList').append(li);
    }
    $('galleryHint').textContent = 'Tap a photo or drag it below. Choose your model on the next screen.';
    $('credits').hidden = false;
  } catch {
    if (version !== libraryVersion) return;
    $('galleryHint').textContent = 'Photos could not load. ';
    const btn = node('button', 'Retry');
    btn.className = 'link';
    btn.onclick = () => showGallery(key);
    $('galleryHint').append(btn);
  }
}
