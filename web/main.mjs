const $ = id => document.getElementById(id);
const examples = [
  ['beach.jpg', 'Dog in Chacachacare'],
  ['cat.jpg', 'Tabby cat'],
  ['person.png', 'Eileen Collins'],
  ['dog.jpg', 'Golden retriever Carlos'],
  ['chelsea.png', 'Chelsea'],
  ['crew.jpg', 'STS-114 crew'],
  ['camera.png', 'Photographer'],
  ['golden.jpg', 'Golden retriever'],
  ['burmese.jpg', 'Chocolate Burmese'],
  ['ride.jpg', 'Sally Ride'],
  ['shih.png', 'Shih Tzu'],
  ['tabby.png', 'Cat in black and white']
];
const frame = $('frame');
const context = frame.getContext('2d', { alpha: false });
const marker = $('point');
const video = document.createElement('video');
video.muted = true;
video.playsInline = true;

let model, prediction, lastPhoto, stream;
let current = 0, ticket = 0, cameraActive = false;
let nextFrame, showPoint = true, lastLabel = 0;

// Canvas uses object-fit: contain. Keep the point aligned with the visible pixels.
function placePoint() {
  marker.toggleAttribute('hidden', !(prediction?.in_frame && showPoint));
  if (marker.hasAttribute('hidden')) return;
  const scale = Math.min(frame.clientWidth / frame.width, frame.clientHeight / frame.height);
  const px = (axis, length) => 'calc(50% + ' + (axis - .5) * length * scale + 'px)';
  marker.style.left = px(prediction.x, frame.width);
  marker.style.top = px(prediction.y, frame.height);
}
new ResizeObserver(placePoint).observe(frame);

function render(source) {
  const w = source.videoWidth || source.naturalWidth;
  const h = source.videoHeight || source.naturalHeight;
  const scale = Math.min(1, 1920 / Math.max(w, h));
  const width = Math.max(1, Math.round(w * scale));
  const height = Math.max(1, Math.round(h * scale));
  if (frame.width !== width) frame.width = width;
  if (frame.height !== height) frame.height = height;
  prediction = model.predict(source);
  context.drawImage(source, 0, 0, width, height);
  placePoint();
  if (!cameraActive || performance.now() - lastLabel > 160) {
    const { x, y, in_frame } = prediction;
    $('coords').textContent = in_frame
      ? 'X ' + x.toFixed(4) + '   Y ' + y.toFixed(4)
      : 'Point outside the photo';
    lastLabel = performance.now();
  }
}

function caption(name, index) {
  $('title').textContent = name;
  frame.setAttribute('aria-label', name);
  Array.from($('gallery').children, (item, i) => item.setAttribute('aria-pressed', i === index));
}

function stopCamera(message = '') {
  ++ticket;
  cameraActive = false;
  cancelAnimationFrame(nextFrame);
  stream?.getTracks().forEach(track => track.stop());
  stream = null;
  video.srcObject = null;
  $('camera').classList.remove('active');
  $('camera').querySelector('span').textContent = 'Start camera';
  $('status').textContent = message;
  if (lastPhoto) {
    render(lastPhoto.image);
    caption(lastPhoto.name, lastPhoto.index);
  } else {
    prediction = null;
    placePoint();
    context.clearRect(0, 0, frame.width, frame.height);
    caption('', null);
    $('coords').textContent = '';
  }
}

async function displayPhoto(index, file) {
  if (cameraActive) stopCamera();
  const mine = ++ticket;
  $('status').textContent = '';
  if (file && !['image/jpeg','image/png','image/webp','image/avif'].includes(file.type)) {
    $('status').textContent = 'Choose a JPEG, PNG, WebP or AVIF file.';
    return;
  }
  const image = new Image();
  // Keep the canvas readable when an example redirects to a CDN.
  if (!file) image.crossOrigin = 'anonymous';
  const name = file ? file.name : examples[index][1];
  const url = file ? URL.createObjectURL(file) : 'examples/' + examples[index][0];
  image.src = url;
  try {
    await image.decode();
    if (mine !== ticket) return;
    render(image);
    caption(name, index);
    current = index ?? current;
    lastPhoto = { image, name, index };
  } catch {
    if (mine === ticket) $('status').textContent = 'Could not process this photo. Try another image.';
  } finally {
    if (file) URL.revokeObjectURL(url);
  }
}

async function startCamera() {
  if (!navigator.mediaDevices?.getUserMedia) {
    $('status').textContent = 'Camera access requires HTTPS or localhost and a supported browser.';
    return;
  }
  const mine = ++ticket;
  cameraActive = true;
  $('camera').classList.add('active');
  const label = $('camera').querySelector('span');
  label.textContent = 'Cancel';
  $('status').textContent = 'Waiting for camera access…';
  try {
    const feed = await navigator.mediaDevices.getUserMedia({ video: true, audio: false });
    if (mine !== ticket) {
      feed.getTracks().forEach(track => track.stop());
      return;
    }
    stream = feed;
    const track = feed.getVideoTracks()[0];
    if (!track || track.readyState !== 'live') throw Error('Inactive camera');
    track.addEventListener('ended', () => {
      if (mine === ticket) stopCamera('Camera disconnected.');
    });
    video.srcObject = feed;
    await video.play();
    if (mine !== ticket) return;
    label.textContent = 'Stop camera';
    $('status').textContent = '';
    caption('Live camera', null);
    lastLabel = -Infinity;
    let previousTime = -1;
    function update() {
      if (mine !== ticket) return;
      try {
        if (video.readyState >= 2 && video.currentTime !== previousTime) {
          previousTime = video.currentTime;
          render(video);
        }
        nextFrame = requestAnimationFrame(update);
      } catch {
        stopCamera('Could not read the camera frame.');
      }
    }
    update();
  } catch (err) {
    if (mine !== ticket) return;
    stopCamera(err.name === 'NotAllowedError'
      ? 'Camera access denied. Check your browser permissions.'
      : 'Could not start the camera. Check your device or open a photo.');
  }
}

function connectControls() {
  examples.forEach(([file, name], index) => {
    const item = document.createElement('button');
    const image = new Image();
    image.crossOrigin = 'anonymous';
    image.alt = name;
    image.src = 'examples/' + file;
    item.title = name;
    item.onclick = () => displayPhoto(index);
    item.append(image);
    $('gallery').append(item);
  });
  $('open').onclick = () => $('file').click();
  $('file').onchange = event => {
    const file = event.target.files[0];
    if (file) displayPhoto(null, file);
    event.target.value = '';
  };
  $('camera').onclick = () => cameraActive ? stopCamera() : startCamera();
  $('toggle').onclick = () => {
    showPoint = !showPoint;
    $('toggle').setAttribute('aria-pressed', showPoint);
    $('toggle').title = showPoint ? 'Hide focus point' : 'Show focus point';
    placePoint();
  };
  const move = delta => displayPhoto((current + delta + examples.length) % examples.length);
  $('prev').onclick = () => move(-1);
  $('next').onclick = () => move(1);
  document.addEventListener('keydown', event => {
    if (event.altKey || event.ctrlKey || event.metaKey) return;
    if (event.key === 'Escape' && cameraActive) stopCamera();
    if (cameraActive) return;
    if (event.key === 'ArrowLeft') move(-1);
    if (event.key === 'ArrowRight') move(1);
  });
  window.addEventListener('pagehide', () => { if (cameraActive) stopCamera(); });
  document.addEventListener('visibilitychange', () => {
    if (document.hidden && cameraActive) stopCamera();
  });
  window.addEventListener('dragover', event => event.preventDefault());
  window.addEventListener('drop', event => {
    event.preventDefault();
    $('preview').classList.remove('drag');
    const file = event.dataTransfer.files[0];
    if (file) displayPhoto(null, file);
  });
  $('preview').ondragover = () => $('preview').classList.add('drag');
  $('preview').ondragleave = () => $('preview').classList.remove('drag');
  document.querySelectorAll('button').forEach(button => button.disabled = false);
}

try {
  const { loadPapillon } = await import('../browser/papillon.mjs');
  model = await loadPapillon('../model/papillon.pfl');
  connectControls();
  await displayPhoto(0);
} catch {
  $('status').textContent = 'Could not load Papillon. Serve the project over HTTP and check the model and WebAssembly files.';
}
