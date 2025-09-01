/* global tf, mobilenet, knnClassifier */
let net, knn, video, ctx, currentStream;
let usingBackCamera = true;
let wakeLock;
let port, writer;
let lastTime = performance.now(), fpsSpan;

const classCountsEl = document.getElementById('classCounts');
const predLabelEl = document.getElementById('predLabel');
const predConfEl = document.getElementById('predConf');
const confTextEl = document.getElementById('confText');
const camStatusEl = document.getElementById('camStatus');
const serialStatusEl = document.getElementById('serialStatus');
fpsSpan = document.getElementById('fps');

async function init() {
  video = document.getElementById('video');
  await loadModel();
  restoreSamples();
  loop();
}

async function loadModel() {
  predLabelEl.textContent = 'Loading model…';
  net = await mobilenet.load({version:2, alpha:1.0});
  knn = knnClassifier.create();
  predLabelEl.textContent = 'Ready';
}

async function startCamera() {
  try {
    if (currentStream) currentStream.getTracks().forEach(t=>t.stop());
    const constraints = {
      audio: false,
      video: {
        facingMode: usingBackCamera ? { exact: "environment" } : "user",
        width: { ideal: 1280 }, height: { ideal: 720 }
      }
    };
    currentStream = await navigator.mediaDevices.getUserMedia(constraints);
    video.srcObject = currentStream;
    await video.play();
    camStatusEl.textContent = 'camera: on';
  } catch (e) {
    camStatusEl.textContent = 'camera: error';
    console.error(e);
    alert('Camera error: ' + e.message);
  }
}

function flipCamera() {
  usingBackCamera = !usingBackCamera;
  startCamera();
}

function capture() {
  const tmp = document.createElement('canvas');
  tmp.width = video.videoWidth;
  tmp.height = video.videoHeight;
  const c = tmp.getContext('2d');
  c.drawImage(video, 0, 0);
  return tmp;
}

async function addExample(label) {
  if (!video || video.readyState < 2) return;
  const img = tf.browser.fromPixels(capture());
  const activation = net.infer(img, 'conv_preds');
  knn.addExample(activation, label);
  img.dispose();
  activation.dispose();
  updateCounts();
  persistSamples();
}

function clearClass(label) {
  knn.clearClass(label);
  updateCounts();
  persistSamples();
}

function updateCounts() {
  const counts = knn.getClassExampleCount();
  classCountsEl.innerHTML = '';
  const labels = ['plastic','can'];
  labels.forEach((l, i) => {
    const n = counts[i] || 0;
    const span = document.createElement('span');
    span.textContent = l + ': ' + n;
    classCountsEl.appendChild(span);
  });
}

function persistSamples() {
  const dataset = knn.getClassifierDataset();
  const obj = {};
  Object.keys(dataset).forEach(k => {
    const data = dataset[k].dataSync();
    obj[k] = Array.from(data);
  });
  localStorage.setItem('knnDataset', JSON.stringify(obj));
}

function restoreSamples() {
  const json = localStorage.getItem('knnDataset');
  if (!json) return;
  const obj = JSON.parse(json);
  const dataset = {};
  Object.keys(obj).forEach(k => {
    const tensor = tf.tensor(obj[k], [obj[k].length / 1000, 1000]); // mobilenet conv_preds = 1000
    dataset[k] = tensor;
  });
  knn.setClassifierDataset(dataset);
  updateCounts();
}

function saveSamplesToFile() {
  const dataset = knn.getClassifierDataset();
  const obj = {};
  Object.keys(dataset).forEach(k => {
    const data = dataset[k].dataSync();
    obj[k] = Array.from(data);
  });
  const blob = new Blob([JSON.stringify(obj)], {type:'application/json'});
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = 'samples.json';
  a.click();
}

function loadSamplesFromFile(file) {
  const reader = new FileReader();
  reader.onload = () => {
    const obj = JSON.parse(reader.result);
    const dataset = {};
    Object.keys(obj).forEach(k => {
      const tensor = tf.tensor(obj[k], [obj[k].length / 1000, 1000]);
      dataset[k] = tensor;
    });
    knn.setClassifierDataset(dataset);
    persistSamples();
    updateCounts();
  };
  reader.readAsText(file);
}

function exportClassifier() {
  // same as saving samples; this is the classifier state
  saveSamplesToFile();
}

function importClassifier(file) {
  loadSamplesFromFile(file);
}

// Prediction loop
async function loop() {
  requestAnimationFrame(loop);
  const now = performance.now();
  const dt = now - lastTime;
  if (dt > 250) { // ~4 fps is fine for this task
    lastTime = now;
    if (video && video.readyState >= 2 && knn.getNumClasses()>0) {
      const img = tf.browser.fromPixels(video);
      const activation = net.infer(img, 'conv_preds');
      const res = await knn.predictClass(activation, 10); // k=10
      const label = ['plastic','can'][res.label] || '—';
      const conf = res.confidences[res.label] || 0;
      predLabelEl.textContent = label;
      predConfEl.value = conf;
      confTextEl.textContent = conf.toFixed(2);
      img.dispose(); activation.dispose();
      // Serial out if confident
      if (writer && conf >= 0.7) {
        try {
          const b = label === 'plastic' ? 'P' : 'C';
          await writer.write(new TextEncoder().encode(b + '\n'));
          logSerial('> ' + b);
        } catch (e) { logSerial('write error: ' + e.message); }
      }
    }
    const fps = Math.round(1000/dt);
    fpsSpan.textContent = fps;
  }
}

// Wake Lock
async function toggleWakeLock() {
  if ('wakeLock' in navigator) {
    try {
      if (wakeLock) { await wakeLock.release(); wakeLock = null; }
      else { wakeLock = await navigator.wakeLock.request('screen'); }
      document.getElementById('wakeBtn').classList.toggle('on', !!wakeLock);
    } catch(e) { alert('Wake Lock error: ' + e.message); }
  } else {
    alert('Wake Lock API not supported on this device.');
  }
}

// Serial
async function connectSerial() {
  if (!('serial' in navigator)) { alert('Web Serial not supported in this browser. Try Chrome.'); return; }
  try {
    port = await navigator.serial.requestPort();
    await port.open({ baudRate: 115200 });
    writer = port.writable.getWriter();
    serialStatusEl.textContent = 'serial: on';
    logSerial('connected.');
  } catch(e) {
    logSerial('serial error: ' + e.message);
  }
}
function logSerial(msg){ const el = document.getElementById('serialLog'); el.textContent += msg + '\n'; el.scrollTop = el.scrollHeight; }

// PWA install
let deferredPrompt;
window.addEventListener('beforeinstallprompt', (e) => {
  e.preventDefault(); deferredPrompt = e;
  document.getElementById('installBtn').style.display = 'inline-block';
});
async function doInstall(){
  if (!deferredPrompt) return;
  deferredPrompt.prompt();
  await deferredPrompt.userChoice;
  deferredPrompt = null;
  document.getElementById('installBtn').style.display = 'none';
}

// wire up UI
document.getElementById('startCam').addEventListener('click', startCamera);
document.getElementById('flipCam').addEventListener('click', flipCamera);
document.getElementById('addPlastic').addEventListener('click', ()=>addExample(0));
document.getElementById('addCan').addEventListener('click', ()=>addExample(1));
document.getElementById('clearPlastic').addEventListener('click', ()=>clearClass(0));
document.getElementById('clearCan').addEventListener('click', ()=>clearClass(1));
document.getElementById('saveSamples').addEventListener('click', saveSamplesToFile);
document.getElementById('loadSamples').addEventListener('click', ()=>document.getElementById('importModel').click());
document.getElementById('importModel').addEventListener('change', (e)=>{
  const f = e.target.files[0]; if (f) importClassifier(f);
});
document.getElementById('exportModel').addEventListener('click', exportClassifier);
document.getElementById('connectSerial').addEventListener('click', connectSerial);
document.getElementById('wakeBtn').addEventListener('click', toggleWakeLock);
document.getElementById('installBtn').addEventListener('click', doInstall);

if ('serviceWorker' in navigator) {
  window.addEventListener('load', ()=>navigator.serviceWorker.register('sw.js'));
}

init();
