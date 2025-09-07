async function fetchJSON(url){
  const res = await fetch(url);
  if(!res.ok) throw new Error(await res.text());
  return res.json();
}

const themeToggle = document.getElementById("themeToggle");
const currentTheme = localStorage.getItem("theme") || "dark";

const fileInput = document.getElementById('file');
const fileChooser = document.getElementById('fileChooser');
const engine = document.getElementById('engine');
const model = document.getElementById('model');
const chunkAlgo = document.getElementById('chunkAlgo');
const chunkSize = document.getElementById('chunkSize');
const chunkOverlap = document.getElementById('chunkOverlap');
const documentName = document.getElementById('documentName');
const dbName = document.getElementById('dbName');
const previewBtn = document.getElementById('previewBtn');
const uploadBtn = document.getElementById('uploadBtn');
const uploadStatus = document.getElementById('uploadStatus');
const previewArea = document.getElementById('chunksPreview');
const fileListEl = document.getElementById('fileList');

let selectedFiles = [];

async function loadModels(){
  const m = await fetchJSON('/api/models?engine=' + encodeURIComponent(engine.value));
  model.innerHTML = '';
  for(const name of m){
    const opt = document.createElement('option');
    opt.value = name; opt.textContent = name;
    model.appendChild(opt);
  }
}

async function loadChunkers(){
  const chunkers = await fetchJSON('/api/chunkers');
  chunkAlgo.innerHTML = '';
  for(const chunk of chunkers){
    const opt = document.createElement('option');
    opt.value = chunk;
    opt.textContent = chunk;
    chunkAlgo.appendChild(opt);
  }
}

engine.addEventListener('change', loadModels);

fileChooser.addEventListener('click', () => fileInput.click())

fileInput.addEventListener('change', () => {
  const newFiles = Array.from(fileInput.files);

  // Filter out files that are already in selectedFiles
  const uniqueNewFiles = newFiles.filter(newFile => {
    return !selectedFiles.some(existingFile =>
      existingFile.name === newFile.name &&
      existingFile.size === newFile.size &&
      existingFile.lastModified === newFile.lastModified
    );
  });

  selectedFiles = [...selectedFiles, ...uniqueNewFiles];
  renderFileList();
});

function renderFileList() {
  fileListEl.innerHTML = '';
  selectedFiles.forEach((file, index) => {
    const li = document.createElement('li');
    li.className = "file-item";

    const div = document.createElement('div');
    div.className = "file-info field-col"


    const nameSpan = document.createElement('span');
    nameSpan.textContent = file.name + " ";
    nameSpan.className = "file-name"

    const docInput = document.createElement('input');
    docInput.type = 'text';
    docInput.placeholder = 'Document name';
    docInput.className = 'doc-name-input';
    docInput.dataset.index = index;

    div.appendChild(nameSpan);
    div.appendChild(docInput);

    const removeBtn = document.createElement('button');
    removeBtn.textContent = "❌";
    removeBtn.className = "remove-btn"
    removeBtn.addEventListener('click', () => {
      selectedFiles.splice(index, 1);
      renderFileList();
    });

    li.appendChild(div);
    li.appendChild(removeBtn);
    fileListEl.appendChild(li);
  });
}

function collectDocumentNames() {
  const inputs = document.querySelectorAll('.doc-name-input');
  return Array.from(inputs).map(inp => inp.value.trim());
}

uploadBtn.addEventListener('click', async () => {
  if(!fileInput.files.length){
    alert('Choose at least one file first');
    return;
  }
  uploadStatus.textContent = 'Uploading and indexing...';
  const form = new FormData();
  selectedFiles.forEach(f => form.append('files', f));
  form.append('engine', engine.value);
  form.append('model', model.value);
  form.append('chunkAlgo', chunkAlgo.value);
  form.append('chunkSize', chunkSize.value);
  form.append('chunkOverlap', chunkOverlap.value);
  form.append('dbName', dbName.value);
  form.append('documentNames', JSON.stringify(collectDocumentNames()));

  try{
    const res = await fetch('/api/upload', { method: 'POST', body: form });
    if(!res.ok){ throw new Error(await res.text()); }
    const data = await res.json();
    uploadStatus.textContent = 'Done! Redirecting...';
    setTimeout(() => { window.location.href = '/'; }, 800);
  }catch(err){
    uploadStatus.textContent = 'Error: ' + err.message;
  }
});

previewBtn.addEventListener('click', async () => {
  if(!fileInput.files.length){
    alert('Choose at least one file first');
    return;
  }
  uploadStatus.textContent = 'Splitting into chunks...';
  const form = new FormData();
  selectedFiles.forEach(f => form.append('files', f));
  form.append('chunkAlgo', chunkAlgo.value);
  form.append('chunkSize', chunkSize.value);
  form.append('chunkOverlap', chunkOverlap.value);
  form.append('documentNames', JSON.stringify(collectDocumentNames()));

  try{
    previewArea.textContent = '';
    const res = await fetch('/api/preview_chunks', { method: 'POST', body: form });
    if(!res.ok){ throw new Error(await res.text()); }
    const data = await res.json();
    previewArea.textContent = data.chunks;
  }catch(err){
    uploadStatus.textContent = 'Error: ' + err.message;
  }
});

(async function init(){
  await loadModels();
  await loadChunkers();
})();

if (currentTheme === "light") {
    document.body.classList.add("light-theme");
    if (themeToggle) themeToggle.textContent = "☀️";
}
