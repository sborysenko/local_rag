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
const chunkStatus = document.getElementById('chunksStatus');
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

async function renderFileList() {
    const models = await fetchJSON('/api/chunkers');

    fileListEl.innerHTML = '';
    selectedFiles.forEach((file, index) => {
        const li = document.createElement("li");
        li.className = "card file-item";

        // === Grid container ===
        const grid2 = document.createElement("div");
        grid2.className = "grid-2";

        // === First column (file info + document name) ===
        const col1 = document.createElement("div");
        col1.className = "grid-1-4";

        const col1Labels = document.createElement("div");
        col1Labels.className = "file-info field-col";
        col1Labels.innerHTML = `
            <label class="grid-space" for="fileName${index}">File name:</label>
            <label class="grid-space" for="documentName${index}">Document name:</label>
        `;

        const col1Fields = document.createElement("div");
        col1Fields.className = "file-info field-col";
        col1Fields.innerHTML = `
            <span class="grid-space" id="fileName${index}">${file.name}</span>
            <input type="text" placeholder="Document name" data-index="${index}" id="documentName${index}">
        `;

        col1.appendChild(col1Labels);
        col1.appendChild(col1Fields);

        // === Second column (chunking + size) ===
        const col2 = document.createElement("div");
        col2.className = "grid-1-4";

        const col2Labels = document.createElement("div");
        col2Labels.className = "file-info field-col";
        col2Labels.innerHTML = `
            <label class="grid-space" for="chunkSelect${index}">Chunking:</label>
            <label class="grid-space" for="sizeText${index}">Chunk size:</label>
        `;


        const chunkSelect = document.createElement('select');
        chunkSelect.id = 'chunkSelect' + index;
        chunkSelect.innerHTML = '';
        for(const name of models){
            const opt = document.createElement('option');
            opt.value = name;
            opt.textContent = name;
            chunkSelect.appendChild(opt);
        }
        const sizeText = document.createElement('input');
        sizeText.type = 'number'
        sizeText.id = 'sizeText' + index;

        const col2Fields = document.createElement("div");
        col2Fields.className = "file-info field-col";
        col2Fields.appendChild(chunkSelect)
        col2Fields.appendChild(sizeText)

        col2.appendChild(col2Labels);
        col2.appendChild(col2Fields);

        // Append both columns into grid
        grid2.appendChild(col1);
        grid2.appendChild(col2);

        const removeBtn = document.createElement('button');
        removeBtn.textContent = "❌";
        removeBtn.className = "remove-btn"
        removeBtn.addEventListener('click', () => {
            selectedFiles.splice(index, 1);
            renderFileList();
        });

        // Add everything into <li>
        li.appendChild(grid2);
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
  // Collect per-file metadata into a single JSON array
  const fileInfos = selectedFiles.map((file, index) => {
    const docInput = document.getElementById('documentName' + index);
    const chunkSelect = document.getElementById('chunkSelect' + index);
    const sizeInput = document.getElementById('sizeText' + index);

    return {
      fileName: file.name,
      documentName: docInput?.value.trim() || file.name,
      chunker: chunkSelect?.value || '',
      chunkSize: sizeInput?.value || ''
    };
  });
  form.append('filesInfo', JSON.stringify(fileInfos));
  form.append('engine', engine.value);
  form.append('model', model.value);
  form.append('dbName', dbName.value);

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
  chunksStatus.textContent = 'Splitting into chunks...';
  const form = new FormData();

  // Always send the raw files
  selectedFiles.forEach(file => {
    form.append('files', file);
  });

  // Collect per-file metadata into a single JSON array
  const fileInfos = selectedFiles.map((file, index) => {
    const docInput = document.getElementById('documentName' + index);
    const chunkSelect = document.getElementById('chunkSelect' + index);
    const sizeInput = document.getElementById('sizeText' + index);

    return {
      fileName: file.name,
      documentName: docInput?.value.trim() || file.name,
      chunker: chunkSelect?.value || '',
      chunkSize: sizeInput?.value || ''
    };
  });
  form.append('filesInfo', JSON.stringify(fileInfos));

  try{
    previewArea.textContent = '';
    const res = await fetch('/api/preview_chunks', { method: 'POST', body: form });
    if(!res.ok){ throw new Error(await res.text()); }
    const data = await res.json();
    previewArea.textContent = data.chunks;
    chunksStatus.textContent = '';
  }catch(err){
    chunksStatus.textContent = 'Error: ' + err.message;
  }
});

(async function init(){
  await loadModels();
})();

if (currentTheme === "light") {
    document.body.classList.add("light-theme");
    if (themeToggle) themeToggle.textContent = "☀️";
}
