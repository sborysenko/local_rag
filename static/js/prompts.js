async function fetchJSON(url){
  const res = await fetch(url);
  if(!res.ok) throw new Error(await res.text());
  return res.json();
}

async function postJSON(url, data){
  const res = await fetch(url, { method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify(data)});
  if(!res.ok) throw new Error(await res.text());
  return res.json();
}

const themeToggle = document.getElementById("themeToggle");
const currentTheme = localStorage.getItem("theme") || "dark";

const dbSelect = document.getElementById('dbSelect');
const metaBox = document.getElementById('metaBox');
const chunkingModel = document.getElementById('chunkingModel');
const topK = document.getElementById('topK');
const userPrompt = document.getElementById('userPrompt');
const promptsBox = document.getElementById('promptsBox');
const chunksBox = document.getElementById('chunksBox');
const promptsBtn = document.getElementById('promptsBtn');
const findChunksBtn = document.getElementById('findChunksBtn');
const status = document.getElementById('status');


async function loadVectorDBs(){
  const items = await fetchJSON('/api/dbs_list');
  dbSelect.innerHTML = '';
  for(const it of items){
    const opt = document.createElement('option');
    opt.value = it.name;
    opt.textContent = it.name;
    dbSelect.appendChild(opt);
  }
  showSelectedMeta(items);
}

function showSelectedMeta(items){
  const name = dbSelect.value;
  const it = items.find(x => x.name === name);
  if(it && it.meta){
    metaBox.textContent = JSON.stringify(it.meta, null, 2);
  } else {
    metaBox.textContent = 'No metadata found.';
  }
}

async function loadPromptsModels(){
  const models = await fetchJSON('/api/chunking_models');
  chunkingModel.innerHTML = '';
  for(const m of models){
    const opt = document.createElement('option');
    opt.value = m; opt.textContent = m;
    chunkingModel.appendChild(opt);
  }
}

dbSelect.addEventListener('change', async () => {
  const items = await fetchJSON('/api/vector_dbs');
  showSelectedMeta(items);
});

promptsBtn.addEventListener('click', async () => {
  status.textContent = 'Building prompts...'
  promptsBox.textContent = '';
  chunksBox.textContent = '';
  const payload = {
    dbName: dbSelect.value,
    query: userPrompt.value,
    topK: parseInt(topK.value || '5'),
    chunkingModel:chunkingModel.value
  };
  try{
    const res = await postJSON('/api/find_prompts', payload);
    promptsBox.textContent = (res.prompts || []).join('\n\n---\n\n');
  }catch(err){
    alert('Error: ' + err.message);
  }
  status.textContent = '';
});

findChunksBtn.addEventListener('click', async () => {
  status.textContent = 'Finding chunks...'
  promptsBox.textContent = '';
  chunksBox.textContent = '';
  const payload = {
    dbName: dbSelect.value,
    query: userPrompt.value,
    topK: parseInt(topK.value || '5'),
    chunkingModel: chunkingModel.value
  };
  try{
    const res = await postJSON('/api/find_chunks', payload);
    promptsBox.textContent = (res.prompts || []).join('\n\n---\n\n');
    chunksBox.textContent = (res.chunks || []).join('\n\n---\n\n');
  }catch(err){
    alert('Error: ' + err.message);
  }
  status.textContent = '';
});

(async function init(){
  await loadVectorDBs();
  await loadPromptsModels();
})();

if (currentTheme === "light") {
    document.body.classList.add("light-theme");
    if (themeToggle) themeToggle.textContent = "☀️";
}