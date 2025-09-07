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
const promptModel = document.getElementById('promptModel');
const llmModel = document.getElementById('llmModel');
const topK = document.getElementById('topK');
const userPrompt = document.getElementById('userPrompt');
const chunksBox = document.getElementById('chunksBox');
const aiResponse = document.getElementById('aiResponse');
const findChunksBtn = document.getElementById('findChunksBtn');
const runAiBtn = document.getElementById('runAiBtn');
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
  promptModel.innerHTML = '';
  for(const m of models){
    const opt = document.createElement('option');
    opt.value = m; opt.textContent = m;
    promptModel.appendChild(opt);
  }
}

async function loadLLMModels(){
  const models = await fetchJSON('/api/llm_models');
  llmModel.innerHTML = '';
  for(const m of models){
    const opt = document.createElement('option');
    opt.value = m; opt.textContent = m;
    llmModel.appendChild(opt);
  }
}

runAiBtn.addEventListener('click', async () => {
  status.textContent = 'Running AI...'
  chunksBox.textContent = '';
  aiResponse.textContent = '';
  const payload = {
    dbName: dbSelect.value,
    query: userPrompt.value,
    promptModel: promptModel.value,
    llmModel: llmModel.value,
    topK: parseInt(topK.value || '5')
  };
  try{
    const res = await postJSON('/api/run_ai', payload);
    chunksBox.textContent = (res.chunks || []).join('\n\n---\n\n');
    aiResponse.textContent = res.answer || '';
  }catch(err){
    alert('Error: ' + err.message);
  }
  status.textContent = ''
});

dbSelect.addEventListener('change', async () => {
  const items = await fetchJSON('/api/vector_dbs');
  showSelectedMeta(items);
});

(async function init(){
  await loadVectorDBs();
  await loadPromptsModels();
  await loadLLMModels();
})();

if (currentTheme === "light") {
    document.body.classList.add("light-theme");
    if (themeToggle) themeToggle.textContent = "☀️";
}

if (themeToggle) {
    themeToggle.addEventListener("click", () => {
        document.body.classList.toggle("light-theme");
        const isLight = document.body.classList.contains("light-theme");
        localStorage.setItem("theme", isLight ? "light" : "dark");
        themeToggle.textContent = isLight ? "☀️" : "🌙";
    });
}
