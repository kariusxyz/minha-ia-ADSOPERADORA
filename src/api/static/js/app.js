const chatForm = document.getElementById("chat-form");
const promptInput = document.getElementById("prompt-input");
const sendBtn = document.getElementById("send-btn");
const chatMessages = document.getElementById("chat-messages");
const tempSlider = document.getElementById("temperature");
const tempValue = document.getElementById("temp-value");
const chips = document.querySelectorAll(".chip");

tempSlider.addEventListener("input", () => {
  tempValue.textContent = Number(tempSlider.value).toFixed(2);
});

chips.forEach((chip) => {
  chip.addEventListener("click", () => {
    promptInput.value = chip.dataset.prompt;
    promptInput.focus();
  });
});

function adicionarMensagemUsuario(texto) {
  const wrapper = document.createElement("div");
  wrapper.className = "message user-message";

  const bubble = document.createElement("div");
  bubble.className = "bubble";
  bubble.textContent = texto;

  wrapper.appendChild(bubble);
  chatMessages.appendChild(wrapper);
  chatMessages.scrollTop = chatMessages.scrollHeight;
}

function adicionarMensagemBot(sms, caracteres, tempoMs) {
  const wrapper = document.createElement("div");
  wrapper.className = "message bot-message";

  const bubble = document.createElement("div");
  bubble.className = "bubble";

  const p = document.createElement("p");
  p.textContent = sms;

  const meta = document.createElement("div");
  meta.className = "sms-meta";

  const info = document.createElement("span");
  info.textContent = `${caracteres}/160 caracteres • ${tempoMs} ms`;

  const copyBtn = document.createElement("button");
  copyBtn.type = "button";
  copyBtn.className = "copy-btn";
  copyBtn.textContent = "Copiar SMS";
  copyBtn.addEventListener("click", async () => {
    await navigator.clipboard.writeText(sms);
    copyBtn.textContent = "Copiado!";
    setTimeout(() => {
      copyBtn.textContent = "Copiar SMS";
    }, 1500);
  });

  meta.appendChild(info);
  meta.appendChild(copyBtn);
  bubble.appendChild(p);
  bubble.appendChild(meta);
  wrapper.appendChild(bubble);

  chatMessages.appendChild(wrapper);
  chatMessages.scrollTop = chatMessages.scrollHeight;
}

function adicionarIndicadorCarregando() {
  const wrapper = document.createElement("div");
  wrapper.className = "message bot-message";
  wrapper.id = "loading-indicator";

  const bubble = document.createElement("div");
  bubble.className = "bubble";
  bubble.textContent = "Gerando SMS promocional...";

  wrapper.appendChild(bubble);
  chatMessages.appendChild(wrapper);
  chatMessages.scrollTop = chatMessages.scrollHeight;
}

function removerIndicadorCarregando() {
  const el = document.getElementById("loading-indicator");
  if (el) el.remove();
}

chatForm.addEventListener("submit", async (event) => {
  event.preventDefault();
  const prompt = promptInput.value.trim();
  if (!prompt) return;

  adicionarMensagemUsuario(prompt);
  promptInput.value = "";
  promptInput.disabled = true;
  sendBtn.disabled = true;
  adicionarIndicadorCarregando();

  try {
    const resposta = await fetch("/api/gerar", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        prompt,
        temperature: parseFloat(tempSlider.value),
      }),
    });

    const dados = await resposta.json();
    removerIndicadorCarregando();

    if (!resposta.ok) {
      adicionarMensagemBot(`Erro: ${dados.erro || "Falha ao gerar mensagem."}`, 0, 0);
    } else {
      adicionarMensagemBot(dados.sms, dados.caracteres, dados.tempo_ms);
    }
  } catch (err) {
    removerIndicadorCarregando();
    adicionarMensagemBot("Erro de conexão com o servidor Flask.", 0, 0);
  } finally {
    promptInput.disabled = false;
    sendBtn.disabled = false;
    promptInput.focus();
  }
});