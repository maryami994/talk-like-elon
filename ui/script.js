// Replace this with your public GitHub Codespaces port 8000 URL.
const API_BASE_URL = "https://supreme-space-couscous-pj745754qj6xhxgp-8000.app.github.dev";

const form = document.getElementById("chat-form");
const questionInput = document.getElementById("question");
const chat = document.getElementById("chat");
const sendButton = document.getElementById("send");
const statusText = document.getElementById("status");

function addMessage(text, type) {
  const welcome = chat.querySelector(".welcome");
  if (welcome) welcome.remove();

  const message = document.createElement("div");
  message.className = `message ${type}`;
  message.textContent = text;
  chat.appendChild(message);
  chat.scrollTop = chat.scrollHeight;
  return message;
}

async function checkApi() {
  if (API_BASE_URL.includes("YOUR-CODESPACE-NAME")) {
    statusText.textContent = "Connect to the API to start chatting.";
    return;
  }
  try {
    const response = await fetch(`${API_BASE_URL}/health`);
    if (!response.ok) throw new Error();
    statusText.textContent = "API connected";
  } catch {
    statusText.textContent = "API is not reachable.";
  }
}

form.addEventListener("submit", async (event) => {
  event.preventDefault();

  const question = questionInput.value.trim();
  const maxTokens = Number(document.getElementById("tokens").value);
  const temperature = Number(document.getElementById("temperature").value);

  if (!question) return;
  if (question.length > 2000) {
    statusText.textContent = "Question must be 2,000 characters or fewer.";
    return;
  }
  if (!Number.isInteger(maxTokens) || maxTokens < 1 || maxTokens > 512) {
    statusText.textContent = "Max new tokens must be an integer from 1 to 512.";
    return;
  }
  if (!Number.isFinite(temperature) || temperature < 0 || temperature > 1.5) {
    statusText.textContent = "Temperature must be between 0 and 1.5.";
    return;
  }
  if (API_BASE_URL.includes("YOUR-CODESPACE-NAME")) {
    statusText.textContent = "Configure API_BASE_URL in script.js first.";
    return;
  }

  addMessage(question, "user");
  questionInput.value = "";
  sendButton.disabled = true;
  statusText.textContent = "Generating response...";

  const loading = addMessage("Thinking...", "assistant");

  try {
    const response = await fetch(`${API_BASE_URL}/chat`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        question,
        max_new_tokens: maxTokens,
        temperature,
        seed: 42
      })
    });

    const data = await response.json();
    loading.remove();

    if (!response.ok) {
      throw new Error(typeof data.detail === "string" ? data.detail : `Request failed (${response.status}).`);
    }
    if (typeof data.answer !== "string" || typeof data.latency_ms !== "number") {
      throw new Error("The API response is missing answer or latency_ms.");
    }

    addMessage(data.answer, "assistant");
    const meta = document.createElement("p");
    meta.className = "meta";
    meta.textContent = `Response time: ${data.latency_ms} ms`;
    chat.appendChild(meta);
    chat.scrollTop = chat.scrollHeight;
    statusText.textContent = "Response received.";
  } catch (error) {
    loading.remove();
    addMessage(`Error: ${error.message || "Could not connect to the API. Check the Codespaces URL and CORS settings."}`, "assistant");
    statusText.textContent = "Something went wrong.";
  } finally {
    sendButton.disabled = false;
  }
});

checkApi();
