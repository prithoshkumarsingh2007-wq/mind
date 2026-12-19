/* =========================================================================
   MindCare Frontend — Welcome Screen, Chat & History Controller
   ========================================================================= */

const API_BASE =
  window.location.port === "5500" || window.location.protocol === "file:"
    ? "http://127.0.0.1:8000"
    : "";

const AI_WELCOME_MESSAGE =
  "Hello! Welcome to MindCare. I'm here to listen. How are you feeling today?";

const state = {
  currentConversationId: null,
  conversations: [],
  messages: [],
  isSending: false,
  started: false,
};

const welcomeScreen = document.getElementById("welcome-screen");
const startBtn = document.getElementById("start-btn");
const appShell = document.getElementById("app-shell");

const sidebar = document.getElementById("sidebar");
const sidebarBackdrop = document.getElementById("sidebar-backdrop");
const openSidebarBtn = document.getElementById("open-sidebar-btn");
const closeSidebarBtn = document.getElementById("close-sidebar-btn");
const newChatBtn = document.getElementById("new-chat-btn");
const historyListEl = document.getElementById("history-list");

const chatMessagesEl = document.getElementById("chat-messages");
const chatForm = document.getElementById("chat-form");
const chatInput = document.getElementById("chat-input");
const sendBtn = document.getElementById("send-btn");
const chatErrorEl = document.getElementById("chat-error");

function formatTime(isoString) {
  if (!isoString) return "";
  const d = new Date(isoString);
  if (Number.isNaN(d.getTime())) return "";
  return d.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
}

function showError(message) {
  if (!message) {
    chatErrorEl.textContent = "";
    chatErrorEl.classList.add("hidden");
    return;
  }
  chatErrorEl.textContent = message;
  chatErrorEl.classList.remove("hidden");
}

function scrollToBottom() {
  chatMessagesEl.scrollTop = chatMessagesEl.scrollHeight;
}

function autoResizeInput() {
  chatInput.style.height = "auto";
  chatInput.style.height = `${Math.min(chatInput.scrollHeight, 140)}px`;
}

function openSidebar() {
  sidebar.classList.add("open");
  sidebarBackdrop.classList.remove("hidden");
}

function closeSidebar() {
  sidebar.classList.remove("open");
  sidebarBackdrop.classList.add("hidden");
}

async function apiFetch(path, options = {}) {
  const res = await fetch(`${API_BASE}${path}`, {
    headers: {
      "Content-Type": "application/json",
      ...(options.headers || {}),
    },
    ...options,
  });

  let data = null;
  try {
    data = await res.json();
  } catch {
    data = null;
  }

  if (!res.ok) {
    throw new Error((data && (data.detail || data.message)) || `Request failed (${res.status})`);
  }
  return data;
}

function createMessageElement(msg) {
  const row = document.createElement("div");
  row.className = `message-row ${msg.role}${msg.is_crisis ? " crisis" : ""}`;

  const avatar = document.createElement("div");
  avatar.className = `msg-avatar ${msg.role === "user" ? "user" : "ai"}`;
  avatar.textContent = msg.role === "user" ? "You" : "AI";

  const body = document.createElement("div");
  body.className = "msg-body";

  const bubble = document.createElement("div");
  bubble.className = "msg-bubble";
  bubble.textContent = msg.content;

  const meta = document.createElement("div");
  meta.className = "msg-meta";

  if (msg.created_at) {
    const time = document.createElement("span");
    time.textContent = formatTime(msg.created_at);
    meta.appendChild(time);
  }

  body.appendChild(bubble);
  if (meta.children.length > 0) {
    body.appendChild(meta);
  }

  row.appendChild(avatar);
  row.appendChild(body);
  return row;
}

function createCrisisCard(resources) {
  const card = document.createElement("div");
  card.className = "crisis-card";
  card.setAttribute("role", "alert");

  const title = document.createElement("h3");
  title.textContent = "Immediate Human Support";
  card.appendChild(title);

  const list = document.createElement("ul");
  (resources || []).forEach((item) => {
    const li = document.createElement("li");
    const strong = document.createElement("strong");
    strong.textContent = `${item.name}: `;
    li.appendChild(strong);
    li.appendChild(document.createTextNode(item.contact));
    list.appendChild(li);
  });

  card.appendChild(list);
  return card;
}

function renderMessages() {
  chatMessagesEl.innerHTML = "";

  // Always show the initial AI welcome message at the start of a fresh chat
  chatMessagesEl.appendChild(
    createMessageElement({
      role: "assistant",
      content: AI_WELCOME_MESSAGE,
      created_at: "",
    })
  );

  let showedCrisisCard = false;
  state.messages.forEach((msg) => {
    chatMessagesEl.appendChild(createMessageElement(msg));
    if (msg.is_crisis && msg.role === "assistant" && !showedCrisisCard) {
      chatMessagesEl.appendChild(createCrisisCard(msg.crisis_resources));
      showedCrisisCard = true;
    }
  });

  scrollToBottom();
}

function showTypingIndicator() {
  const row = document.createElement("div");
  row.className = "message-row assistant";
  row.id = "typing-row";

  const avatar = document.createElement("div");
  avatar.className = "msg-avatar ai";
  avatar.textContent = "AI";

  const box = document.createElement("div");
  box.className = "typing-indicator";
  box.innerHTML =
    '<span class="typing-dot"></span><span class="typing-dot"></span><span class="typing-dot"></span><span class="typing-text">MindCare is thinking...</span>';

  row.appendChild(avatar);
  row.appendChild(box);
  chatMessagesEl.appendChild(row);
  scrollToBottom();
}

function hideTypingIndicator() {
  const el = document.getElementById("typing-row");
  if (el) el.remove();
}

async function sendMessage(rawText) {
  if (!state.started || state.isSending) return;
  const text = rawText.trim();
  if (!text) {
    showError("Please enter a message before sending.");
    chatInput.focus();
    return;
  }

  showError("");
  state.isSending = true;
  sendBtn.disabled = true;

  state.messages.push({
    role: "user",
    content: text,
    created_at: new Date().toISOString(),
  });
  renderMessages();

  chatInput.value = "";
  autoResizeInput();
  showTypingIndicator();

  let streamRow = null;
  let streamBubble = null;
  let finalResult = null;

  try {
    const res = await fetch(`${API_BASE}/chat/stream`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        message: text,
        conversation_id: state.currentConversationId,
      }),
    });

    if (!res.ok) {
      let errData = null;
      try {
        errData = await res.json();
      } catch {
        errData = null;
      }
      throw new Error(
        (errData && (errData.detail || errData.message)) ||
          `Request failed (${res.status})`
      );
    }

    if (!res.body) {
      throw new Error("Streaming is unavailable in this browser.");
    }

    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let sseBuffer = "";

    const ensureStreamBubble = () => {
      if (streamBubble) return;
      hideTypingIndicator();
      streamRow = createMessageElement({
        role: "assistant",
        content: "",
        created_at: "",
      });
      streamBubble = streamRow.querySelector(".msg-bubble");
      chatMessagesEl.appendChild(streamRow);
    };

    const handleFrame = (rawFrame) => {
      const lines = rawFrame.split("\n");
      const dataLines = lines
        .filter((line) => line.startsWith("data:"))
        .map((line) => line.slice(5).trimStart());
      if (dataLines.length === 0) return;

      const evt = JSON.parse(dataLines.join("\n"));
      if (evt.type === "delta" && evt.text) {
        ensureStreamBubble();
        streamBubble.textContent += evt.text;
        scrollToBottom();
      } else if (evt.type === "done") {
        finalResult = evt;
      } else if (evt.type === "error") {
        throw new Error(evt.detail || "Unable to generate AI response.");
      }
    };

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      sseBuffer += decoder.decode(value, { stream: true });
      let sepIndex = sseBuffer.indexOf("\n\n");
      while (sepIndex !== -1) {
        const frame = sseBuffer.slice(0, sepIndex).trim();
        sseBuffer = sseBuffer.slice(sepIndex + 2);
        if (frame) handleFrame(frame);
        sepIndex = sseBuffer.indexOf("\n\n");
      }
    }

    if (sseBuffer.trim()) {
      handleFrame(sseBuffer.trim());
    }

    hideTypingIndicator();
    if (!finalResult) {
      throw new Error("Incomplete response from MindCare AI. Please try again.");
    }

    state.currentConversationId = finalResult.conversation_id;
    state.messages.pop();
    state.messages.push(finalResult.user_message);
    state.messages.push({
      ...finalResult.assistant_message,
      crisis_resources: finalResult.crisis_resources || [],
    });

    renderMessages();
    await loadHistory();
  } catch (err) {
    hideTypingIndicator();
    if (streamRow && streamRow.parentNode) streamRow.remove();
    state.messages.pop();
    renderMessages();
    chatInput.value = text;
    autoResizeInput();
    showError(err.message || "Unable to connect to MindCare AI right now.");
  } finally {
    state.isSending = false;
    sendBtn.disabled = false;
    chatInput.focus();
  }
}

async function loadHistory() {
  try {
    const data = await apiFetch("/history");
    state.conversations = data.conversations || [];
    renderHistoryList();
  } catch {
    historyListEl.innerHTML = '<p class="history-empty">Unable to load history.</p>';
  }
}

function renderHistoryList() {
  historyListEl.innerHTML = "";
  if (state.conversations.length === 0) {
    historyListEl.innerHTML = '<p class="history-empty">No conversations yet.</p>';
    return;
  }

  state.conversations.forEach((conv) => {
    const item = document.createElement("div");
    item.className = `history-item${conv.id === state.currentConversationId ? " active" : ""}`;
    item.setAttribute("role", "listitem");

    const title = document.createElement("span");
    title.className = "history-item-title";
    title.textContent = conv.title || "New Conversation";

    const delBtn = document.createElement("button");
    delBtn.type = "button";
    delBtn.className = "history-delete-btn";
    delBtn.title = "Delete conversation";
    delBtn.setAttribute("aria-label", `Delete ${conv.title || "conversation"}`);
    delBtn.innerHTML = `
      <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
        <polyline points="3 6 5 6 21 6" />
        <path d="M19 6l-1 14a2 2 0 0 1-2 2H8a2 2 0 0 1-2-2L5 6" />
      </svg>
    `;
    delBtn.addEventListener("click", (e) => {
      e.stopPropagation();
      deleteConversation(conv.id);
    });

    item.addEventListener("click", () => openConversation(conv.id));
    item.appendChild(title);
    item.appendChild(delBtn);
    historyListEl.appendChild(item);
  });
}

async function openConversation(conversationId) {
  try {
    const data = await apiFetch(`/history/${encodeURIComponent(conversationId)}`);
    const conv = data.conversation;
    state.currentConversationId = conv.id;
    state.messages = conv.messages || [];
    showError("");
    renderMessages();
    renderHistoryList();
    closeSidebar();
  } catch (err) {
    showError(err.message || "Could not open conversation.");
  }
}

async function deleteConversation(conversationId) {
  try {
    await apiFetch(`/history/${encodeURIComponent(conversationId)}`, {
      method: "DELETE",
    });
    if (state.currentConversationId === conversationId) {
      state.currentConversationId = null;
      state.messages = [];
      renderMessages();
    }
    await loadHistory();
  } catch (err) {
    showError(err.message || "Failed to delete conversation.");
  }
}

async function startNewChat() {
  if (state.isSending) return;
  showError("");
  newChatBtn.disabled = true;
  try {
    const data = await apiFetch("/history/new", { method: "POST" });
    state.currentConversationId = data.conversation.id;
    state.messages = [];
    renderMessages();
    await loadHistory();
  } catch (err) {
    state.currentConversationId = null;
    state.messages = [];
    renderMessages();
    showError(err.message || "Could not start a new chat.");
  } finally {
    newChatBtn.disabled = false;
    closeSidebar();
    chatInput.focus();
  }
}

async function startMindCare() {
  startBtn.disabled = true;
  welcomeScreen.classList.add("hidden");
  appShell.classList.remove("hidden");
  state.started = true;
  await startNewChat();
  startBtn.disabled = false;
}

startBtn.addEventListener("click", startMindCare);
openSidebarBtn.addEventListener("click", openSidebar);
closeSidebarBtn.addEventListener("click", closeSidebar);
sidebarBackdrop.addEventListener("click", closeSidebar);
newChatBtn.addEventListener("click", startNewChat);

chatForm.addEventListener("submit", (e) => {
  e.preventDefault();
  sendMessage(chatInput.value);
});

chatInput.addEventListener("input", () => {
  autoResizeInput();
  if (chatInput.value.trim()) showError("");
});

chatInput.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey) {
    e.preventDefault();
    sendMessage(chatInput.value);
  }
});
