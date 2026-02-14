// Configuration
const API_BASE = "";  
const SESSION_KEY = "mysoftheaven_session_id";


// Session Management
function getOrCreateSessionId() {
    let id = localStorage.getItem(SESSION_KEY);
    if (!id) {
        id = crypto.randomUUID();
        localStorage.setItem(SESSION_KEY, id);
    }
    return id;
}

let sessionId = getOrCreateSessionId();

// DOM Elements
const messagesArea = document.getElementById("messages-area");
const messageInput = document.getElementById("message-input");
const sendBtn = document.getElementById("send-btn");
const clearBtn = document.getElementById("clear-btn");
const typingIndicator = document.getElementById("typing-indicator");

// Initialization
async function init() {
    showWelcomeMessage();
    await loadSuggestedQuestions();
}

function showWelcomeMessage() {
    const welcome = document.createElement("div");
    welcome.className = "welcome-container";
    welcome.innerHTML = `
        <div class="welcome-icon">
            <svg width="32" height="32" viewBox="0 0 24 24" fill="none" stroke="#2563EB" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
                <path d="M21 15a2 2 0 0 1-2 2H7l-4 4V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2z"></path>
            </svg>
        </div>
        <div class="welcome-title">Welcome to Mysoft Heaven</div>
        <p class="welcome-text">
            I'm your AI assistant. Ask me anything about Mysoft Heaven's
            services, projects, clients, technology stack, and more.
        </p>
    `;
    messagesArea.appendChild(welcome);
}

async function loadSuggestedQuestions() {
    try {
        const response = await fetch(`${API_BASE}/api/suggested-questions`);
        if (!response.ok) throw new Error(`HTTP ${response.status}`);
        const data = await response.json();
        renderSuggestions(data.questions);
    } catch (error) {
        console.error("Failed to load suggested questions:", error);
    }
}

function renderSuggestions(questions) {
    const container = document.createElement("div");
    container.className = "suggestions";
    container.id = "suggestions-container";

    questions.forEach((q) => {
        const chip = document.createElement("button");
        chip.className = "suggestion-chip";
        chip.textContent = q;
        chip.addEventListener("click", () => {
            messageInput.value = q;
            sendMessage();
        });
        container.appendChild(chip);
    });

    messagesArea.appendChild(container);
    scrollToBottom();
}

// Message Rendering
function addUserMessage(text) {
    removeSuggestionsAndWelcome();
    const div = document.createElement("div");
    div.className = "message user";
    div.textContent = text;
    messagesArea.appendChild(div);
    scrollToBottom();
}

function addBotMessage(text) {
    const div = document.createElement("div");
    div.className = "message bot";
    div.innerHTML = formatMessage(text);
    messagesArea.appendChild(div);
    scrollToBottom();
}

function formatMessage(text) {
    let html = text
        .replace(/&/g, "&amp;")
        .replace(/</g, "&lt;")
        .replace(/>/g, "&gt;");

    html = html.replace(/\*\*(.*?)\*\*/g, "<strong>$1</strong>");

    const lines = html.split("\n");
    let result = [];
    let inList = false;

    for (let i = 0; i < lines.length; i++) {
        const line = lines[i];
        const bulletMatch = line.match(/^\s*[-*]\s+(.+)/);
        const numberMatch = line.match(/^\s*\d+\.\s+(.+)/);

        if (bulletMatch || numberMatch) {
            if (!inList) {
                result.push(bulletMatch ? "<ul>" : "<ol>");
                inList = true;
            }
            result.push(`<li>${(bulletMatch || numberMatch)[1]}</li>`);
        } else {
            if (inList) {
                result.push(result[result.length - 2]?.includes("<ol>") ? "</ol>" : "</ul>");
                inList = false;
            }
            if (line.trim() === "") {
                result.push("<br>");
            } else {
                result.push(`<p>${line}</p>`);
            }
        }
    }

    // Close any remaining open list
    if (inList) {
        result.push("</ul>");
    }

    return result.join("");
}

function removeSuggestionsAndWelcome() {
    const welcome = messagesArea.querySelector(".welcome-container");
    if (welcome) welcome.remove();

    const suggestions = document.getElementById("suggestions-container");
    if (suggestions) suggestions.remove();
}

// Typing Indicator
function showTyping() {
    typingIndicator.classList.remove("hidden");
    scrollToBottom();
}

function hideTyping() {
    typingIndicator.classList.add("hidden");
}

// Scroll
function scrollToBottom() {
    requestAnimationFrame(() => {
        messagesArea.scrollTop = messagesArea.scrollHeight;
    });
}

// Send Message
async function sendMessage() {
    const text = messageInput.value.trim();
    if (!text) return;

    messageInput.value = "";
    addUserMessage(text);

    showTyping();
    sendBtn.disabled = true;

    try {
        const response = await fetch(`${API_BASE}/api/chat`, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
                message: text,
                session_id: sessionId,
            }),
        });

        if (!response.ok) {
            throw new Error(`Server error (HTTP ${response.status})`);
        }

        const data = await response.json();
        hideTyping();
        addBotMessage(data.response);
    } catch (error) {
        hideTyping();
        addBotMessage(
            "Sorry, I encountered an error connecting to the server. " +
            "Please check that the server is running and try again."
        );
        console.error("Chat error:", error);
    } finally {
        sendBtn.disabled = false;
        messageInput.focus();
    }
}

// Clear Chat
async function clearChat() {
    try {
        await fetch(
            `${API_BASE}/api/clear-session?session_id=${encodeURIComponent(sessionId)}`,
            { method: "POST" }
        );
    } catch (e) {
        console.error("Failed to clear server session:", e);
    }

    // Clear the UI
    messagesArea.innerHTML = "";

    // Generate a new session ID for a fresh start
    sessionId = crypto.randomUUID();
    localStorage.setItem(SESSION_KEY, sessionId);

    init();
}

// Event Listeners
sendBtn.addEventListener("click", sendMessage);

messageInput.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey) {
        e.preventDefault();
        sendMessage();
    }
});


clearBtn.addEventListener("click", clearChat);

init();
