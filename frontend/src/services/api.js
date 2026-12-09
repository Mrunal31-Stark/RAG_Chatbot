const API_URL = import.meta.env.VITE_API_URL || "http://localhost:8000";


function getBaseUrl() {
  return API_URL.endsWith("/") ? API_URL.slice(0, -1) : API_URL;
}


export class ApiError extends Error {
  constructor(message, status = 0) {
    super(message);
    this.name = "ApiError";
    this.status = status;
  }
}


export function getApiUrl() {
  return getBaseUrl();
}


async function request(path, options) {
  try {
    return await fetch(`${getBaseUrl()}${path}`, options);
  } catch {
    // fetch only rejects on network/CORS failures, never on HTTP error codes.
    throw new ApiError(
      `Can't reach the backend at ${getBaseUrl()}. If it's a Hugging Face Space it may be ` +
        "waking up from sleep, so try again in a minute."
    );
  }
}


async function parseResponse(response) {
  let payload = {};
  try {
    payload = await response.json();
  } catch {
    payload = {};
  }

  if (!response.ok) {
    throw new ApiError(payload.error || `Request failed (HTTP ${response.status}).`, response.status);
  }

  return payload;
}


export async function sendChatMessage({ sessionId, message }) {
  const response = await request("/api/chat", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      sessionId,
      message,
    }),
  });

  return parseResponse(response);
}


export async function registerUser({ username, password }) {
  const response = await request("/api/register", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ username, password }),
  });

  return parseResponse(response);
}


export async function loginUser({ username, password }) {
  const response = await request("/api/login", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ username, password }),
  });

  return parseResponse(response);
}


export async function uploadDocument({ sessionId, file }) {
  const formData = new FormData();
  formData.append("sessionId", sessionId);
  formData.append("file", file);

  const response = await request("/api/upload", {
    method: "POST",
    body: formData,
  });

  return parseResponse(response);
}


export async function getSessionDebugInfo(sessionId) {
  const response = await request(`/api/debug/session/${encodeURIComponent(sessionId)}`);

  return parseResponse(response);
}


export async function checkHealth() {
  const response = await request("/health");
  return parseResponse(response);
}
