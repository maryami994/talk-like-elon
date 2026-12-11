Talk Like Elon UI

1. In script.js, replace API_BASE_URL with the public Codespaces port 8000 URL.
2. Run the UI from the ui folder, or from the repository root:
   python -m http.server 5500 --directory ui
3. Open http://localhost:5500 in the browser.

The frontend calls GET /health and POST /chat. Enable CORS in FastAPI because
the browser sends requests directly to the Codespaces API.
