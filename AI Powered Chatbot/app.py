from flask import Flask, request, jsonify, render_template_string
from my_db_utils import log_interaction, init_db
from my_chatbot import get_bot_response
import traceback

app = Flask(__name__)

# Initialize database at startup
init_db()

@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok"})

@app.route("/chat", methods=["POST"])
def chat():
    data = request.get_json(silent=True) or {}
    user_input = (data.get("message") or "").strip()
    session_id = (data.get("session_id") or "default").strip()

    if not user_input:
        return jsonify({"error": "message is required"}), 400

    try:
        response = get_bot_response(user_input, session_id=session_id)
    except Exception as e:
        app.logger.error("Generation error: %s\n%s", e, traceback.format_exc())
        return jsonify({"error": f"failed to generate response: {str(e)}"}), 500

    try:
        log_interaction(user_input, response, session_id=session_id)
    except Exception as e:
        app.logger.error("DB logging failed: %s\n%s", e, traceback.format_exc())

    return jsonify({"response": response, "session_id": session_id})


@app.route("/", methods=["GET"])
def home():
    return render_template_string("""
    <!DOCTYPE html>
    <html lang="en">
    <head>
      <meta charset="UTF-8">
      <title>🤖 Chatbot Assistant</title>
      <style>
        body { background:#121212;color:#fff;font-family:Arial,sans-serif;display:flex;justify-content:center;align-items:center;height:100vh;margin:0; }
        .container { width:100%;max-width:600px;background:#1e1e1e;border-radius:12px;padding:20px;box-shadow:0 0 15px rgba(0,229,255,0.4);display:flex;flex-direction:column; }
        h1 { text-align:center;margin-bottom:20px;color:#00e5ff; }
        .chat-box { flex:1;background:#222;border-radius:8px;padding:15px;overflow-y:auto;max-height:400px; }
        .message { margin:8px 0;font-size:16px;word-wrap:break-word; }
        .user { color:#00e5ff;text-align:right;font-weight:bold; }
        .bot { color:#ffffff;text-align:left; }
        .input-area { display:flex;margin-top:15px; }
        input[type="text"] { flex:1;padding:12px;border:none;border-radius:8px 0 0 8px;outline:none;background:#2a2a2a;color:#fff; }
        button { padding:12px 20px;border:none;border-radius:0 8px 8px 0;background:#00e5ff;color:#121212;font-weight:bold;cursor:pointer; }
        button:hover { background:#00bcd4; }
      </style>
    </head>
    <body>
      <div class="container">
        <h1>🤖 Chatbot Assistant</h1>
        <div class="chat-box" id="chat-box"></div>
        <div class="input-area">
          <input type="text" id="user-input" placeholder="Type your message..." required>
          <button onclick="sendMessage()">Send</button>
        </div>
      </div>

      <script>
        function getSessionId() {
          try {
            let sid = localStorage.getItem("chat_session_id");
            if (!sid) {
              if (crypto && crypto.randomUUID) sid = crypto.randomUUID();
              else sid = 'sess-' + Math.random().toString(36).substring(2, 10);
              localStorage.setItem("chat_session_id", sid);
            }
            return sid;
          } catch (e) {
            return 'web';
          }
        }

        async function sendMessage() {
          const input = document.getElementById("user-input");
          const message = input.value.trim();
          if (!message) return;

          const chatBox = document.getElementById("chat-box");
          const sid = getSessionId();

          chatBox.innerHTML += `<div class="message user">${escapeHtml(message)}</div>`;
          input.value = "";
          chatBox.scrollTop = chatBox.scrollHeight;

          try {
            const res = await fetch("/chat", {
              method: "POST",
              headers: { "Content-Type": "application/json" },
              body: JSON.stringify({ message: message, session_id: sid })
            });
            const data = await res.json();

            chatBox.innerHTML += `<div class="message bot">${escapeHtml(data.response || "⚠️ Sorry, I didn’t get that.")}</div>`;
            chatBox.scrollTop = chatBox.scrollHeight;
          } catch (err) {
            chatBox.innerHTML += `<div class="message bot">⚠️ Error connecting to server</div>`;
          }
        }

        function escapeHtml(unsafe) {
          return unsafe.replace(/&/g,"&amp;").replace(/</g,"&lt;").replace(/>/g,"&gt;")
                       .replace(/"/g,"&quot;").replace(/'/g,"&#039;");
        }

        document.getElementById("user-input").addEventListener("keypress", function(event) {
          if (event.key === "Enter") {
            event.preventDefault();
            sendMessage();
          }
        });
      </script>
    </body>
    </html>
    """)


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
