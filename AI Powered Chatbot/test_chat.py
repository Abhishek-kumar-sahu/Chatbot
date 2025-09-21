import requests

url = "http://127.0.0.1:5000/chat"
session_id = "demo"

while True:
    msg = input("You: ")
    if msg.lower() in ["exit", "quit"]:
        break

    try:
        r = requests.post(url, json={"message": msg, "session_id": session_id}, timeout=10)
    except requests.exceptions.RequestException as e:
        print("Request error:", e)
        continue

    if r.ok:
        try:
            print("Bot:", r.json().get("response"))
        except Exception:
            print("Bot (raw):", r.text)
    else:
        print("Error:", r.status_code, r.text)
