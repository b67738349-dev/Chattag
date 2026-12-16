from http.server import BaseHTTPRequestHandler, HTTPServer
import json

class API(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path == "/health":
            data = {
                "name": "MAX PRO AI",
                "status": "online",
                "engine": "Termux",
                "version": "0.2.0"
            }
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            self.wfile.write(json.dumps(data).encode())
        else:
            self.send_error(404)

server = HTTPServer(("127.0.0.1", 8765), API)
print("MAX PRO API started: 127.0.0.1:8765")
server.serve_forever()
