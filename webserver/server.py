import json
import mimetypes
import os
import subprocess
import threading
import time
import uuid
from http.cookies import SimpleCookie
from http.server import BaseHTTPRequestHandler, HTTPServer
from urllib.parse import parse_qs, urlparse
from dotenv import load_dotenv

load_dotenv()

import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pipeline import Pipeline
from utils.config_file import config

STAGE_TO_OUTPUT_FILE = {
    "0": "input.txt",
    "1": "output/pipeline/1-requirements.json",
    "3": "output/pipeline/3-geartrains.json",
    "4": "output/pipeline/4-matlab_simulation_results.json",
    # "4": "output/pipeline/4-simulation_results.json",
    "5": "5-output.html",
}

# Session storage: {session_id: {"username": str, "expiry": float}}
sessions = {}
SESSION_TIMEOUT = 3600  # 1 hour in seconds

# Job progress storage: {session_id: {"current_stage": "1", "status": "running"}}
# status can be: "idle", "running", "completed"
job_progress = {}


class MyRequestHandler(BaseHTTPRequestHandler):
    def get_session_id(self):
        """Extract session ID from request cookies"""
        cookie = SimpleCookie()
        if "Cookie" in self.headers:
            cookie.load(self.headers["Cookie"])
            if "session_id" in cookie:
                return cookie["session_id"].value
        return None

    def is_session_valid(self, session_id):
        """Check if session exists and hasn't expired"""
        if session_id and session_id in sessions:
            if sessions[session_id]["expiry"] > time.time():
                return True
            else:
                del sessions[session_id]
        return False

    def require_login(self):
        """Redirect to login if no valid session"""
        self.send_response(303)
        self.send_header("Location", "/login")
        self.end_headers()

    def set_session_cookie(self, response_code, session_id):
        """Set session cookie in response"""
        self.send_response(response_code)
        cookie = SimpleCookie()
        cookie["session_id"] = session_id
        cookie["session_id"]["path"] = "/"
        cookie["session_id"]["max-age"] = SESSION_TIMEOUT
        self.send_header("Set-Cookie", cookie.output(header=""))

    def serve_static_file(self, filepath):
        """Serve a static file with appropriate content-type"""
        if os.path.exists(filepath) and os.path.isfile(filepath):
            self.send_response(200)
            self.send_header("Cache-Control", "no-store, max-age=0")
            mime_type, _ = mimetypes.guess_type(filepath)
            if mime_type:
                self.send_header("Content-type", mime_type)
            self.end_headers()
            with open(filepath, "rb") as file:
                self.wfile.write(file.read())
            return True
        return False

    def render_template(self, template_name, context=None):
        """Load and render a template with context variables"""
        if context is None:
            context = {}

        with open(f"webserver/templates/{template_name}", "r") as file:
            html_content = file.read()

        # Insert nav and pipeline_overview
        with open("webserver/templates/nav.html", "r") as file:
            nav_info = file.read()
        with open("webserver/templates/pipeline_overview.html", "r") as file:
            pipeline = file.read()

        # Replace pipeline links if provided
        if "pipeline_links" in context:
            pipeline_tags = [
                "{{LINK_STEP_1}}",
                "{{LINK_STEP_3}}",
                "{{LINK_STEP_4}}",
                "{{LINK_STEP_5}}",
            ]
            for i, tag in enumerate(pipeline_tags):
                if i < len(context["pipeline_links"]) and context["pipeline_links"][i]:
                    pipeline = pipeline.replace(
                        tag, f'href="{context["pipeline_links"][i]}"'
                    )
                else:
                    pipeline = pipeline.replace(tag, "")

        html_content = html_content.replace("{{nav}}", nav_info)
        html_content = html_content.replace("{{pipeline_overview}}", pipeline)

        # Replace all context variables
        for key, value in context.items():
            if key != "pipeline_links":
                html_content = html_content.replace(f"{{{{{key}}}}}", str(value))

        return html_content

    def run_pipeline_async(self, session_id):
        """Run pipeline stages in background, updating progress"""
        try:
            pipeline = Pipeline()

            stages = [
                ("1", lambda: pipeline.phase1.run()),
                ("3", lambda: pipeline.phase3.run()),
                ("4", lambda: pipeline.phase4.run()),
                (
                    "4.5",
                    lambda: subprocess.run(
                        [
                            "matlab", "-r",
                            "addpath('matlab_simulator');addpath('output');addpath('utils');driveline_sim;exit;",
                        ],
                        check=True,
                    ),
                ),
                ("5", lambda: pipeline.phase5.run()),
            ]

            for stage_num, stage_fn in stages:
                job_progress[session_id] = {
                    "current_stage": stage_num,
                    "status": "running",
                }
                print(f"Running stage {stage_num}...")
                stage_fn()
                print(f"Stage {stage_num} completed")

            job_progress[session_id] = {"current_stage": "5", "status": "completed"}
        except Exception as e:
            print(f"Pipeline error: {e}")
            job_progress[session_id] = {
                "current_stage": "",
                "status": "error",
                "error": str(e),
            }

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        query_params = parse_qs(parsed.query)

        # Static files
        if parsed.path.startswith("/static/"):
            filepath = f"webserver{parsed.path}"
            if self.serve_static_file(filepath):
                return
            self.send_error(404, "File Not Found")
            return

        # home page 
        if parsed.path == "/":
            self.send_response(303)
            self.send_header("Location", "/login")
            self.end_headers()
            return

        # Login page
        if parsed.path == "/login":
            self.send_response(200)
            self.send_header("Content-type", "text/html")
            self.end_headers()
            html_content = self.render_template("login.html")
            self.wfile.write(html_content.encode("utf-8"))
            return

        # Logout
        if parsed.path == "/logout":
            session_id = self.get_session_id()
            if session_id and session_id in sessions:
                del sessions[session_id]
            self.send_response(303)
            self.send_header("Location", "/login")
            self.end_headers()
            return

        # Info page
        if parsed.path == "/info":
            self.send_response(200)
            self.send_header("Content-type", "text/html")
            self.end_headers()
            context = {
                "pipeline_links": [
                    "/info#problem-definition",
                    "/info#implementation",
                    "/info#evaluation",
                    "/info#documentation",
                ]
            }
            html_content = self.render_template("info.html", context)
            self.wfile.write(html_content.encode("utf-8"))
            return

        # Info images
        if parsed.path.startswith("/info/"):
            try:
                filepath = "webserver/" + "/".join(parsed.path[1:].split("/")[1:])
                if os.path.exists(filepath) and os.path.isfile(filepath):
                    self.send_response(200)
                    self.send_header("Content-type", "image/png")
                    self.end_headers()
                    with open(filepath, "rb") as file:
                        self.wfile.write(file.read())
                else:
                    self.send_error(404, "File Not Found")
            except Exception as e:
                self.send_error(500, f"Server Error: {e}")
            return

        # API: Job progress
        if parsed.path == "/api/progress":
            session_id = self.get_session_id()
            if not self.is_session_valid(session_id):
                self.send_response(401)
                self.send_header("Content-type", "application/json")
                self.end_headers()
                self.wfile.write(json.dumps({"error": "Unauthorized"}).encode("utf-8"))
                return

            self.send_response(200)
            self.send_header("Content-type", "application/json")
            self.end_headers()

            progress = job_progress.get(
                session_id, {"current_stage": "", "status": "idle"}
            )
            self.wfile.write(json.dumps(progress).encode("utf-8"))
            return

        # Input page
        if parsed.path == "/input":
            session_id = self.get_session_id()
            if not self.is_session_valid(session_id):
                self.require_login()
                return

            self.send_response(200)
            self.send_header("Content-type", "text/html")
            self.end_headers()

            options = ""
            with os.scandir("inputs") as entries:
                for entry in entries:
                    if entry.is_file():
                        options += f"<option value='{entry.name}'>{entry.name}</option>\n"

            context = {"OPTIONS": options}
            html_content = self.render_template("input.html", context)
            self.wfile.write(html_content.encode("utf-8"))
            return

        # Serve input files
        if parsed.path.startswith("/inputs/"):
            try:
                filepath = parsed.path[1:]
                if os.path.exists(filepath) and os.path.isfile(filepath):
                    self.send_response(200)
                    self.send_header("Content-type", "text/plain")
                    self.end_headers()
                    with open(filepath, "r", encoding="utf-8") as file:
                        self.wfile.write(file.read().encode("utf-8"))
                else:
                    self.send_error(404, "File Not Found")
            except Exception as e:
                self.send_error(500, f"Server Error: {e}")
            return

        # Analysis page
        if parsed.path == "/analysis":
            session_id = self.get_session_id()
            if not self.is_session_valid(session_id):
                self.require_login()
                return

            self.send_response(200)
            self.send_header("Content-type", "text/html")
            self.end_headers()

            left_content = "No data selected."
            right_content = "No data selected."

            # Check for the 'compare' parameter
            if "compare" in query_params:
                try:
                    parts = query_params["compare"][0].split("-")
                    if len(parts) == 2:
                        left_num, right_num = parts

                        # Process Left Side
                        if left_num in STAGE_TO_OUTPUT_FILE:
                            left_filename = STAGE_TO_OUTPUT_FILE[left_num]

                            if left_filename.endswith(".json"):
                                with open(left_filename, "r") as file:
                                    data = json.load(file)
                                    left_content = (
                                        f"<pre>{json.dumps(data, indent=2)}</pre>"
                                    )
                            elif left_filename.endswith(".html"):
                                left_content = (
                                    f'<iframe src="/{left_filename}"></iframe>'
                                )
                            elif left_filename.endswith(".txt"):
                                with open(left_filename, "r") as file:
                                    data = file.read()
                                    left_content = f"<pre>{data}</pre>"

                        # Process Right Side
                        if right_num in STAGE_TO_OUTPUT_FILE:
                            right_filename = STAGE_TO_OUTPUT_FILE[right_num]

                            if right_filename.endswith(".json"):
                                with open(right_filename, "r") as file:
                                    data = json.load(file)
                                    right_content = (
                                        f"<pre>{json.dumps(data, indent=2)}</pre>"
                                    )
                            elif right_filename.endswith(".html"):
                                right_content = (
                                    f'<iframe src="/{right_filename}"></iframe>'
                                )

                except (
                    ValueError,
                    IndexError,
                    FileNotFoundError,
                    json.JSONDecodeError,
                ) as e:
                    print(f"Error processing comparison: {e}")
                    left_content = f"<p style='color:red'>Error loading data: {e}</p>"
                    right_content = f"<p style='color:red'>Error loading data: {e}</p>"

            context = {
                "pipeline_links": [
                    "/analysis?compare=0-1",
                    "/analysis?compare=1-3",
                    "/analysis?compare=3-4",
                    "/analysis?compare=4-5",
                ],
                "LEFT_CONTENT": left_content,
                "RIGHT_CONTENT": right_content,
            }
            html_content = self.render_template("analysis.html", context)
            self.wfile.write(html_content.encode("utf-8"))
            return

        # Documentation page
        if parsed.path == "/documentation":
            session_id = self.get_session_id()
            if not self.is_session_valid(session_id):
                self.require_login()
                return

            self.send_response(200)
            self.send_header("Content-type", "text/html")
            self.end_headers()
            html_content = self.render_template("documentation.html")
            self.wfile.write(html_content.encode("utf-8"))
            return

        # Serve output files (5-output.html, etc.)
        if parsed.path.startswith("/5-"):
            filepath = os.path.join(config().pipeline_path, parsed.path.lstrip("/"))
            print(filepath)
            if self.serve_static_file(filepath):
                return
            self.send_error(404, "File Not Found")
            return

        self.send_error(404, "File Not Found: %s" % self.path)

    def do_POST(self):
        content_length_str = self.headers.get("Content-Length")
        if content_length_str is None:
            self.send_response(400)
            self.end_headers()
            self.wfile.write(b"Content-Length header is missing")
            return

        parsed = urlparse(self.path)

        # Login
        if parsed.path == "/login":
            print("login attempt")
            content_length = int(self.headers["Content-Length"])
            post_data = self.rfile.read(content_length).decode("utf-8")
            credentials = parse_qs(post_data)

            print("Login attempt with:", credentials)

            username = credentials.get("username", [None])[0]
            password = credentials.get("password", [None])[0]

            expected_username = os.environ["USERNAME"]
            expected_password = os.environ["PASSWORD"]

            if username == expected_username and password == expected_password:
                print("Login successful, creating session")
                session_id = str(uuid.uuid4())
                sessions[session_id] = {
                    "username": username,
                    "expiry": time.time() + SESSION_TIMEOUT,
                }
                self.set_session_cookie(303, session_id)
                self.send_header("Location", "/input")
                self.end_headers()
            else:
                print("Login failed")
                self.send_response(401)
                self.send_header("Content-type", "text/html")
                self.end_headers()
                self.wfile.write(
                    b"<h1>Login Failed</h1><p>Invalid username or password.</p>"
                )
                self.wfile.write(b"<a href='/login'>Try again</a>")
            return

        # Submit input
        if parsed.path == "/input":
            session_id = self.get_session_id()
            if not self.is_session_valid(session_id):
                self.require_login()
                return

            content_length = int(self.headers["Content-Length"])
            post_data = self.rfile.read(content_length).decode("utf-8")
            query = parse_qs(post_data)

            print("running pipeline with:", query)

            try:
                file_content = query["filecontents"][0]
                print(file_content)
                with open("input.txt", "w", encoding="utf-8") as f:
                    f.write(file_content)

                # Initialize job progress
                job_progress[session_id] = {"current_stage": "1", "status": "running"}

                # Run pipeline in background thread
                thread = threading.Thread(
                    target=self.run_pipeline_async,
                    args=(session_id,),
                )
                thread.daemon = True
                thread.start()

                # Return input page with progress display
                self.send_response(200)
                self.send_header("Content-type", "text/html")
                self.end_headers()
                input_files = os.listdir("inputs")
                options = ""
                for filename in input_files:
                    options += f"<option value='{filename}'>{filename}</option>\n"

                context = {
                    "OPTIONS": options,
                    "SHOW_PROGRESS": "true",
                    "SESSION_ID": session_id,
                }
                html_content = self.render_template("input.html", context)
                self.wfile.write(html_content.encode("utf-8"))

            except Exception as e:
                print(e)
                self.send_response(500)
                self.send_header("Content-type", "text/plain")
                self.end_headers()
                self.wfile.write(f"Error: {e}".encode("utf-8"))
            return

        self.send_error(404, "File Not Found: %s" % self.path)


if "__main__" == __name__:
    server_address = ("", 8087)

    httpd = HTTPServer(server_address, MyRequestHandler)

    print("Starting server...")
    httpd.serve_forever()
