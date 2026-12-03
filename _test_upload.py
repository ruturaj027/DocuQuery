import re

import app as app_module

flask_app = app_module.app
client = flask_app.test_client()


def csrf_token(html):
    match = re.search(r'name="csrf_token" value="([^"]+)"', html)
    return match.group(1) if match else ""


# Register
resp = client.get("/register")
token = csrf_token(resp.get_data(as_text=True))
resp = client.post(
    "/register",
    data={
        "csrf_token": token,
        "email": "testupload@example.com",
        "password": "TestPass123",
        "confirm_password": "TestPass123",
        "display_name": "Test User",
    },
    follow_redirects=False,
)
print("REGISTER status:", resp.status_code)
if resp.status_code not in (302, 200):
    print(resp.get_data(as_text=True)[:500])

# Login
resp = client.get("/login")
token = csrf_token(resp.get_data(as_text=True))
resp = client.post(
    "/login",
    data={"csrf_token": token, "email": "testupload@example.com", "password": "TestPass123"},
    follow_redirects=False,
)
print("LOGIN status:", resp.status_code)

# Get dashboard to grab a fresh token
resp = client.get("/dashboard")
token = csrf_token(resp.get_data(as_text=True))
print("DASHBOARD token:", bool(token))

# Upload the sample PDF
pdf_path = r"c:\Users\rutur\Downloads\rag_pipeline\data\raw\attention_is_all_you_need.pdf"
with open(pdf_path, "rb") as f:
    data = {
        "csrf_token": token,
        "files": (f, "attention_is_all_you_need.pdf"),
    }
    resp = client.post(
        "/documents/upload",
        data=data,
        content_type="multipart/form-data",
        headers={"Accept": "application/json"},
    )
print("UPLOAD status:", resp.status_code)
print("UPLOAD response:", resp.get_data(as_text=True)[:3000])
