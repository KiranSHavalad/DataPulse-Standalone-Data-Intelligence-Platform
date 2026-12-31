import os

os.environ.setdefault("DATABASE_URL", "sqlite:///./test.db")

from fastapi.testclient import TestClient

from app.main import app


client = TestClient(app)


def test_preflight_allows_production_frontend_origin():
    response = client.options(
        "/api/v1/datasets",
        headers={
            "Origin": "https://data-pulse-standalone-data-intellig.vercel.app",
            "Access-Control-Request-Method": "GET",
        },
    )

    assert response.status_code == 200
    assert response.headers["access-control-allow-origin"] == (
        "https://data-pulse-standalone-data-intellig.vercel.app"
    )


def test_preflight_rejects_unconfigured_origin():
    response = client.options(
        "/api/v1/datasets",
        headers={
            "Origin": "https://untrusted.example",
            "Access-Control-Request-Method": "GET",
        },
    )

    assert response.status_code == 400
    assert "access-control-allow-origin" not in response.headers
