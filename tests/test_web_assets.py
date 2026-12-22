import re
from pathlib import Path


def test_all_frontend_modules_are_served_with_resolvable_imports(client):
    web = Path(__file__).resolve().parents[1] / "web"
    modules = list(web.rglob("*.js"))
    assert len(modules) > 1
    for module in modules:
        response = client.get("/static/" + module.relative_to(web).as_posix())
        assert response.status_code == 200
        assert "javascript" in response.headers["content-type"]
        for specifier in re.findall(r'from\s+"([^"]+)"', response.text):
            target = (module.parent / specifier).resolve()
            assert target.is_relative_to(web)
            assert target.is_file(), f"Missing import: {module.name} -> {specifier}"
