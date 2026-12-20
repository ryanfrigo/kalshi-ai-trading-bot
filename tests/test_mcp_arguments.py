"""Help and unknown arguments must never silently start an account server."""

import json
import logging
from pathlib import Path
import tomllib
from unittest.mock import Mock

import pytest

from kalshi_toolbox import mcp_cli, mcp_server, review_server


@pytest.fixture(params=[(mcp_server, "kalshi-mcp"), (review_server, "kalshi-review-mcp")])
def service(request, monkeypatch):
    module, name = request.param
    launch = Mock()
    monkeypatch.setattr(module.mcp, "run", launch)
    # The review server also configures logging before serving.
    configure = Mock()
    monkeypatch.setattr("structlog.configure", configure)
    monkeypatch.setattr(logging.getLogger("httpx"), "setLevel", Mock())
    return module, name, launch, configure


@pytest.mark.parametrize("arg", ["-h", "--help"])
def test_help_is_local_and_distinguishes_the_servers(service, monkeypatch, capsys, arg):
    module, name, launch, configure = service
    monkeypatch.setattr("sys.argv", [name, arg])
    module.main()
    launch.assert_not_called()
    configure.assert_not_called()
    help_text = capsys.readouterr()
    assert not help_text.err
    assert name in help_text.out and "stdio" in help_text.out
    assert "kalshi-lab-mcp --check" in help_text.out
    if name == "kalshi-mcp":
        assert "order tools" in help_text.out and "kalshi-review-mcp" in help_text.out
    else:
        assert "no order tools" in help_text.out


@pytest.mark.parametrize(
    "args",
    [
        ["--check"],
        ["--help", "PRIVATE"],
        ["--read-only"],
        ["--dry-run"],
        ["--live"],
        ["--"],
        ["--transport", "http"],
        ["PRIVATE"],
    ],
)
def test_unsupported_modes_never_fall_through_to_stdio(service, monkeypatch, capsys, args):
    module, name, launch, configure = service
    monkeypatch.setattr("sys.argv", [name, *args])
    with pytest.raises(SystemExit) as rejected:
        module.main()
    assert rejected.value.code not in (None, 0)
    launch.assert_not_called()
    configure.assert_not_called()
    out = capsys.readouterr()
    assert out.out == ""
    assert "PRIVATE" not in str(rejected.value) + out.err
    assert name + " --help" in str(rejected.value) + out.err


def test_no_options_keeps_the_original_stdio_route(service, monkeypatch):
    module, name, launch, configure = service
    monkeypatch.setattr("sys.argv", [name])
    module.main()
    launch.assert_called_once_with()


LAUNCHERS = [
    ("kalshi-mcp", "trading", "mcp_server"),
    ("kalshi-review-mcp", "review", "review_server"),
    ("kalshi-lab-mcp", "lab", "lab_server"),
]


@pytest.mark.parametrize("name,entry,module", LAUNCHERS)
def test_console_binding_calls_only_the_selected_mode(name, entry, module, monkeypatch):
    project = tomllib.loads(
        (Path(__file__).resolve().parents[1] / "pyproject.toml").read_text(encoding="utf8")
    )
    assert project["project"]["scripts"][name] == "kalshi_toolbox.mcp_cli:" + entry
    transport = Mock()
    load = Mock(return_value=transport)
    monkeypatch.setattr(mcp_cli, "import_module", load)
    monkeypatch.setattr("sys.argv", [name])
    getattr(mcp_cli, entry)()
    load.assert_called_once_with("kalshi_toolbox." + module)
    transport._run.assert_called_once_with()


@pytest.mark.parametrize("name,entry,module", LAUNCHERS)
def test_cli_help_and_rejected_args_need_no_mcp_package(name, entry, module, monkeypatch, capsys):
    load = Mock(side_effect=AssertionError("unexpected import"))
    monkeypatch.setattr(mcp_cli, "import_module", load)
    call = getattr(mcp_cli, entry)
    monkeypatch.setattr("sys.argv", [name, "--help"])
    call()
    assert name in capsys.readouterr().out
    for args in [["--read-only"], ["--help", "PRIVATE"], ["--check", "PRIVATE"]]:
        monkeypatch.setattr("sys.argv", [name, *args])
        with pytest.raises(SystemExit) as exc:
            call()
        assert name in str(exc.value) and "PRIVATE" not in str(exc.value)
    load.assert_not_called()


@pytest.mark.parametrize("name,entry,module", LAUNCHERS)
def test_missing_sdk_gives_an_offline_recovery_step(name, entry, module, monkeypatch):
    missing = ModuleNotFoundError("PRIVATE INSTALLATION", name="mcp")
    monkeypatch.setattr(mcp_cli, "import_module", Mock(side_effect=missing))
    monkeypatch.setattr("sys.argv", [name] + (["--check"] if entry == "lab" else []))
    with pytest.raises(SystemExit) as exc:
        getattr(mcp_cli, entry)()
    assert "PRIVATE" not in str(exc.value)
    assert '".[mcp]"' in str(exc.value) and "kalshi-lab-mcp --check" in str(exc.value)


def test_a_different_import_failure_is_not_an_absent_sdk(monkeypatch):
    missing = ModuleNotFoundError("unrelated", name="another_package")
    monkeypatch.setattr(mcp_cli, "import_module", Mock(side_effect=missing))
    monkeypatch.setattr("sys.argv", ["kalshi-lab-mcp", "--check"])
    with pytest.raises(ModuleNotFoundError) as exc:
        mcp_cli.lab()
    assert exc.value is missing


def test_lab_check_never_routes_to_an_account_server(monkeypatch, capsys):
    from kalshi_toolbox import lab_server

    monkeypatch.setattr(lab_server, "_serve", lambda: pytest.fail("stdio server"))
    monkeypatch.setattr("sys.argv", ["kalshi-lab-mcp", "--check"])
    mcp_cli.lab()
    data = json.loads(capsys.readouterr().out)
    assert data["ok"] and data["fictional"] and len(data["checks"]) == 4
