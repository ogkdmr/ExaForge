"""Tests for the Aegis bridge module."""

from __future__ import annotations

import sys
import types
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from exaforge.config import AegisConfig
from exaforge.aegis_bridge import _aegis_available, get_endpoint_pool


class TestAegisAvailable:
    def test_returns_bool(self) -> None:
        result = _aegis_available()
        assert isinstance(result, bool)


class TestGetEndpointPool:
    def test_loads_from_file(self, endpoints_file: Path) -> None:
        cfg = AegisConfig(
            auto_launch=False,
            endpoints_file=endpoints_file,
        )
        pool = get_endpoint_pool(cfg)
        assert len(pool.endpoints) == 2

    def test_missing_file_raises(self, tmp_dir: Path) -> None:
        cfg = AegisConfig(
            auto_launch=False,
            endpoints_file=tmp_dir / "nonexistent.txt",
        )
        with pytest.raises(FileNotFoundError):
            get_endpoint_pool(cfg)

    def test_no_endpoints_file_without_auto_launch_raises(self) -> None:
        cfg = AegisConfig(auto_launch=False, endpoints_file=None)
        with pytest.raises(ValueError, match="endpoints_file"):
            get_endpoint_pool(cfg)

    def test_auto_launch_without_aegis_raises(
        self, tmp_dir: Path
    ) -> None:
        cfg = AegisConfig(
            auto_launch=True,
            config_path=tmp_dir / "aegis.yaml",
        )
        # Ensure the config file exists so we don't hit the earlier check
        (tmp_dir / "aegis.yaml").write_text("model: test\n")
        with patch(
            "exaforge.aegis_bridge._aegis_available", return_value=False
        ):
            with pytest.raises(ImportError, match="aegis"):
                get_endpoint_pool(cfg)

    def test_auto_launch_missing_config_path_raises(
        self, tmp_dir: Path
    ) -> None:
        cfg = AegisConfig(auto_launch=True, config_path=None)
        with pytest.raises(FileNotFoundError, match="config_path"):
            get_endpoint_pool(cfg)

    def test_auto_launch_mocked_aegis(
        self, tmp_dir: Path, endpoints_file: Path
    ) -> None:
        """Test the full launch path with mocked Aegis modules."""
        aegis_yaml = tmp_dir / "aegis.yaml"
        aegis_yaml.write_text("model: test\naccount: test\n")

        cfg = AegisConfig(
            auto_launch=True,
            config_path=aegis_yaml,
            local_runs_dir=tmp_dir,
        )

        mock_aegis_cfg = MagicMock()
        mock_load = MagicMock(return_value=mock_aegis_cfg)
        mock_generate = MagicMock(return_value="#!/bin/bash\n")
        mock_submit = MagicMock(return_value="12345.pbs")
        mock_wait = MagicMock(
            return_value=["node1:8000", "node2:8000"]
        )

        # Create mock aegis modules in sys.modules
        aegis_mod = types.ModuleType("aegis")
        aegis_config_mod = types.ModuleType("aegis.config")
        aegis_scheduler_mod = types.ModuleType("aegis.scheduler")

        mock_make_run_dir = MagicMock(return_value=tmp_dir)

        aegis_config_mod.load_config = mock_load
        aegis_scheduler_mod.make_run_dir = mock_make_run_dir
        aegis_scheduler_mod.generate_pbs_script = mock_generate
        aegis_scheduler_mod.submit_job = mock_submit
        aegis_scheduler_mod.wait_for_endpoints = mock_wait

        # Remove any cached import of the bridge function
        import importlib
        import exaforge.aegis_bridge

        with patch.dict(
            sys.modules,
            {
                "aegis": aegis_mod,
                "aegis.config": aegis_config_mod,
                "aegis.scheduler": aegis_scheduler_mod,
            },
        ):
            importlib.reload(exaforge.aegis_bridge)
            from exaforge.aegis_bridge import get_endpoint_pool as gep

            pool = gep(cfg)
            assert len(pool.endpoints) == 2
            mock_load.assert_called_once()
            mock_submit.assert_called_once()

        # Restore
        importlib.reload(exaforge.aegis_bridge)



class TestLaunchTokenHandling:
    def test_token_not_serialised_and_forwarded_via_env(
        self, tmp_dir: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Aegis writes config.hf_token into the PBS script on disk, and a
        config value shadows $HF_TOKEN in the job, so the bridge must clear
        it before generate_pbs_script and pass the real token to submit_job.
        """
        import importlib

        import exaforge.aegis_bridge

        monkeypatch.setenv("HF_TOKEN", "hf_real")
        aegis_yaml = tmp_dir / "aegis.yaml"
        aegis_yaml.write_text("model: test\n")
        cfg = AegisConfig(
            auto_launch=True, config_path=aegis_yaml, local_runs_dir=tmp_dir
        )

        aegis_cfg = MagicMock()
        aegis_cfg.hf_token = "<TOKEN>"
        seen: dict = {}

        def fake_generate(c, run_dir):  # type: ignore[no-untyped-def]
            seen["token_at_generate"] = c.hf_token
            return "#PBS -N aegis\n"

        mock_submit = MagicMock(return_value="1.pbs")
        mods = {
            "aegis": types.ModuleType("aegis"),
            "aegis.config": types.ModuleType("aegis.config"),
            "aegis.scheduler": types.ModuleType("aegis.scheduler"),
        }
        mods["aegis.config"].load_config = MagicMock(return_value=aegis_cfg)
        mods["aegis.scheduler"].generate_pbs_script = fake_generate
        mods["aegis.scheduler"].submit_job = mock_submit
        mods["aegis.scheduler"].wait_for_endpoints = MagicMock(
            return_value=["n1:8000"]
        )

        with patch.dict(sys.modules, mods):
            importlib.reload(exaforge.aegis_bridge)
            exaforge.aegis_bridge.launch_aegis(cfg)
        importlib.reload(exaforge.aegis_bridge)

        assert seen["token_at_generate"] is None
        assert mock_submit.call_args.kwargs["hf_token"] == "hf_real"


class TestResolveHfToken:
    @pytest.fixture(autouse=True)
    def _clean_env(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv("HF_TOKEN", raising=False)
        monkeypatch.delenv("HUGGING_FACE_HUB_TOKEN", raising=False)

    def test_env_overrides_config(self, monkeypatch: pytest.MonkeyPatch) -> None:
        from exaforge.aegis_bridge import resolve_hf_token

        monkeypatch.setenv("HF_TOKEN", "hf_from_env")
        assert resolve_hf_token("<TOKEN>") == "hf_from_env"
        assert resolve_hf_token("hf_from_yaml") == "hf_from_env"

    def test_hub_env_var_is_exported_as_hf_token(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """qsub -v HF_TOKEN only forwards $HF_TOKEN, so it must be set."""
        import os

        from exaforge.aegis_bridge import resolve_hf_token

        monkeypatch.setenv("HUGGING_FACE_HUB_TOKEN", "hf_hub")
        assert resolve_hf_token(None) == "hf_hub"
        assert os.environ["HF_TOKEN"] == "hf_hub"

    def test_yaml_token_is_exported(self) -> None:
        import os

        from exaforge.aegis_bridge import resolve_hf_token

        assert resolve_hf_token("hf_from_yaml") == "hf_from_yaml"
        assert os.environ["HF_TOKEN"] == "hf_from_yaml"
        del os.environ["HF_TOKEN"]

    @pytest.mark.parametrize("value", [None, "", "  ", "<TOKEN>"])
    def test_no_token_returns_none_with_warning(
        self, value: object, caplog: pytest.LogCaptureFixture
    ) -> None:
        import os

        from exaforge.aegis_bridge import resolve_hf_token

        assert resolve_hf_token(value) is None  # type: ignore[arg-type]
        assert "HF_TOKEN" not in os.environ
        assert "HF_TOKEN" in caplog.text
