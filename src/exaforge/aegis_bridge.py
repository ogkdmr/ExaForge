"""Programmatic Aegis integration.

Launches vLLM instances on Aurora via Aegis's scheduler and waits
for the endpoints file to appear.  Falls back gracefully when the
``aegis`` package is not installed.
"""

from __future__ import annotations

import logging
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Optional

from exaforge.config import AegisConfig
from exaforge.endpoints import EndpointPool

logger = logging.getLogger(__name__)


def _aegis_available() -> bool:
    """Return True if the aegis package is importable."""
    try:
        import aegis  # noqa: F401

        return True
    except ImportError:
        return False


_HF_TOKEN_ENV_VARS = ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN")


def _is_placeholder(value: Optional[str]) -> bool:
    """True for empty values and ``<TOKEN>``-style placeholders."""
    v = (value or "").strip()
    return not v or (v.startswith("<") and v.endswith(">"))


def resolve_hf_token(configured: Optional[str]) -> Optional[str]:
    """Resolve the Hugging Face token and export it as ``$HF_TOKEN``.

    Aegis's ``submit_job`` runs ``qsub -v HF_TOKEN`` whenever its
    ``hf_token`` argument is truthy, which forwards the *submitting
    shell's* ``HF_TOKEN`` to the PBS job (the YAML value itself is never
    used).  So the resolved token must live in ``os.environ`` for
    gated-model downloads to work.

    Precedence: ``$HF_TOKEN``, ``$HUGGING_FACE_HUB_TOKEN``, then the
    YAML value.  Placeholders (``<TOKEN>``) and empty values count as
    "no token" and yield ``None`` so Aegis skips ``-v HF_TOKEN``.  No
    token is fine for models served from local weights.
    """
    token: Optional[str] = None
    for var in _HF_TOKEN_ENV_VARS:
        env_val = os.environ.get(var, "").strip()
        if env_val:
            logger.info("Using Hugging Face token from $%s", var)
            token = env_val
            break
    if token is None and not _is_placeholder(configured):
        token = (configured or "").strip()
        logger.info("Using Hugging Face token from the Aegis config")

    if token is None:
        logger.warning(
            "No Hugging Face token found (set $HF_TOKEN); gated model "
            "downloads will fail. Ignore if using local model weights."
        )
        return None

    os.environ["HF_TOKEN"] = token
    return token


def launch_aegis(config: AegisConfig) -> list[str]:
    """Submit an Aegis PBS job and wait for endpoints.

    Parameters
    ----------
    config : AegisConfig
        ExaForge's Aegis sub-config.  Requires ``config_path`` to
        point at a valid Aegis YAML file.

    Returns
    -------
    list[str]
        Lines from the endpoints file (``host:port``).

    Raises
    ------
    ImportError
        If the ``aegis`` package is not installed.
    FileNotFoundError
        If the Aegis config file does not exist.
    RuntimeError
        If the PBS job fails or endpoints never appear.
    """
    if config.config_path is None:
        raise FileNotFoundError(
            "aegis.config_path must be set when auto_launch is enabled"
        )

    if not _aegis_available():
        raise ImportError(
            "The 'aegis' package is required for auto_launch. "
            "Install it with: pip install aegis"
        )

    from aegis.config import load_config as load_aegis_config
    from aegis.scheduler import (
        generate_pbs_script,
        submit_job,
        wait_for_endpoints,
    )

    aegis_config_path = Path(config.config_path)
    if not aegis_config_path.is_file():
        raise FileNotFoundError(
            f"Aegis config not found: {aegis_config_path}"
        )

    logger.info("Loading Aegis config from %s", aegis_config_path)
    aegis_cfg = load_aegis_config(aegis_config_path)

    # All run artifacts (PBS script, logs, endpoints file) go into a
    # timestamped sub-directory of local_runs_dir.
    run_dir = config.local_runs_dir / datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir.mkdir(parents=True, exist_ok=True)
    run_endpoints_file = run_dir / "aegis_endpoints.txt"
    logger.info("Run directory: %s", run_dir)

    # Validate consistency if user explicitly set endpoints_file.
    if config.endpoints_file is not None:
        aegis_raw = Path(aegis_cfg.endpoints_file) if getattr(aegis_cfg, "endpoints_file", None) else None
        if aegis_raw is not None and aegis_raw.resolve() != config.endpoints_file.resolve():
            raise ValueError(
                f"endpoints_file mismatch between ExaForge config "
                f"({config.endpoints_file}) and Aegis config ({aegis_raw}). "
                "Set both to the same path, or omit endpoints_file from the "
                "ExaForge config to use the run directory automatically."
            )

    # Always write to the run-specific path regardless of what Aegis config says.
    aegis_cfg.endpoints_file = str(run_endpoints_file)

    logger.info("Generating PBS script")
    # Resolve the HF token BEFORE generating the script, then strip it from
    # the Aegis config: Aegis serialises config.hf_token into the PBS script
    # and the job's .aegis_config.yaml (on disk), and inside the job a
    # config value (even a "<TOKEN>" placeholder) shadows $HF_TOKEN.  The
    # token travels only via the environment (qsub -v HF_TOKEN).
    hf_token = resolve_hf_token(getattr(aegis_cfg, "hf_token", None))
    aegis_cfg.hf_token = None
    script = generate_pbs_script(aegis_cfg, run_dir=run_dir)
    script = script.replace("#PBS -N aegis", "#PBS -N exaforge", 1)

    logger.info("Submitting PBS job")
    job_id = submit_job(script, hf_token=hf_token, run_dir=run_dir)

    logger.info("Waiting for endpoints (job %s)", job_id)
    print(
        "Waiting for vLLM instances to come online...",
        file=sys.stdout,
        flush=True,
    )

    endpoints = wait_for_endpoints(
        endpoints_file=str(run_endpoints_file),
        job_id=job_id,
    )
    logger.info("Aegis ready: %d endpoint(s)", len(endpoints))
    return endpoints


def get_endpoint_pool(config: AegisConfig) -> EndpointPool:
    """Obtain an EndpointPool, launching Aegis if configured.

    If ``config.auto_launch`` is True, submits an Aegis PBS job and
    waits for endpoints.  Otherwise, reads endpoints from the file
    specified by ``config.endpoints_file``.

    Parameters
    ----------
    config : AegisConfig
        ExaForge's Aegis sub-config.

    Returns
    -------
    EndpointPool
        A pool ready for inference.
    """
    if config.auto_launch:
        endpoints_lines = launch_aegis(config)
        return EndpointPool.from_lines(endpoints_lines)

    if config.endpoints_file is None:
        raise ValueError(
            "aegis.endpoints_file must be set when auto_launch is false"
        )
    return EndpointPool.from_file(config.endpoints_file)
