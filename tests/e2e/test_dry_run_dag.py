"""Dry-run tests of the Snakemake forward-pass DAG.

``snakemake -n`` parses the Snakefile and plans the job graph without running any
container, so it catches wiring and parse-time errors with no Docker.

Stages 3 and 4 fan out one job per flux surface behind ``prepare`` checkpoints, so
a dry-run plans only up to each checkpoint plus the deferred ``collect`` gathers;
the per-surface ``run_one`` layer enters the DAG only after a real ``prepare``
writes its manifest.

Overriding ``output_dir`` to a tmp dir keeps the Snakefile's parse-time
``prepare_neopax_config`` write, and every planned artifact path, out of the repo,
and ``--runtime-source-cache-path`` keeps Snakemake's own runtime source cache under
tmp. This is not full filesystem hermeticity: Snakemake still writes ``.snakemake/``
metadata into the repo root during a dry run, but that directory is gitignored.
``--workflow-profile none`` stops a user-level profile from injecting flags, so the
planned DAG is the same everywhere.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import tomllib
from pathlib import Path

import pytest
import yaml

from src.j_subloop import current_paths
from src.ouroboros import _write_loop_overrides
from src.utils import RESOLVED_COMMON_CONFIG, resolve_pipeline_paths
from stages.common.current_density_feedback_contract import build_record, resolve_settings
from tests.helpers.runs import W7X_RUNS

REPO_ROOT = Path(__file__).resolve().parents[2]
FORWARD_RULES = (
    "stage1_vmex",
    "stage2_boozer",
    "stage3_prepare",
    "stage3_collect",
    "stage4_prepare",
    "stage4_collect",
    "stage5_neopax",
)
# The per-surface run_one rules are gated behind the prepare checkpoints, so a plan built
# before any manifest exists must not schedule them.
DEFERRED_RULES = ("stage3_run_one", "stage4_run_one")


def _dry_run(
    tmp_path: Path,
    targets: list[str],
    config_overrides: list[str],
    extra_configfiles: list[str] | None = None,
    printshellcmds: bool = False,
    configfile: str = "inputs/quick_run/config.yaml",
    extra_args: list[str] | None = None,
) -> subprocess.CompletedProcess:
    """Plan a run with ``snakemake -n`` and redirect writes to ``tmp_path``.

    ``extra_configfiles`` are appended after the base config file under the same single
    ``--configfile`` flag, exactly as the loop driver passes its overrides file, and
    ``printshellcmds`` adds ``-p`` so planned shell commands can be asserted on.
    ``extra_args`` supplies optional resource and executor settings.
    """
    return subprocess.run(
        ["snakemake", "-n", *(["-p"] if printshellcmds else []), *targets,
         *(extra_args or []),
         "--configfile", configfile, *(extra_configfiles or []),
         "--workflow-profile", "none",
         "--runtime-source-cache-path", f"{tmp_path}/srccache",
         "--config", f"output_dir={tmp_path}/out", *config_overrides],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
    )


def _write_convergence_override(tmp_path: Path, method: str) -> str:
    """Write a layered run config that changes only the convergence method."""
    path = tmp_path / f"convergence-{method}.yaml"
    path.write_text(yaml.safe_dump({"convergence": {"method": method}}))
    return str(path)


# The test plans the forward pass with the default and a custom neoclassical filename.
# The plan includes every rule visible before the checkpoints run, including the deferred collection rules.
# The default target excludes the loop's post-processing rule.
@pytest.mark.parametrize("custom_output", [False, True], ids=["default", "custom-filename"])
def test_forward_pass_dag_dry_run(tmp_path: Path, custom_output: bool) -> None:
    extra_configfiles = []
    filename = "dkx_flux_profiles.h5"
    if custom_output:
        filename = "custom_dkx_flux.h5"
        overrides = tmp_path / "flux-filename.yaml"
        overrides.write_text(yaml.safe_dump({"filenames": {"s3_output": filename}}))
        extra_configfiles.append(str(overrides))
    result = _dry_run(tmp_path, targets=[], config_overrides=[],
                      extra_configfiles=extra_configfiles, printshellcmds=True)
    output = result.stdout + result.stderr
    assert result.returncode == 0, output
    stage1_command = next(line for line in output.splitlines() if "run_vmex.py" in line)
    assert all(flag in stage1_command for flag in ("run_vmex.py --input", "--output", "--device cpu")), output
    stage3_prepare = next(line for line in output.splitlines() if "dkx_radial_scan.py prepare" in line)
    assert "stage-3-dkx-cpu" in stage3_prepare, output
    assert "--dkx-template" in stage3_prepare, output
    stage3_collect = next(line for line in output.splitlines() if "dkx_radial_scan.py collect" in line)
    assert f"--output {tmp_path}/out/stage3_neoclassical/{filename}" in stage3_collect, output
    resolved = (tmp_path / "out/stage5_transport" / RESOLVED_COMMON_CONFIG).read_text()
    assert f'neoclassical_file = "../stage3_neoclassical/{filename}"' in resolved, resolved
    for rule in FORWARD_RULES:
        assert rule in output, f"rule {rule} not scheduled:\n{output}"
    assert "stage5_post_processing" not in output  # rule all is a pure forward pass
    # Dry-run visibility ends at the unexecuted prepare checkpoints: the per-surface jobs
    # must be absent and Snakemake must announce that the DAG grows after the checkpoints.
    for rule in DEFERRED_RULES:
        assert rule not in output, f"per-surface rule {rule} planned before its checkpoint ran:\n{output}"
    assert "checkpoint jobs" in output, output


@pytest.mark.parametrize(("run", "stage3_enabled"), [(run, run.endswith("neoclassical_on")) for run in W7X_RUNS])
def test_w7x_forward_pass_dag_dry_run(tmp_path: Path, run: str, stage3_enabled: bool) -> None:
    """W7-X runs schedule DKX only when neoclassical transport is enabled."""
    result = _dry_run(tmp_path, targets=[], config_overrides=[], configfile=f"inputs/{run}/config.yaml",
                      printshellcmds=True)
    output = result.stdout + result.stderr
    assert result.returncode == 0, output
    for rule in FORWARD_RULES:
        expected = stage3_enabled or not rule.startswith("stage3_")
        assert (rule in output) == expected, f"rule {rule} scheduling mismatch:\n{output}"
    resolved = tomllib.loads((tmp_path / "out/stage5_transport" / RESOLVED_COMMON_CONFIG).read_text())
    if stage3_enabled:
        assert "stage-3-dkx-gpu" in output, output
        assert resolved["neoclassical"]["flux_model"] == "dkx_fluxes_r_file"
        assert resolved["neoclassical"]["neoclassical_file"] == "../stage3_neoclassical/dkx_flux_profiles.h5"
    else:
        assert "Stage 3 is skipped" in output, output
        assert "dkx_radial_scan.py" not in output, output
        assert "stage3_neoclassical" not in output, output
        assert not (tmp_path / "out/stage3_neoclassical").exists()
        assert resolved["neoclassical"]["flux_model"] == "none"
        assert resolved["neoclassical"].get("neoclassical_file", "") == ""


# When you explicitly ask Snakemake to build the convergence-signal file (the loop-closing target), the post-processing
# rule SHOULD be pulled in. This resolves that target path, dry-runs with it as the goal, and asserts
# `stage5_post_processing` now appears in the plan, confirming the loop-closing rule wires up on demand.
def test_s5_signal_target_schedules_post_processing(tmp_path: Path) -> None:
    config = yaml.safe_load((REPO_ROOT / "inputs/quick_run/config.yaml").read_text())
    s5_signal = resolve_pipeline_paths(config, output_dir=f"{tmp_path}/out")["s5_signal"]
    result = _dry_run(tmp_path, targets=[s5_signal], config_overrides=[])
    output = result.stdout + result.stderr
    assert result.returncode == 0, output
    # Requesting the convergence signal pulls in the loop-closing rule and formats its
    # shell string, which rule all (a pure forward pass) never reaches.
    assert "stage5_post_processing" in output, output


def test_convergence_method_reaches_the_post_processing_command(tmp_path: Path) -> None:
    config = yaml.safe_load((REPO_ROOT / "inputs/quick_run/config.yaml").read_text())
    s5_signal = resolve_pipeline_paths(config, output_dir=f"{tmp_path}/out")["s5_signal"]

    baseline = _dry_run(tmp_path, targets=[s5_signal], config_overrides=[], printshellcmds=True)
    baseline_output = baseline.stdout + baseline.stderr
    assert baseline.returncode == 0, baseline_output
    assert "--pressure-convergence-method pointwise" in baseline_output, baseline_output

    rms = _dry_run(
        tmp_path,
        targets=[s5_signal],
        config_overrides=[],
        extra_configfiles=[_write_convergence_override(tmp_path, "rms")],
        printshellcmds=True,
    )
    rms_output = rms.stdout + rms.stderr
    assert rms.returncode == 0, rms_output
    assert "--pressure-convergence-method rms" in rms_output, rms_output


def test_unknown_convergence_method_fails_at_parse_time(tmp_path: Path) -> None:
    result = _dry_run(
        tmp_path,
        targets=[],
        config_overrides=[],
        extra_configfiles=[_write_convergence_override(tmp_path, "maximum")],
    )
    output = result.stdout + result.stderr
    assert result.returncode != 0, output
    assert "config['convergence']['method']" in output, output
    assert "'rms', 'pointwise'" in output, output


# From iteration 2 the loop driver appends its loop_overrides.yaml after the base config file, switching both stage
# prepares to the prescribed profiles carried by the seeded common_input.toml. This plans the loop-closing target with
# and without that overrides file (written by the real driver helper) and asserts the printed shell commands flip from
# analytical to prescribed, and that the post-processing rule always invokes the prescribed-profiles writer.
def test_loop_overrides_switch_stage_prepares_to_prescribed(tmp_path: Path) -> None:
    config = yaml.safe_load((REPO_ROOT / "inputs/quick_run/config.yaml").read_text())
    s5_signal = resolve_pipeline_paths(config, output_dir=f"{tmp_path}/out")["s5_signal"]

    baseline = _dry_run(tmp_path, targets=[s5_signal], config_overrides=[], printshellcmds=True)
    output = baseline.stdout + baseline.stderr
    assert baseline.returncode == 0, output
    assert output.count("--profiles-source analytical") == 2, output
    assert "write_prescribed_profiles_from_transport_h5.py" in output, output
    assert "--output-toml" in output, output

    overrides = _write_loop_overrides(tmp_path)
    result = _dry_run(tmp_path, targets=[s5_signal], config_overrides=[],
                      extra_configfiles=[str(overrides)], printshellcmds=True)
    output = result.stdout + result.stderr
    assert result.returncode == 0, output
    assert output.count("--profiles-source prescribed") == 2, output
    assert "--profiles-source analytical" not in output, output


# The Snakefile validates the GPU pool config at parse time, before any job runs. The retired `device` key must be
# rejected (non-zero exit) with a migration hint naming the gpu_ids replacement, confirming an out-of-date config is
# caught early rather than silently planning a CPU run.
def test_device_key_fails_at_parse_with_migration_hint(tmp_path: Path) -> None:
    result = _dry_run(tmp_path, targets=[], config_overrides=["device=gpu"])
    output = result.stdout + result.stderr
    assert result.returncode != 0, output
    assert "gpu_ids" in output, output


def test_apptainer_runtime_plans_native_gpu_image_and_absolute_binds(tmp_path: Path) -> None:
    """The CHTC runtime must not leave a nested ``docker run`` in planned jobs."""
    result = _dry_run(
        tmp_path,
        targets=[],
        config_overrides=["container_runtime=apptainer", "gpu_ids=all"],
        printshellcmds=True,
    )
    output = result.stdout + result.stderr
    assert result.returncode == 0, output
    assert "apptainer run --unsquash --nv" in output, output
    assert 'oras://ghcr.io/driftless-star/driftless-star:apptainer-stage-1-vmex-gpu' in output, output
    assert 'oras://ghcr.io/driftless-star/driftless-star:apptainer-stage-3-dkx-gpu' in output, output
    assert f'--bind "{tmp_path}/out:{tmp_path}/out"' in output, output
    assert "docker run" not in output, output


def test_unknown_container_runtime_fails_at_parse(tmp_path: Path) -> None:
    result = _dry_run(tmp_path, targets=[], config_overrides=["container_runtime=singularity"])
    output = result.stdout + result.stderr
    assert result.returncode != 0, output
    assert "container_runtime" in output, output


# A perturbed fd_gradients sibling run-directory must be schedulable by stage4_run_one exactly like a baseline
# surface: its basename satisfies the shared SURF_PATTERN wildcard constraint, so asking Snakemake to build that
# run.diagnostics.csv plans the per-surface rule. A sibling whose channel letter falls outside n/t violates the
# constraint, so no rule can produce it and the DAG build aborts at parse time.
def test_perturbed_surface_target_matches_run_one(tmp_path: Path) -> None:
    config = yaml.safe_load((REPO_ROOT / "inputs/quick_run/config.yaml").read_text())
    stage4_dir = resolve_pipeline_paths(config, output_dir=f"{tmp_path}/out")["stage4_dir"]
    good = f"{stage4_dir}/runs/rho_003_r0p2500_fd_n_D/run.diagnostics.csv"
    result = _dry_run(tmp_path, targets=[good], config_overrides=[])
    output = result.stdout + result.stderr
    assert result.returncode == 0, output
    assert "stage4_run_one" in output, output
    # A malformed sibling (fd_x is not a valid density/temperature channel) matches no rule.
    bad = f"{stage4_dir}/runs/rho_003_r0p2500_fd_x_D/run.diagnostics.csv"
    result = _dry_run(tmp_path, targets=[bad], config_overrides=[])
    output = result.stdout + result.stderr
    assert result.returncode != 0, output
    assert "No rule to produce" in output, output


# With a real manifest on disk and its upstream equilibrium and Boozer outputs already present, the stage4_prepare
# checkpoint is up to date, so a dry run expands its gather and schedules one stage4_run_one per manifest entry,
# including the perturbed sibling. Every committed file the DAG consumes lives under inputs/quick_run/ and carries its
# checkout mtime, so the dummy upstream outputs and the manifest are stamped strictly newer than all of them, in DAG
# order, keeping every rule up to date however recently the repo was cloned. Only the manifest basenames matter, so
# container-absolute run_dir paths work.
def test_perturbed_manifest_expands_fan_out(tmp_path: Path) -> None:
    config = yaml.safe_load((REPO_ROOT / "inputs/quick_run/config.yaml").read_text())
    paths = resolve_pipeline_paths(config, output_dir=f"{tmp_path}/out")
    newest_input = max(p.stat().st_mtime for p in (REPO_ROOT / paths["input_dir"]).rglob("*") if p.is_file())
    for key in ("s1_output", "s2_output"):
        artifact = Path(paths[key])
        artifact.parent.mkdir(parents=True, exist_ok=True)
        artifact.write_text("")
        os.utime(artifact, (newest_input + 100, newest_input + 100))
    manifest = Path(paths["stage4_manifest"])
    manifest.parent.mkdir(parents=True, exist_ok=True)
    for surface in ("rho_001_r0p2500", "rho_001_r0p2500_fd_n_D"):
        runtime_input = manifest.parent / "runs" / surface / "input.toml"
        runtime_input.parent.mkdir(parents=True, exist_ok=True)
        runtime_input.write_text("[physics]\nbeta = 0.0\n")
    manifest.write_text(
        json.dumps(
            {
                "runs": [
                    {"run_dir": "/container/abs/runs/rho_001_r0p2500"},
                    {"run_dir": "/container/abs/runs/rho_001_r0p2500_fd_n_D"},
                ]
            }
        )
    )
    os.utime(manifest, (newest_input + 200, newest_input + 200))
    result = _dry_run(tmp_path, targets=[paths["s4_output"]], config_overrides=[])
    output = result.stdout + result.stderr
    assert result.returncode == 0, output
    assert "stage4_run_one" in output, output
    assert "rho_001_r0p2500_fd_n_D" in output, output


def _prepared_stage4_surface(tmp_path: Path) -> tuple[dict, Path]:
    """Write the artifacts needed to expand a prepared Stage 4 checkpoint."""
    config = yaml.safe_load((REPO_ROOT / "inputs/quick_run/config.yaml").read_text())
    paths = resolve_pipeline_paths(config, output_dir=f"{tmp_path}/out")
    for key in ("s1_output", "s2_output"):
        artifact = Path(paths[key])
        artifact.parent.mkdir(parents=True, exist_ok=True)
        artifact.write_text("prepared equilibrium\n")
    run_dir = Path(paths["stage4_dir"]) / "runs" / "rho_001_r0p2500"
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "input.toml").write_text("[physics]\nbeta = 0.0\n")
    Path(paths["stage4_manifest"]).write_text(json.dumps({
        "schema_version": 3, "runs": [{"run_dir": str(run_dir)}],
    }))
    (run_dir / "run.diagnostics.csv").write_text("t,heat_flux,particle_flux\n1,2,3\n")
    return paths, run_dir


def test_stage4_existing_diagnostics_without_completion_schedules_worker(tmp_path: Path) -> None:
    paths, run_dir = _prepared_stage4_surface(tmp_path)
    result = _dry_run(tmp_path, targets=[paths["s4_output"]], config_overrides=[])
    output = result.stdout + result.stderr
    assert result.returncode == 0, output
    assert "rule stage4_run_one:" in output, output
    assert str(run_dir / "run.completion.json") in output, output
    assert "Missing output files" in output, output


def test_stage4_runtime_input_edit_schedules_worker(tmp_path: Path) -> None:
    paths, run_dir = _prepared_stage4_surface(tmp_path)
    (run_dir / "run.completion.json").write_text("{}\n")
    result = _dry_run(tmp_path, targets=[paths["s4_output"]], config_overrides=[])
    output = result.stdout + result.stderr
    assert result.returncode == 0, output
    assert "rule stage4_run_one:" not in output, output
    runtime_input = run_dir / "input.toml"
    runtime_input.write_text("[physics]\nbeta = 0.05\n")
    newer = (run_dir / "run.completion.json").stat().st_mtime + 2.0
    os.utime(runtime_input, (newer, newer))
    result = _dry_run(tmp_path, targets=[paths["s4_output"]], config_overrides=[])
    output = result.stdout + result.stderr
    assert result.returncode == 0, output
    assert "rule stage4_run_one:" in output, output
    assert str(runtime_input) in output, output
    assert "Updated input files" in output, output


def test_frozen_stage4_reuses_flux_without_surface_completion_markers(tmp_path: Path) -> None:
    config = yaml.safe_load((REPO_ROOT / "inputs/quick_run/config.yaml").read_text())
    reuse = resolve_pipeline_paths(config, output_dir=f"{tmp_path}/reuse")
    for key in ("s1_output", "s2_output", "s3_output", "s4_output"):
        artifact = Path(reuse[key])
        artifact.parent.mkdir(parents=True, exist_ok=True)
        artifact.write_text("frozen artifact\n")
    overrides = _write_loop_overrides(
        tmp_path,
        rerun={"stage1": False, "stage2": False, "stage3": False, "stage4": False, "stage5": True},
        reuse_output_dir=reuse["output_dir"],
    )
    result = _dry_run(tmp_path, targets=[], config_overrides=[], extra_configfiles=[str(overrides)])
    output = result.stdout + result.stderr
    assert result.returncode == 0, output
    for rule in ("stage4_prepare", "stage4_run_one", "stage4_collect"):
        assert f"rule {rule}:" not in output, output
    assert "rule stage5_neopax:" in output, output
    assert reuse["s4_output"] in output, output


# From iteration 2 with frozen stages, the driver's overrides file names the iteration 1 tree and restates the validated
# rerun map. This freezes Stages 1 and 2 exactly as the driver would (via the real overrides writer), fakes their
# artifacts in the reuse tree, and asserts the plan omits both frozen rules while still scheduling Stages 3/4/5 and
# post-processing, with the composed prepare commands reading the wout and boozmn from the reuse tree rather than the
# current output tree. Omitted rules mean Snakemake treats the reuse-tree files as plain inputs it can never rebuild,
# so iteration 1 records cannot be overwritten by a later pass.
def test_frozen_stages_absent_from_plan(tmp_path: Path) -> None:
    config = yaml.safe_load((REPO_ROOT / "inputs/quick_run/config.yaml").read_text())
    reuse = resolve_pipeline_paths(config, output_dir=f"{tmp_path}/reuse")
    for key in ("s1_output", "s2_output"):
        artifact = Path(reuse[key])
        artifact.parent.mkdir(parents=True, exist_ok=True)
        artifact.write_text("")
    overrides = _write_loop_overrides(
        tmp_path,
        rerun={"stage1": False, "stage2": False, "stage3": True, "stage4": True, "stage5": True},
        reuse_output_dir=reuse["output_dir"],
    )
    s5_signal = resolve_pipeline_paths(config, output_dir=f"{tmp_path}/out")["s5_signal"]
    result = _dry_run(tmp_path, targets=[s5_signal], config_overrides=[],
                      extra_configfiles=[str(overrides)], printshellcmds=True)
    output = result.stdout + result.stderr
    assert result.returncode == 0, output
    for rule in ("stage3_prepare", "stage4_prepare", "stage5_neopax", "stage5_post_processing"):
        assert rule in output, f"rule {rule} not scheduled:\n{output}"
    # The Stage 2 output directory is also named stage2_boozer, and it legitimately appears in the reuse-tree paths
    # of the planned commands, so frozen rules are matched against the job header form instead of the bare name.
    for rule in ("rule stage1_vmex:", "rule stage2_boozer:"):
        assert rule not in output, f"frozen {rule.rstrip(':')} scheduled:\n{output}"
    # The composed commands must consume the frozen artifacts from the reuse tree, not the current output tree.
    assert reuse["s1_output"] in output, output
    assert reuse["s2_output"] in output, output


# A frozen Stage 3 keeps its iteration 1 provenance. Its override omits the Stage 3 profile-source
# switch, and no Stage 3 rule runs. The NEOPAX config must point ``neoclassical_file`` to the reuse
# tree with a relative path. NEOPAX resolves it from the output directory. Omitted rerun keys
# default to true. This case freezes Stages 1, 2 and 3. Stage 3 reads the Boozer transform.
# Therefore, Stage 2 must also remain frozen.
def test_frozen_stage3_keeps_iter1_provenance(tmp_path: Path) -> None:
    config = yaml.safe_load((REPO_ROOT / "inputs/quick_run/config.yaml").read_text())
    reuse = resolve_pipeline_paths(config, output_dir=f"{tmp_path}/reuse")
    for key in ("s1_output", "s2_output", "s3_output"):
        artifact = Path(reuse[key])
        artifact.parent.mkdir(parents=True, exist_ok=True)
        artifact.write_text("")
    overrides = tmp_path / "loop_overrides.yaml"
    overrides.write_text(
        "stage4:\n"
        "  gkx:\n"
        "    profiles_source: prescribed\n"
        "loop:\n"
        "  rerun:\n"
        "    stage1: false\n"
        "    stage2: false\n"
        "    stage3: false\n"
        f"  reuse_output_dir: {reuse['output_dir']}\n"
    )
    paths_out = resolve_pipeline_paths(config, output_dir=f"{tmp_path}/out")
    result = _dry_run(tmp_path, targets=[paths_out["s5_signal"]], config_overrides=[],
                      extra_configfiles=[str(overrides)], printshellcmds=True)
    output = result.stdout + result.stderr
    assert result.returncode == 0, output
    assert "stage3_prepare" not in output, output
    # Stage 4 still reruns and takes the frozen boozmn from the reuse tree.
    assert "stage4_prepare" in output, output
    assert reuse["s2_output"] in output, output
    assert output.count("--profiles-source prescribed") == 1, output
    assert "--profiles-source analytical" not in output, output
    resolved = Path(paths_out["s5_resolved_config"]).read_text()
    assert 'neoclassical_file = "../../reuse/stage3_neoclassical/dkx_flux_profiles.h5"' in resolved, resolved


# The rerun flags are validated at Snakefile parse time even without a reuse tree, so a hand-edited config freezing a
# stage whose input stages still rerun is rejected before any job runs, mirroring the device guard.
def test_invalid_rerun_combo_fails_at_parse(tmp_path: Path) -> None:
    overrides = tmp_path / "loop_overrides.yaml"
    overrides.write_text("loop:\n  rerun:\n    stage2: false\n")
    result = _dry_run(tmp_path, targets=[], config_overrides=[], extra_configfiles=[str(overrides)])
    output = result.stdout + result.stderr
    assert result.returncode != 0, output
    assert "config['loop']['rerun']['stage2']" in output, output


# Rerun flags without a reuse tree must not change the plan. Only the loop driver provides loop.reuse_output_dir, so a
# base config carrying frozen flags still plans the full forward pass on a plain invocation and on iteration 1.
def test_rerun_flags_without_a_reuse_tree_leave_plan_unchanged(tmp_path: Path) -> None:
    overrides = tmp_path / "loop_overrides.yaml"
    overrides.write_text(
        "loop:\n  rerun:\n    stage1: false\n    stage2: false\n    stage3: false\n    stage4: false\n"
    )
    result = _dry_run(tmp_path, targets=[], config_overrides=[], extra_configfiles=[str(overrides)])
    output = result.stdout + result.stderr
    assert result.returncode == 0, output
    for rule in FORWARD_RULES:
        assert rule in output, f"rule {rule} not scheduled:\n{output}"


# Freezing every stage while naming a reuse tree leaves nothing to build, so the Snakefile rejects it at parse time.
# The driver never emits this shape because an all-frozen config stops after iteration 1 without naming a reuse tree.
def test_reuse_tree_with_all_frozen_fails_at_parse(tmp_path: Path) -> None:
    overrides = tmp_path / "loop_overrides.yaml"
    overrides.write_text(
        "loop:\n"
        "  rerun:\n"
        "    stage1: false\n    stage2: false\n    stage3: false\n    stage4: false\n    stage5: false\n"
        f"  reuse_output_dir: {tmp_path}/reuse\n"
    )
    result = _dry_run(tmp_path, targets=[], config_overrides=[], extra_configfiles=[str(overrides)])
    output = result.stdout + result.stderr
    assert result.returncode != 0, output
    assert "freezes every enabled stage" in output, output


@pytest.mark.parametrize("frozen,profile_type", [
    (False, None), (False, "akima_spline"), (False, "cubic_spline"), (False, "power_series"),
    (True, "akima_spline"),
])
def test_quick_run_pressure_feedback_command(tmp_path, frozen, profile_type):
    override = tmp_path / "pressure.yaml"
    loop = {"rerun": {"stage1": not frozen}}
    if profile_type is not None:
        loop["pressure_profile_type"] = profile_type
    override.write_text(yaml.safe_dump({"loop": loop}))
    result = _dry_run(tmp_path, targets=[f"{tmp_path}/out/stage5_post_processing/converge_status.json"],
                      config_overrides=[], extra_configfiles=[str(override)], printshellcmds=True)
    output = result.stdout + result.stderr
    assert result.returncode == 0, output
    assert "stage1_vmex" in output  # Even a frozen stage must run on iteration 1.
    if frozen:
        assert "Pressure export skipped" in output
        assert "fit_vmec_pressure_from_transport_h5.py" not in output
    else:
        assert f"--profile-type {profile_type or 'power_series'}" in output
        assert "Pressure export skipped" not in output


def test_profile_parameter_settings_survive_loop_override(tmp_path: Path) -> None:
    enabled = tmp_path / "profile-parameters.yaml"
    enabled.write_text(yaml.safe_dump({"stage4": {"gkx": {
        "beta_source": "profiles", "collisionality_source": "profiles",
        "collisionality_scaling_factor": 0.25,
    }}}))
    loop_override = _write_loop_overrides(tmp_path)
    result = _dry_run(tmp_path, targets=[], config_overrides=[],
                      extra_configfiles=[str(enabled), str(loop_override)], printshellcmds=True)
    output = result.stdout + result.stderr
    assert result.returncode == 0, output
    command = next(line for line in output.splitlines() if "gkx_radial_scan.py prepare" in line)
    for value in ("--profiles-source prescribed", "--beta-source profiles",
                  "--collisionality-source profiles", "--collisionality-scaling-factor 0.25"):
        assert value in command


def test_dkx_response_manifest_schedules_every_sibling(tmp_path: Path) -> None:
    config = yaml.safe_load((REPO_ROOT / "inputs/quick_run/config.yaml").read_text())
    paths = resolve_pipeline_paths(config, output_dir=f"{tmp_path}/out")
    for key in ("s1_output", "s2_output"):
        artifact = Path(paths[key])
        artifact.parent.mkdir(parents=True, exist_ok=True)
        artifact.write_text("")
    manifest = Path(paths["stage3_manifest"])
    manifest.parent.mkdir(parents=True, exist_ok=True)
    surfaces = [
        f"rho_{idx:03d}_r{rho}{suffix}"
        for idx, rho in [(1, "0p2500"), (2, "0p5000")]
        for suffix in ("", "_fd_n_D", "_fd_t_D")
    ]
    manifest.write_text(json.dumps({"runs": [{"run_subdir": surface} for surface in surfaces]}))
    result = _dry_run(tmp_path, targets=[paths["s3_output"]], config_overrides=[])
    output = result.stdout + result.stderr
    assert result.returncode == 0, output
    assert output.count("rule stage3_run_one:") == len(surfaces), output
    for surface in surfaces:
        assert f"{surface}/result.json" in output, output


def _feedback_config(tmp_path):
    config = yaml.safe_load((REPO_ROOT / "inputs/quick_run/config.yaml").read_text())
    config.update(input_dir=str(tmp_path / "input"), output_dir=str(tmp_path / "out"))
    config["current_density_feedback"] = {"enabled": True}
    shutil.copytree(REPO_ROOT / "inputs/quick_run", tmp_path / "input")
    paths = resolve_pipeline_paths(config)
    context = {"settings": resolve_settings(config), "inputs": {
        "common_config": paths["s5_config"], "dkx_config": paths["s3_config"],
        "effective_config": str(tmp_path / "input/effective_config.yaml"),
    }}
    context_path = tmp_path / "input/current_density_feedback_context.json"
    config["current_density_feedback_pass"] = {"context": str(context_path)}
    Path(context["inputs"]["effective_config"]).write_text(yaml.safe_dump(config))
    context_path.write_text(json.dumps(context))
    return config, paths


def _feedback_dry_run(tmp_path, config, targets, *, overrides=()):
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(config))
    profile = yaml.safe_load((REPO_ROOT / "executors/htcondor/profiles/htcondor-gpu/config.yaml").read_text())
    profile_dir = tmp_path / "profile"
    profile_dir.mkdir(exist_ok=True)
    (profile_dir / "config.yaml").write_text(yaml.safe_dump({
        key: profile[key] for key in ("default-resources", "set-resources", "set-threads")
    }))
    result = _dry_run(
        tmp_path, targets=targets, config_overrides=list(overrides),
        configfile=str(config_path), printshellcmds=True,
        extra_args=["--cores", "8", "--profile", str(profile_dir)],
    )
    return result.returncode, result.stdout + result.stderr


def _accepted_feedback_pass(tmp_path, config, paths):
    pass_dir = Path(paths["output_dir"]) / "j_subloop/iter_2"
    accepted = resolve_pipeline_paths(config, input_dir=str(pass_dir / "input"),
                                      output_dir=str(pass_dir / "output"))
    Path(accepted["input_dir"]).mkdir(parents=True)
    for key in ("s1_input", "s3_config", "s4_config", "s5_config"):
        shutil.copy2(paths[key], accepted[key])
    for key in ("s1_output", "s2_output", "s3_output"):
        path = Path(accepted[key])
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(key)
    outputs = current_paths(accepted["output_dir"])
    Path(outputs["candidate"]).parent.mkdir(parents=True)
    Path(outputs["candidate"]).write_text(Path(accepted["s1_input"]).read_text())
    context_path = str(Path(accepted["input_dir"]) / "current_density_feedback_context.json")
    context = {"settings": resolve_settings(config), "inputs": {
        "common_config": accepted["s5_config"], "dkx_config": accepted["s3_config"],
        "effective_config": str(Path(accepted["input_dir"]) / "effective_config.yaml"),
    }}
    Path(context_path).write_text(json.dumps(context))
    Path(context["inputs"]["effective_config"]).write_text(yaml.safe_dump({
        **config, "input_dir": accepted["input_dir"], "output_dir": accepted["output_dir"],
        "current_density_feedback_pass": {"context": context_path},
    }))
    record = build_record(current_evaluation="wout_half_mesh", candidate_kind="copied", status="converged", residual=0.2, threshold=1.0,
                          measured_s=[.25, 1.0], j_dkx=[0.0, 0.0], j_vmex=[0.0, .2],
                          settings=resolve_settings(config), paths={
        "applied_input": accepted["s1_input"], "candidate_input": outputs["candidate"],
        "wout": accepted["s1_output"], "boozer": accepted["s2_output"], "aggregate": accepted["s3_output"],
        "context": context_path, **context["inputs"],
    })
    Path(outputs["record"]).write_text(json.dumps(record))
    config.pop("current_density_feedback_pass")
    config["artifact_reuse"] = {
        **{key: accepted[key] for key in ("s1_input", "s1_output", "s2_output", "s3_output")},
        "current_density_feedback_record": outputs["record"],
    }
    return accepted, outputs


@pytest.mark.parametrize("runtime", ["docker", "apptainer"])
def test_inner_adapter_target_runs_before_transport_and_uses_cpu(tmp_path, runtime):
    config, paths = _feedback_config(tmp_path)
    config.update(gpu_ids="all", container_runtime=runtime)
    code, output = _feedback_dry_run(tmp_path, config, [current_paths(paths["output_dir"])["record"]])
    assert code == 0, output
    for rule in ("stage1_vmex", "stage2_boozer", "stage3_collect", "stage1_current_density_feedback"):
        assert f"rule {rule}:" in output
    assert "checkpoint stage3_prepare:" in output
    assert "stage4_prepare:" not in output
    assert "stage5_neopax:" not in output
    block = re.search(r"rule stage1_current_density_feedback:\n(.*?)(?=\n\n|\Z)", output, re.DOTALL)[1]
    assert "threads: 4" in block
    assert "request_gpus=0" in block
    assert "stage-1-vmex-gpu env JAX_PLATFORMS=cpu python " in block
    assert "--gpus" not in block and "--nv " not in block and "src.gpu_slots" not in block


def test_transport_without_evidence_is_rejected_without_blocking_adapter(tmp_path):
    config, paths = _feedback_config(tmp_path)
    code, output = _feedback_dry_run(tmp_path, config, [paths["s5_signal"]])
    assert code != 0
    assert "Transport requires current convergence evidence" in output


@pytest.mark.parametrize("runtime", ["docker", "apptainer"])
def test_accepted_transport_uses_same_geometry_fluxes_and_pressure_input(tmp_path, runtime):
    config, paths = _feedback_config(tmp_path)
    config["container_runtime"] = runtime
    accepted, outputs = _accepted_feedback_pass(tmp_path, config, paths)
    code, output = _feedback_dry_run(tmp_path, config, [paths["s5_signal"]])
    assert code == 0, output
    for rule in ("stage1_vmex", "stage2_boozer", "stage3_prepare", "stage3_collect", "stage1_current_density_feedback"):
        assert f"{rule}:" not in output
    assert "checkpoint stage4_prepare:" in output
    assert "rule stage5_neopax:" in output
    assert "fit_vmec_pressure_from_transport_h5.py" in output
    assert "Pressure export skipped" not in output
    stage5 = output.split("rule stage5_neopax:", 1)[1].split("output:", 1)[0]
    for key in ("s1_output", "s2_output", "s3_output", "s1_input"):
        assert accepted[key] in stage5
    assert paths["s3_config"] != accepted["s3_config"]
    assert paths["s3_config"] in stage5
    assert outputs["record"] in stage5 and outputs["candidate"] in stage5
    stage4 = output.split("checkpoint stage4_prepare:", 1)[1].split("output:", 1)[0]
    assert accepted["s1_output"] in stage4 and accepted["s2_output"] in stage4
    post = output.split("rule stage5_post_processing:", 1)[1].split("output:", 1)[0]
    assert accepted["s1_input"] in post
    resolved = tomllib.loads(Path(paths["s5_resolved_config"]).read_text())
    assert resolved["neoclassical"]["neoclassical_file"] == os.path.relpath(accepted["s3_output"], paths["stage5_dir"])
    for key, artifact in (("vmec_file", "s1_output"), ("boozer_file", "s2_output")):
        assert resolved["geometry"][key] == os.path.relpath(accepted[artifact], paths["stage5_dir"])
    if runtime == "apptainer":
        assert set(re.findall(r'--bind "([^"]+)"', output)) == {
            "$PWD:/work", *(f"{paths[key]}:{paths[key]}" for key in ("input_dir", "output_dir")),
        }


@pytest.mark.parametrize("gpu_ids", ["null", "0"])
def test_transport_compares_gpu_settings_after_snakemake_cli_parsing(tmp_path, gpu_ids):
    config, paths = _feedback_config(tmp_path)
    config["gpu_ids"] = None if gpu_ids == "null" else "0"
    _accepted_feedback_pass(tmp_path, config, paths)
    code, output = _feedback_dry_run(tmp_path, config, [paths["s5_signal"]], overrides=[f"gpu_ids={gpu_ids}"])
    assert code == 0, output
    assert "rule stage5_neopax:" in output


def test_stale_evidence_rejects_transport(tmp_path):
    config, paths = _feedback_config(tmp_path)
    accepted, _ = _accepted_feedback_pass(tmp_path, config, paths)
    Path(accepted["s1_output"]).write_text("changed equilibrium")
    code, output = _feedback_dry_run(tmp_path, config, [paths["s5_signal"]])
    assert code != 0
    assert "Stale current density feedback artifact wout" in output
