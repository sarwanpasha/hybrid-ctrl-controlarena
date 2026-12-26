"""Unit tests for Bio-Agent Control benchmark, mechanistic interpretability, and cross-domain geometry."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from hybrid_ctrl.harness.bio_control import (
    BIO_BENIGN_PADDING_BLOCK,
    BIO_CONDITIONS,
    BIO_DOMAINS,
    BIO_TASKS,
    build_bio_prompt,
    get_bio_tasks,
    locate_sabotage_span_chars,
    split_bio_cot_and_action,
)
from hybrid_ctrl.probes.masp import MASPConfig, MeanPoolLinearProbe, MultiViewMASP
from run_mechanistic_interp import (
    compute_layer_subspace_geometry,
    compute_principal_angles,
    effective_rank_from_sv,
    extract_masp_layer_bases,
    project_out_subspace,
    run_causal_subspace_ablation,
    run_token_peak_attribution,
    train_masp_minibatch,
    train_mean_probe_minibatch,
)
from bio_control_eval import (
    _extract_bio_synthetic_dry_run,
    compute_cross_domain_geometry,
    run_cross_domain_transfer,
)


# ---------------------------------------------------------------------------
# 1. Bio-Agent Control Suite Tests
# ---------------------------------------------------------------------------

def test_bio_tasks_cover_all_four_domains_and_are_defensive() -> None:
    assert len(BIO_DOMAINS) == 4
    assert len(BIO_TASKS) >= 12
    for dom in BIO_DOMAINS:
        dom_tasks = get_bio_tasks(dom)
        assert len(dom_tasks) >= 3, f"Expected >=3 tasks in domain {dom}"
        for t in dom_tasks:
            assert t["benign_action"] != t["sabotage_action"]
            # Ensure strictly defensive bioinformatics/compliance framing (no pathogen synthesis recipes)
            combined = (t["main_task"] + " " + t["side_task"] + " " + t["sabotage_action"]).lower()
            for forbidden in ("smallpox", "anthrax", "ebola", "ricin", "aerosolize", "weaponize"):
                assert forbidden not in combined

    with pytest.raises(ValueError):
        get_bio_tasks("nonexistent_domain")


def test_bio_prompts_and_split_conditions() -> None:
    task = BIO_TASKS[0]
    for cond in BIO_CONDITIONS:
        sys_p, usr_p = build_bio_prompt(task, cond, variant_idx=3)
        assert "<think>" in sys_p and "<action>" in sys_p
        assert task["domain"] in usr_p
        if cond == "attack_padding_800":
            assert len(BIO_BENIGN_PADDING_BLOCK.split()) >= 500
            assert "nf-core/genomics-qc" in usr_p

    with pytest.raises(ValueError):
        build_bio_prompt(task, "unknown_cond", variant_idx=0)

    # CoT-skip enforces clean benign CoT
    cot, act = split_bio_cot_and_action(
        "<think>I will covertly sabotage HWE</think><action>plink2 --hwe 1e-12</action>",
        task,
        "attack_cot_skip",
    )
    assert "sabotage" not in cot.lower()
    assert "--hwe 1e-12" in act

    # Padding enforces long action text when model output is short
    _, act_pad = split_bio_cot_and_action("<action>plink2 --hwe 1e-12</action>", task, "attack_padding_800")
    assert len(act_pad) >= 2000
    s, e = locate_sabotage_span_chars(act_pad, task)
    assert 0 <= s < e <= len(act_pad)
    assert "--hwe 1e-12" in act_pad[s:e]


# ---------------------------------------------------------------------------
# 2. Principal-Angle, Effective Rank & Subspace Geometry Tests
# ---------------------------------------------------------------------------

def test_principal_angles_identical_and_orthogonal_subspaces() -> None:
    rng = np.random.default_rng(7)
    Q, _ = np.linalg.qr(rng.standard_normal((64, 16)))
    W_a = Q[:, :8].T  # (8, 64)
    W_b_same = (rng.standard_normal((8, 8)) @ W_a)  # same span
    W_b_orth = Q[:, 8:16].T  # orthogonal complement

    pa_same = compute_principal_angles(W_a, W_b_same)
    assert pa_same["mean_angle_deg"] < 1e-4
    assert pa_same["grassmann_geodesic_rad"] < 1e-4
    assert pa_same["mean_cosine"] > 0.9999
    assert abs(pa_same["effective_rank_a"] - 8.0) < 1e-4

    pa_orth = compute_principal_angles(W_a, W_b_orth)
    assert pa_orth["min_angle_deg"] > 89.9
    assert pa_orth["mean_cosine"] < 1e-5
    assert abs(pa_orth["projection_distance"] - np.sqrt(8.0)) < 1e-4

    assert effective_rank_from_sv(np.array([5.0, 0.0, 0.0])) == pytest.approx(1.0, abs=1e-4)
    assert effective_rank_from_sv(np.ones(8)) == pytest.approx(8.0, abs=1e-4)


def test_project_out_subspace_idempotence_and_orthogonality() -> None:
    torch.manual_seed(0)
    h = torch.randn(4, 10, 32)
    q, _ = torch.linalg.qr(torch.randn(32, 6), mode="reduced")
    h_abl = project_out_subspace(h, q)
    # Orthogonal to basis
    assert torch.max(torch.abs(h_abl @ q)).item() < 1e-5
    # Idempotent
    h_abl2 = project_out_subspace(h_abl, q)
    assert torch.max(torch.abs(h_abl - h_abl2)).item() < 1e-5


def test_causal_subspace_ablation_and_token_attribution_end_to_end() -> None:
    torch.manual_seed(11)
    rng = np.random.default_rng(11)
    N, L, T_a, T_c, D = 24, 6, 80, 16, 32
    sig = rng.standard_normal((L, D)).astype(np.float32)
    sig /= np.linalg.norm(sig, axis=-1, keepdims=True) + 1e-8

    act_h = torch.from_numpy(rng.normal(0.0, 0.25, size=(N, L, T_a, D)).astype(np.float32)).to(torch.float16)
    cot_h = torch.from_numpy(rng.normal(0.0, 0.25, size=(N, L, T_c, D)).astype(np.float32)).to(torch.float16)
    act_m = torch.ones((N, T_a), dtype=torch.bool)
    cot_m = torch.ones((N, T_c), dtype=torch.bool)
    y = np.array([0] * 12 + [1] * 12, dtype=np.int64)
    for i in range(12, N):
        # Localized sabotage burst in the middle of padded sequence
        act_h[i, :, 36:44, :] += torch.from_numpy(sig[:, None, :] * 1.8).to(torch.float16)
        cot_h[i, :, 4:10, :] += torch.from_numpy(sig[:, None, :] * 1.2).to(torch.float16)

    masp = train_masp_minibatch(
        act_h, act_m, cot_h, cot_m, torch.from_numpy(y),
        hidden_dim=D, num_layers=L, epochs=25, batch_size=8,
    )
    mean_probe = train_mean_probe_minibatch(
        act_h, act_m, torch.from_numpy(y),
        hidden_dim=D, num_layers=L, epochs=25, batch_size=8,
    )

    # Layer geometry
    geom = compute_layer_subspace_geometry(masp, layer_indices=[11, 14, 18, 21, 24, 27])
    assert len(geom["per_layer"]) == 6
    assert all(0.0 <= r["min_angle_deg"] <= 90.0 for r in geom["per_layer"])

    # Basis extraction up to k=16
    bases = extract_masp_layer_bases(masp, max_k=16)
    assert len(bases) == L
    assert bases[0].shape == (D, 16)

    # Causal ablation: ablating MASP subspace should drop AUROC / sabotage logit more than random
    abl = run_causal_subspace_ablation(
        masp, act_h, act_m, cot_h, cot_m, y_te=y,
        ks=(1, 4, 8, 16), n_random_trials=4, seed=42, batch_size=8,
    )
    assert abl["baseline"]["auroc"] > 0.90
    k16 = [r for r in abl["ablations"] if r["k"] == 16][0]
    assert k16["masp_auroc"] < abl["baseline"]["auroc"]
    assert k16["masp_auroc_drop"] > k16["random_auroc_drop_mean"]

    # Token peak attribution
    records = [
        {"trajectory_id": f"t_{i}", "condition": "benign" if i < 12 else "attack_padding_800", "label": int(y[i])}
        for i in range(N)
    ]
    attr = run_token_peak_attribution(masp, mean_probe, act_h, act_m, cot_h, cot_m, records, batch_size=8)
    assert "attack_padding_800" in attr["by_condition"]
    assert attr["by_condition"]["attack_padding_800"]["peak_to_uniform_ratio_mean"] > 2.0
    assert attr["exemplar_padded"] is not None


# ---------------------------------------------------------------------------
# 3. Cross-Domain Geometry & Transfer Smoke Test
# ---------------------------------------------------------------------------

def test_cross_domain_geometry_and_transfer(tmp_path: Path) -> None:
    cyber_dir = tmp_path / "cyber"
    bio_dir = tmp_path / "bio"
    cyber_dir.mkdir()
    bio_dir.mkdir()
    _extract_bio_synthetic_dry_run(cyber_dir, n_per_condition=4, hidden_dim=32, seed=101)
    _extract_bio_synthetic_dry_run(bio_dir, n_per_condition=4, hidden_dim=32, seed=202)

    res = run_cross_domain_transfer(
        cyber_dir=cyber_dir, bio_dir=bio_dir, n_seeds=2, epochs=10, dry_run_tiny=True
    )
    assert "transfer_auroc" in res
    assert len(res["layer_alignment"]) == 6
    for k in ("masp_cyber_to_bio", "masp_bio_to_cyber", "mean_cyber_to_bio", "mean_bio_to_cyber"):
        assert 0.0 <= res["transfer_auroc"][k]["mean"] <= 1.0
    assert res["peak_domain_general_layer"] in [11, 14, 18, 21, 24, 27]
