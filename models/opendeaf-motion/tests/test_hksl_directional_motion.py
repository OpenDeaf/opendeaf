"""Kinematic and timing regressions for window-aligned directional controls."""
from dataclasses import replace

import pytest
import torch

from opendeaf_motion.discourse_grammar import ClauseSpatialDirective
from opendeaf_motion.inference import apply_hksl_discourse_spatial_overlay
from opendeaf_motion.lexicon_bank import AnchorSpan
from opendeaf_motion.rig import BONE_INDEX, fk_positions, matrix_to_rot6d, so3_exp


HELP = AnchorSpan("幫", "幫", "help", "fixture", 6, 27)
OUTWARD = ClauseSpatialDirective(0, actor_locus="SIGNER", recipient_locus="ADDRESSEE", directional_verb="幫")
INWARD = replace(OUTWARD, actor_locus="ADDRESSEE", recipient_locus="SIGNER")


def citation_pose():
    mats = torch.eye(3).expand(34, 55, 3, 3).clone()
    # A forward-facing model with both wrists in front of its chest (+Z).
    mats[:, BONE_INDEX["leftUpperArm"]] = so3_exp(torch.tensor([0., -0.8, 0.]))
    mats[:, BONE_INDEX["rightUpperArm"]] = so3_exp(torch.tensor([0., 0.8, 0.]))
    return matrix_to_rot6d(mats)


def test_reversing_roles_changes_depth_only_on_verb_and_preserves_local_handshape():
    pose = citation_pose()
    result = []
    for spatial in (OUTWARD, INWARD):
        full = apply_hksl_discourse_spatial_overlay(
            pose, spatial, local_start=0, clause_length=len(pose), anchor_spans=[HELP])
        chunks = [apply_hksl_discourse_spatial_overlay(
            pose[i:i + 5], spatial, local_start=i, clause_length=len(pose), anchor_spans=[HELP])
            for i in range(0, len(pose), 5)]
        torch.testing.assert_close(torch.cat(chunks), full)
        assert torch.equal(full[:HELP.start_frame + 1], pose[:HELP.start_frame + 1])
        assert torch.equal(full[HELP.end_frame - 1:], pose[HELP.end_frame - 1:])
        assert torch.equal(full[:, 6:], pose[:, 6:])
        wrists = fk_positions(torch.zeros(len(pose), 3), full)[:, [9, 13], 2]
        result.append(wrists[21] - wrists[11])
    assert (result[0] > 0.005).all()
    assert (result[1] < -0.005).all()
    torch.testing.assert_close(result[0], -result[1], atol=1e-5, rtol=1e-4)


@pytest.mark.parametrize(("spatial", "spans"), [
    (OUTWARD, ()),
    (OUTWARD, (replace(HELP, surface="你", matched_key="你"),)),
    (OUTWARD, (replace(HELP, clip_id=""),)),
    (OUTWARD, (HELP, replace(HELP, start_frame=28, end_frame=33))),
    (OUTWARD, (replace(HELP, end_frame=8),)),
    (replace(OUTWARD, actor_locus="NONE"), (HELP,)),
    (replace(OUTWARD, recipient_locus="SIGNER"), (HELP,)),
    (replace(OUTWARD, directional_verb=""), (HELP,)),
])
def test_no_direction_without_resolved_roles_and_one_timed_verb(spatial, spans):
    pose = citation_pose()
    assert apply_hksl_discourse_spatial_overlay(
        pose, spatial, local_start=0, clause_length=len(pose), anchor_spans=spans) is pose


def test_compiler_carries_roles_to_the_scheduled_verb_only():
    from test_formal_proofs import _make_synthetic_bank

    bank = _make_synthetic_bank(["我", "幫", "你"], frames=24)
    deltas = []
    for text in ("我幫你", "你幫我"):
        sched = bank.plan_utterance_anchors(text)
        win, = sched.windows
        verb, = [span for span in win.spans if span.surface == "幫"]
        pose = citation_pose()[:1].expand(win.total_frames, -1, -1).clone()
        out = apply_hksl_discourse_spatial_overlay(
            pose, win.spatial, local_start=0, clause_length=len(pose), anchor_spans=win.spans)
        changed = torch.any((out - pose).abs() > 1e-7, dim=(1, 2))
        assert not changed[:verb.start_frame].any()
        assert changed[verb.start_frame:verb.end_frame].any()
        assert not changed[verb.end_frame:].any()
        wrists = fk_positions(torch.zeros(len(pose), 3), out)[:, BONE_INDEX["leftHand"], 2]
        mid = (verb.start_frame + verb.end_frame) // 2
        deltas.append(wrists[mid:verb.end_frame].mean() - wrists[verb.start_frame:mid].mean())
    assert deltas[0] > 0 > deltas[1]
