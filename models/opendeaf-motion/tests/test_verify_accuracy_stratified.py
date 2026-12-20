from collections import Counter, deque
from types import SimpleNamespace

import pytest
import torch

from opendeaf_motion import verify_accuracy as verify
from opendeaf_motion.cache_embeddings import build_embedding_cache
from opendeaf_motion.dataset import OD3MShardDataset
from test_phase1c_data_pipeline import _checkpoints, _tar


def test_source_and_broadcast_round_robin_for_block_sorted_shards():
    records = [SimpleNamespace(meta=dict(source_dataset=src, source_broadcast_id=str(day)))
               for src in ("LC-HKSLT", "ASL-Citizen", "How2Sign") for day in range(4) for _ in range(35)]
    chosen = verify._stratified_indices(records, 96)
    coverage = Counter((records[i].meta["source_dataset"], records[i].meta["source_broadcast_id"]) for i in chosen)
    assert len(set(chosen)) == len(chosen) == 96
    assert len(coverage) == 12 and set(coverage.values()) == {8}
    assert chosen == verify._stratified_indices(records, 96)


def test_sparse_groups_exhaust_and_missing_broadcast_uses_signer():
    records = [SimpleNamespace(meta=dict(source_dataset="HK", source_broadcast_id=bid, signer_id=sid))
               for bid, sid in [(None, "a"), ("unknown_source::HK", "a"), ("", "b"), ("b", "b"), ("b", "a")]]
    # The signer named b and the broadcast named b are distinct groups.
    chosen = verify._stratified_indices(records, 3)
    assert set(chosen) == {0, 2, 3}
    assert sorted(verify._stratified_indices(records, 50)) == list(range(5))


def test_pre_sidecar_signer_keyed_captures_are_eligible(tmp_path):
    path = _tar(tmp_path / "legacy.tar", [dict(source_broadcast_id=None, signer_id=s) for s in ("z", "z", "a")])
    ds = OD3MShardDataset(path)
    assert verify._stratified_indices(ds.records, 2) == [2, 0]
    assert ds[2]["source_broadcast_id"] is None


@pytest.mark.parametrize(("tag", "label", "frames", "isolated"), [
    ("isolated_lexicon", "look after", 150, True), ("isolated_deaf_signer", "ice cream", 130, True),
    ("formal_broadcast_interpreter", "go", 20, False), ("continuous_sentence", "go", 20, False),
    (None, "hello", 90, True), (None, "hello", 91, False), (None, "佢聽日走", 45, False),
    (None, "a new day", 15, False),
])
def test_register_uses_full_clip_and_producer_tag(tag, label, frames, isolated):
    result = verify._register(dict(register_tag=tag, text=label, full_clip_frames=frames, crop_end=5))
    assert result == ("isolated_lexicon" if isolated else "continuous_sentence")


def test_restricted_gallery_is_reranked_and_2d_does_not_inflate_chance(tmp_path, monkeypatch):
    rows = [dict(source_dataset=src, source_broadcast_id=f"day{i % 2}", signer_id=f"person{i}",
                 split="val", text_en="hello", register_tag="isolated_lexicon" if i % 2 else "continuous_sentence")
            for src in ("HK", "TW") for i in range(6)]
    rows += [dict(source_dataset=src, source_broadcast_id="unknown", signer_id="lchkslt_unknown_signer",
                  split="val", has_3d=False, text_en="longer phrase") for src in ("HK", "mono")]
    path = _tar(tmp_path / "audit.tar", rows)
    cache = tmp_path / "cache.sqlite"
    build_embedding_cache(path, cache, backend="hashed_test", cond_dim=8)
    vae, cfm = _checkpoints(tmp_path)
    vectors = deque()
    basis = torch.eye(7)
    order = verify._stratified_indices([SimpleNamespace(meta=r) for r in rows], len(rows))
    for i in order:
        if rows[i].get("has_3d") is False:
            continue
        target = basis[i % 6]
        query = torch.nn.functional.normalize(target + 4 * basis[-1], dim=0)
        if rows[i]["source_dataset"] == "TW":
            target = query
        vectors.extend([target, query, query])
    monkeypatch.setattr(verify, "_embedding", lambda *args: vectors.popleft())
    report = verify.verify_checkpoint_accuracy(path, vae_dir=vae, cfm_dir=cfm, embedding_cache_path=cache,
                                             device="cpu", max_clips=20, num_steps=1, solver="euler")
    assert not vectors and report["gallery_size"] == 12 and report["num_evaluated"] == 14
    hk = report["by_source"]["HK"]
    assert hk["count"] == 7 and hk["by_register"]["isolated_lexicon"]["count"] == 3
    assert report["by_register"]["continuous_sentence"]["count"] == 8
    for d in ("oracle_duration", "predicted_duration"):
        arm = hk[d]
        assert (arm["retrieval_r1"], arm["retrieval_r5"], arm["median_rank"]) == (0, 0, 7)
        assert (arm["within_source_r1"], arm["within_source_r5"], arm["within_source_median_rank"]) == (1, 1, 1)
        assert arm["within_source_chance_r5"] == pytest.approx(5 / 6)
        assert arm["within_source_lift_r5"] == pytest.approx(6 / 5)
        assert (arm["within_source_gallery_size"], arm["unique_broadcasts"], arm["unique_signers"]) == (6, 2, 6)
        empty = report["by_source"]["mono"][d]
        assert empty["within_source_gallery_size"] == 0
        assert all(empty[k] is None for k in ("within_source_r1", "within_source_r5", "within_source_median_rank",
                                              "within_source_chance_r5", "within_source_lift_r5"))
