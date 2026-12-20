import sqlite3
from contextlib import closing

import pytest
import torch

from opendeaf_motion.cache_embeddings import CaptionEncoder, EmbeddingCache, build_embedding_cache
from opendeaf_motion.dataset import OD3MShardDataset, _captions, collate_od3m_batch
from test_phase1c_data_pipeline import _tar


@pytest.mark.parametrize("prefix", [False, True])
def test_both_captions_use_matching_embeddings_for_one_motion(tmp_path, monkeypatch, prefix):
    rows = [dict(text_yue="  佢走咗  ", text_zh_hant="他走了", register_tag="continuous_sentence"),
            dict(text_zh_hant="他走了", sign_language="tsl"), dict(text_en="gone", sign_language="asl"),
            dict(text_zh_hans="走了", sign_language="csl"), dict(text_yue="相同", text_zh_hant="相同"),
            dict(text_yue="遲啲", text_zh_hant="稍後", split="val")]
    path = _tar(tmp_path / "data.tar", rows)
    cache = tmp_path / "phase2.sqlite"
    meta = build_embedding_cache(path, cache, backend="hashed_test", cond_dim=8, include_language_prefix=prefix,
                                 caption_sampling="random_dual", batch_size=1)
    assert meta["schema_version"] == 3 and meta["count"] == 6
    with closing(sqlite3.connect(cache)) as db:
        assert db.execute("SELECT count(*) FROM clips").fetchone()[0] == (9 if prefix else 8)
        db.execute("VACUUM")
    train = OD3MShardDataset(path, split="train", embedding_cache_path=cache)
    record = train.records[0]
    assert (record.sign_language, record.register_tag, record.source_broadcast_id) == ("hksl", "continuous_sentence", "episode")
    assert record.all_captions == {"text_yue": "佢走咗", "text_zh_hant": "他走了"}
    encoder = CaptionEncoder("", "hashed_test", max_text_len=64, cond_dim=8, dtype="bfloat16", device="cpu")
    samples = []
    for i, (field, text) in enumerate(record.all_captions.items()):
        monkeypatch.setattr(torch, "randint", lambda *args: torch.tensor(i))
        sample = train[0]
        prompt = f"[SL:hksl] [REG:{field[5:]}] {text}" if prefix else f"[LANG=hksl] {text}"
        assert (sample["clip_id"], sample["text"], sample["conditioning_prompt"]) == ("clip-0", text, prompt)
        assert torch.equal(sample["cond_tokens"], encoder.encode([prompt])[0][0])
        samples.append(sample)
    assert torch.equal(samples[0]["rot6d"], samples[1]["rot6d"])
    assert collate_od3m_batch(samples)["all_captions"] == [record.all_captions] * 2
    assert OD3MShardDataset(path, split="val", embedding_cache_path=cache)[0]["text"] == "遲啲"
    assert OD3MShardDataset(path, split="train", embedding_cache_path=cache, caption_sampling="priority")[0]["text"] == "佢走咗"
    if prefix:
        assert train[1]["conditioning_prompt"] == "[SL:tsl] [REG:zh_hant] 他走了"
        assert train[2]["conditioning_prompt"] == "[SL:asl] [REG:en] gone"
        assert train[3]["conditioning_prompt"] == "[SL:csl] [REG:zh_hans] 走了"
        assert not torch.equal(train[1]["cond_tokens"], samples[1]["cond_tokens"])
    reader = EmbeddingCache(cache)
    assert torch.equal(reader.get("clip-0")["cond_tokens"], samples[0]["cond_tokens"])
    with pytest.raises(ValueError, match="Caption changed"):
        reader.get("clip-0", prompt="stale caption")
    reader.close()


def test_default_cache_and_signed_caption_policy(tmp_path):
    fields = dict(text_en=" signed ", text_zh_hans="unsigned", caption="unsigned", provenance_digest_sha256="x")
    assert _captions(fields) == {"text_en": "signed"}
    assert _captions({**fields, "caption_valid": False}) == {}
    path = _tar(tmp_path / "legacy.tar", [{"text_yue": "早晨", "text_zh_hant": "早安"}])
    cache = tmp_path / "legacy.sqlite"
    meta = build_embedding_cache(path, cache, backend="hashed_test", cond_dim=8)
    assert meta["schema_version"] == 2 and "caption_sampling" not in meta
    with closing(sqlite3.connect(cache)) as db:
        assert db.execute("SELECT id,prompt FROM clips").fetchall() == [("clip-0", "[LANG=hksl] 早晨")]
    with pytest.raises(ValueError, match="cache"):
        OD3MShardDataset(path, split="train", embedding_cache_path=cache, caption_sampling="random_dual")
    with pytest.raises(ValueError, match="caption_sampling"):
        OD3MShardDataset(path, caption_sampling="both")
    assert OD3MShardDataset(path, caption_mode="language_prefix")[0]["conditioning_prompt"] == "[SL:hksl] [REG:yue] 早晨"
