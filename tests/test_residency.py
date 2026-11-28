import hashlib
import json
import struct

import pytest

from tools.engaging.residency import headers, hash_tensor


def shard(path, payload):
    header = json.dumps(
        {
            "model.embed_tokens.weight": {
                "dtype": "BF16",
                "shape": [2, 2],
                "data_offsets": [0, 8],
            }
        }
    ).encode()
    path.write_bytes(struct.pack("<Q", len(header)) + header + payload)


def test_vocab_hash_uses_only_tensor_payload(tmp_path):
    payload = b"12345678"
    shard(tmp_path / "a.safetensors", payload)
    value = hash_tensor(headers(tmp_path)["model.embed_tokens.weight"])
    assert value == dict(
        sha256=hashlib.sha256(payload).hexdigest(), size=8, dtype="BF16", shape=[2, 2]
    )
    shard(tmp_path / "b.safetensors", payload)
    with pytest.raises(ValueError, match="Duplicate"):
        headers(tmp_path)


def test_truncated_vocab_tensor_fails(tmp_path):
    shard(tmp_path / "a.safetensors", b"1234")
    with pytest.raises(ValueError, match="offsets"):
        headers(tmp_path)
