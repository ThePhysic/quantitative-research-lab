import json

import pytest

from qlab.registry import compare_one, digest, equivalent, local, validate, verify


def test_manifest_detects_missing_and_modified_science_inputs(tmp_path):
    config = tmp_path/"protocol.md"
    paper = tmp_path/"paper.md"
    config.write_bytes(b"frozen\r\n")
    paper.write_text("report", encoding="utf-8")
    inputs = {"protocol.md":digest(config), "paper.md":digest(paper)}
    spec = {"inputs":["protocol.md"], "registration":{"path":"protocol.md","commit":"b"*40},
            "commands":[["qlab.mean","--output","{out}"]], "trials":"paper.md",
            "outputs":[{"reference":"paper.md","generated":"paper.md","compare":"text"}]}
    manifest = {"schema":"qlab.experiments/v1","experiments":{"example":spec},"sha256":inputs}
    validate(manifest)
    config.write_bytes(b"frozen\n")
    assert verify(manifest,["example"],tmp_path) == 2
    config.write_bytes(b"changed\n")
    with pytest.raises(ValueError,match="protocol.md"):
        verify(manifest,["example"],tmp_path)
    config.unlink()
    with pytest.raises(ValueError,match="protocol.md"):
        verify(manifest,["example"],tmp_path)


def test_numerical_output_comparison_detects_changed_results_and_schema(tmp_path):
    reference = tmp_path/"reference.json"
    new = tmp_path/"output.json"
    reference.write_text(json.dumps({"score":0.5,"interval":[-.1,.15]}))
    new.write_text(json.dumps({"score":.50000000001,"interval":[-.1,.15]}))
    assert compare_one(reference,new,"json") == "json"
    new.write_text(json.dumps({"score":.6,"interval":[-.1,.15]}))
    with pytest.raises(ValueError,match="score"):
        compare_one(reference,new,"json")
    with pytest.raises(ValueError):
        equivalent({"answer":True},{"answer":1})
    with pytest.raises(ValueError):
        equivalent({"score":1},{"score":1,"invented":2})


def test_relative_paths_cannot_escape_registered_checkout(tmp_path):
    with pytest.raises(ValueError,match="escapes"):
        local(tmp_path,"../outside")
    with pytest.raises(ValueError,match="escapes"):
        local(tmp_path,tmp_path.parent/"outside")

def test_released_registry_covers_five_workflows_and_validates_inputs_and_outputs():
    from qlab.registry import REGISTRY

    manifest = validate(json.loads(REGISTRY.read_text(encoding="utf-8")))
    studies = set(manifest["experiments"])
    assert studies == {"mean-reversion","microstructure","risk","p1-reference","optimization"}
    assert verify(manifest, studies) == len(manifest["sha256"])

