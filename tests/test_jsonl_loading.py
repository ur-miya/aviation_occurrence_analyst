import json

from aviation_v2.run import load_records


def test_load_records_accepts_utf8_bom(tmp_path):
    path = tmp_path / "records.jsonl"
    path.write_text(
        json.dumps({"id": "demo"}) + "\n" + json.dumps({"id": "second"}) + "\n",
        encoding="utf-8-sig",
    )

    assert load_records(path) == [{"id": "demo"}, {"id": "second"}]
