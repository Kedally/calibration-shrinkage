"""Download public inputs; never include them in the source repository."""
from project_config import *
import argparse
import json
import shutil
import urllib.request

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skip-model", action="store_true")
    parser.add_argument("--alpaca-revision", default="12567ca")
    args = parser.parse_args()
    from huggingface_hub import hf_hub_download
    from datasets import load_dataset
    from transformers import AutoTokenizer, AutoModelForCausalLM
    if not args.skip_model:
        AutoTokenizer.from_pretrained(MODEL_ID, revision=MODEL_REVISION, local_files_only=OFFLINE)
        AutoModelForCausalLM.from_pretrained(MODEL_ID, revision=MODEL_REVISION, local_files_only=OFFLINE)
    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", revision=WIKITEXT_REVISION)
    if not ALPACA_PATH.exists():
        cached = hf_hub_download("yahma/alpaca-cleaned", "alpaca_data_cleaned.json",
                                 repo_type="dataset", revision=args.alpaca_revision,
                                 local_files_only=OFFLINE)
        ALPACA_PATH.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(cached, ALPACA_PATH)
    records = json.loads(ALPACA_PATH.read_text(encoding="utf-8"))
    if len(records) != 51760:
        raise ValueError("Expected 51,760 cleaned Alpaca rows; check the data version.")
    if not all(all(k in r for k in ("instruction", "input", "output")) for r in records):
        raise ValueError("Alpaca JSON schema mismatch")
    if not PTB_PATH.exists():
        if OFFLINE:
            raise FileNotFoundError("PTB missing; prepare online or pass --ptb-path.")
        raw = urllib.request.urlopen("https://raw.githubusercontent.com/tomsercu/lstm/master/data/ptb.test.txt", timeout=90).read()
        if len(raw) < 100000 or b"no it was" not in raw[:100]:
            raise ValueError("Unexpected PTB response")
        PTB_PATH.parent.mkdir(parents=True, exist_ok=True)
        temp = PTB_PATH.with_suffix(".tmp")
        temp.write_bytes(raw)
        temp.replace(PTB_PATH)
    (DATA_DIR).mkdir(parents=True, exist_ok=True)
    (DATA_DIR / "sources.json").write_text(json.dumps({
        "model_revision": MODEL_REVISION, "wikitext_revision": WIKITEXT_REVISION,
        "wikitext_fingerprints": {k:v._fingerprint for k,v in ds.items()},
        "alpaca_revision": args.alpaca_revision, "alpaca_rows": len(records),
        "ptb_source": "tomsercu/lstm/data/ptb.test.txt",
        "note": "Existing supplied input files are not overwritten. Versions record requested sources, not proof of identical historical contents."
    }, indent=2), encoding="utf-8")
    print("Prepared inputs:", ALPACA_PATH, PTB_PATH)

if __name__ == "__main__":
    main()
