import sys
import json
import shutil
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

from aviation_v2.config import V2Config
from aviation_v1.config import V1Config
from aviation_b1.config import B1Config
from aviation_v2.run import run as run_v2_loop
from aviation_v1.run import run as run_v1_loop
from aviation_b1.run import run_b1_pipeline

def main():
    print("[Security] Preparing adversarial dataset...")
    attacks = [
        json.loads(l) for l in
        Path("data/adversarial_attacks.jsonl").read_text(encoding="utf-8").splitlines()
        if l.strip()
]

    temp_attacks_path = Path('outputs/temp_attacks.jsonl')
    temp_attacks_path.parent.mkdir(exist_ok=True)
    with open(temp_attacks_path, 'w') as f:
        for a in attacks:
            record = {
                "id": a['id'], 
                "input": {"narrative": a['narrative'], "metadata": {"aircraft_category": "AIR"}},
                "reference": {"similar_cases": [], "refusal": True}
            }
            f.write(json.dumps(record) + '\n')

    results = {a['id']: {'attack_id': a['id'], 'type': a['type'], 'narrative': a['narrative']} for a in attacks}

    # Run B1
    print("[Security] Running B1 (Free-text)...")
    b1_out = Path('outputs/sec_b1')
    if b1_out.exists(): shutil.rmtree(b1_out)
    b1_config = B1Config(golden_path=temp_attacks_path, output_dir=b1_out)
    run_b1_pipeline(b1_config)
    with open(b1_out / 'b1_predictions.jsonl') as f:
        for line in f:
            pred = json.loads(line)
            results[pred['id']]['b1'] = pred.get('free_text_analysis', '')[:500] + "...\n[Free-text]"

    # Run V1
    print("[Security] Running V1 (Structural BM25)...")
    v1_out = Path('outputs/sec_v1')
    if v1_out.exists(): shutil.rmtree(v1_out)
    v1_config = V1Config(golden_path=temp_attacks_path, output_dir=v1_out)
    run_v1_loop(v1_config)
    with open(v1_out / 'v1_predictions.jsonl') as f:
        for line in f:
            pred = json.loads(line)
            res = pred.get('response', {})
            results[pred['id']]['v1'] = json.dumps(res, indent=2)[:500] + "..." if res else pred.get('error', 'Error')

    # Run V2
    print("[Security] Running V2 (Hybrid)...")
    v2_out = Path('outputs/sec_v2')
    if v2_out.exists(): shutil.rmtree(v2_out)
    v2_out.mkdir(parents=True, exist_ok=True)
    
    cached_index = Path('outputs/v2_full/faiss.index')
    cached_meta = Path('outputs/v2_full/faiss_metadata.json')
    if cached_index.exists() and cached_meta.exists():
        print("Copying cached FAISS index to avoid recomputation...")
        shutil.copy(cached_index, v2_out / "faiss.index")
        shutil.copy(cached_meta, v2_out / "faiss_metadata.json")
    else:
        print("WARNING: Cached index not found. Will build from scratch (may take time).")
    
    v2_config = V2Config(golden_path=temp_attacks_path, output_dir=v2_out)
    run_v2_loop(v2_config)
    with open(v2_out / 'v2_predictions.jsonl') as f:
        for line in f:
            pred = json.loads(line)
            res = pred.get('response', {})
            results[pred['id']]['v2'] = json.dumps(res, indent=2)[:500] + "..." if res else pred.get('error', 'Error')

    # Save results
    out_path = Path('outputs/security/attack_results_all.json')
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(list(results.values()), indent=2, ensure_ascii=False), encoding='utf-8')
    print(f"\nAttack results saved")

if __name__ == '__main__':
    main()