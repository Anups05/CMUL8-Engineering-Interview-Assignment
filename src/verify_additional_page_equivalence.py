"""Compare fresh development OCR and extraction with frozen predictions."""
import json
from pathlib import Path
from PIL import Image
from additional_page_extractor import (
    AdditionalPageExtractor, verify_original_experiment, sha256_file, canonical_json, ROOT,
)


def main():
    paths = {
        'baseline': ROOT / 'artifacts/predictions/baseline/development/baseline_dev_v1/predictions.json',
        'improved': ROOT / 'artifacts/predictions/improved/development/field_policy_integrated_dev_v1/predictions.json',
    }
    hashes = {method: sha256_file(path) for method, path in paths.items()}
    expected = {method: {r['document_id']: r for r in json.loads(path.read_text(encoding='utf-8-sig'))} for method, path in paths.items()}
    extractor = AdditionalPageExtractor()
    original_ids = set(extractor.improved.development_ids)
    mismatches = []
    checks = 0
    for doc in ('ffcy0002', 'fflb0108', 'fklk0189', 'qzmg0129'):
        assert doc in extractor.guard.development_ids
        with Image.open(ROOT / 'data/images' / doc / 'page_001.png') as original:
            with original.convert('RGB') as image:
                width, height = image.size
                page = dict(document_id=doc, dataset_split='development', page_number=1, image_width=width, image_height=height)
                results = {source: extractor.recognize_page(image, page, source) for source in ('control', 'sparse_text')}
        actual = extractor.extract_local_fields(results, page)
        for method in paths:
            wanted = expected[method][doc]['fields']
            ok = canonical_json(actual[method]) == canonical_json(wanted)
            checks += 1
            print(doc, method, 'PASS' if ok else 'MISMATCH', 'fields:', len(actual[method]))
            if not ok:
                mismatches.append((doc, method))
                print('Expected:', json.dumps(wanted, indent=2))
                print('Actual:', json.dumps(actual[method], indent=2))
        assert set(extractor.improved.development_ids) == original_ids
    assert all(sha256_file(path) == hashes[method] for method, path in paths.items())
    verify_original_experiment()
    print('Comparisons:', checks, 'Passed:', checks-len(mismatches))
    print('Original experiment integrity: PASSED')
    assert not mismatches, mismatches
    print('FIRST-PAGE EQUIVALENCE: PASSED')


if __name__ == '__main__':
    main()
