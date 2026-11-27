"""Download a fixed, small real-data subset from PhysioNet."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import hashlib
import json
import urllib.request

ROOT = Path(__file__).resolve().parent
BASE = 'https://physionet.org/files/chbmit/1.0.0/'
RECORDINGS = {
    'chb01': ['chb01_03.edf', 'chb01_04.edf', 'chb01_15.edf'],
    'chb03': ['chb03_01.edf', 'chb03_02.edf'],
}


def download(relative):
    target = ROOT / 'data' / relative
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists() and target.stat().st_size > 0:
        return target
    temporary = target.with_suffix(target.suffix + '.part')
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    for attempt in range(3):
        try:
            with opener.open(BASE + relative, timeout=120) as response, temporary.open('wb') as output:
                while chunk := response.read(1024 * 1024):
                    output.write(chunk)
            temporary.replace(target)
            print(f'Downloaded {relative} ({target.stat().st_size:,} bytes)', flush=True)
            return target
        except Exception:
            if attempt == 2:
                raise


def main():
    files = [f'{patient}/{patient}-summary.txt' for patient in RECORDINGS]
    files += [f'{patient}/{name}' for patient, names in RECORDINGS.items() for name in names]
    with ThreadPoolExecutor(max_workers=3) as executor:
        paths = list(executor.map(download, files))
    manifest = [dict(file=str(p.relative_to(ROOT)), bytes=p.stat().st_size,
                     sha256=hashlib.sha256(p.read_bytes()).hexdigest(),
                     source=BASE + p.relative_to(ROOT / 'data').as_posix()) for p in paths]
    (ROOT / 'data' / 'manifest.json').write_text(json.dumps(manifest, indent=2))
    print('Real EEG download complete.', flush=True)


if __name__ == '__main__':
    main()
