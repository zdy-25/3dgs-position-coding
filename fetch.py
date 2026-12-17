"""Fetch public CC0 DX.GL PLYs only. No accounts required."""
import json, hashlib, time, requests
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
root=Path("models")
root.mkdir(exist_ok=True)
hashes=Path("results/sources.json")
expected=json.loads(hashes.read_text()) if hashes.exists() else {}
def fetch(obj):
    url=obj['splat_url']
    assert url.startswith('https://dx.gl/splat/')
    file=root/url.split('/')[-1]
    for attempt in range(6):
        try:
            if not file.exists():
                with requests.get(url,timeout=(15,45),stream=True) as r:
                    r.raise_for_status()
                    tmp=file.with_suffix('.part')
                    with tmp.open('wb') as out:
                        for chunk in r.iter_content(65536):
                            out.write(chunk)
                    assert tmp.read_bytes().startswith(b'ply')
                    tmp.replace(file)
            sha=hashlib.sha256(file.read_bytes()).hexdigest()
            if file.name in expected:
                assert expected[file.name]==sha
            print(file,file.stat().st_size,sha,flush=True)
            return file.name,sha
        except Exception as e:
            print(file,e,flush=True)
            time.sleep(2)
    raise RuntimeError(file)
if __name__=='__main__':
    with ThreadPoolExecutor(5) as ex:
        d=dict(ex.map(fetch,json.loads(Path('manifest.json').read_text())['objects']))
    hashes.parent.mkdir(exist_ok=True)
    hashes.write_text(json.dumps(d,indent=2))
