"""Install compatible wheels locally when the host pip temp directory fails."""
from pathlib import Path
import importlib.metadata as metadata
import io
import json
import sys
import urllib.request
import zipfile
from pip._vendor.packaging.requirements import Requirement
from pip._vendor.packaging.tags import sys_tags
from pip._vendor.packaging.utils import parse_wheel_filename

ROOT = Path(__file__).resolve().parent
TARGET = ROOT / 'vendor'
TARGET.mkdir(exist_ok=True)
sys.path.insert(0, str(TARGET))
TAGS = set(sys_tags())
opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
visited = set()


def install(spec):
    requirement = Requirement(spec)
    if requirement.marker and not requirement.marker.evaluate({'extra': ''}):
        return
    name = requirement.name
    if name.lower() in visited:
        return
    try:
        if metadata.version(name) in requirement.specifier:
            return
    except metadata.PackageNotFoundError:
        pass
    with opener.open(f'https://pypi.org/pypi/{name}/json', timeout=60) as response:
        package = json.load(response)
    candidates = []
    for version, files in package['releases'].items():
        for file in files:
            if file['yanked'] or not file['filename'].endswith('.whl'):
                continue
            _, parsed_version, _, tags = parse_wheel_filename(file['filename'])
            if parsed_version.is_prerelease or parsed_version not in requirement.specifier:
                continue
            if tags & TAGS:
                candidates.append((parsed_version, file))
    if not candidates:
        raise RuntimeError(f'No compatible wheel for {spec}')
    version, file = max(candidates, key=lambda item: item[0])
    print(f'Installing {name} {version}', flush=True)
    with opener.open(file['url'], timeout=180) as response:
        archive = zipfile.ZipFile(io.BytesIO(response.read()))
    archive.extractall(TARGET)
    visited.add(name.lower())
    metadata_file = next(n for n in archive.namelist() if n.endswith('.dist-info/METADATA'))
    from email.parser import Parser
    info = Parser().parsestr(archive.read(metadata_file).decode())
    for dependency in info.get_all('Requires-Dist', []):
        install(dependency)


if __name__ == '__main__':
    for package in ['mne', 'streamlit', 'plotly', 'torch']:
        install(package)
    print('Project libraries ready.', flush=True)
