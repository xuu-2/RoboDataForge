"""Fetch versioned official LeRobot sources without replacing an installed package."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import tarfile
import tempfile
import urllib.request

PINS = {'lerobot_v21': '0cf864870cf29f4738d3ade893e6fd13fbd7cdb5', 'lerobot_v30': 'v0.4.2'}


def install(root):
    root = Path(root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    for name, revision in PINS.items():
        destination = root / name
        if destination.exists():
            print('Existing source directory retained:', destination)
            continue
        url = 'https://codeload.github.com/huggingface/lerobot/tar.gz/' + revision
        with tempfile.TemporaryDirectory(prefix='lerobot-source-', dir=root) as temporary:
            temporary = Path(temporary)
            archive_path = temporary / 'source.tar.gz'
            digest = hashlib.sha256()
            with urllib.request.urlopen(url, timeout=60) as response, archive_path.open('xb') as output:
                total = 0
                while True:
                    chunk = response.read(1024 * 1024)
                    if not chunk: break
                    total += len(chunk)
                    if total > 64 * 1024 * 1024: raise ValueError('Source archive exceeds download limit')
                    digest.update(chunk)
                    output.write(chunk)
            staging = temporary / 'source'
            staging.mkdir()
            with tarfile.open(archive_path, 'r:gz') as archive:
                for member in archive.getmembers():
                    parts = Path(member.name).parts[1:]
                    if not parts: continue
                    target = staging.joinpath(*parts)
                    if '..' in parts or not target.resolve().is_relative_to(staging.resolve()):
                        raise ValueError('Archive path escapes source directory')
                    if member.isdir(): target.mkdir(parents=True, exist_ok=True)
                    elif member.isfile():
                        target.parent.mkdir(parents=True, exist_ok=True)
                        with archive.extractfile(member) as source, target.open('xb') as output:
                            shutil.copyfileobj(source, output)
            (staging / '_source_pin.json').write_text(json.dumps(dict(
                repository='https://github.com/huggingface/lerobot', revision=revision,
                archive_sha256=digest.hexdigest()), indent=2))
            staging.rename(destination)
        print('Ready:', destination)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', default=str(Path(__file__).resolve().parents[1] / '.vendor'))
    args = parser.parse_args()
    install(args.root)
