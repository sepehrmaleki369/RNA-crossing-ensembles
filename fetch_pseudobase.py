"""Fetch the selected PseudoBase pages from the provider into a local source folder."""
import argparse
import json
from pathlib import Path
import re
import time
from urllib.request import urlopen
from zipfile import ZipFile

from analysis.provider_inputs import read_pseudobase
from analysis.references import digest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path)
    parser.add_argument('sources', type=Path)
    args = parser.parse_args()
    with ZipFile(args.archive) as bundle:
        index = json.loads(bundle.read('ISMB-2027/reference-index.json'))
    folder = args.sources / 'PseudoBase'
    folder.mkdir(parents=True, exist_ok=True)
    for name, expected in index['records']['PseudoBase']:
        if not re.fullmatch(r'PKB[0-9]{5}', name):
            raise ValueError(f'Unexpected identifier {name}')
        path = folder / (name + '.HTML')
        if path.exists() and digest(*read_pseudobase(path)) == expected:
            continue
        with urlopen('https://www.ekevanbatenburg.nl/PKBASE/' + path.name, timeout=30) as response:
            content = response.read()
        pending = path.with_suffix('.part')
        pending.write_bytes(content)
        if digest(*read_pseudobase(pending)) != expected:
            raise ValueError(f'Changed record {name}')
        pending.replace(path)
        time.sleep(1)
    print('Verified all selected PseudoBase pages.')


if __name__ == '__main__':
    main()
