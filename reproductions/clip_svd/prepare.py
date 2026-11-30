"""Build the shared SVD basis and freeze protocol identities before training."""
from .common import ROOT, prepare_base, native, read
from reproductions.paths import verify_code


def main():
    base = read(ROOT / 'configs/protocol_base.json')
    verify_code(base)
    path = prepare_base()
    digest = native.file_hash(path)
    for stage in ['svd', 'svd_lfa']:
        protocol = dict(base, stage=stage, initialization_sha256=digest)
        target = ROOT / f'configs/protocol_{stage}.json'
        if target.exists() and read(target) != protocol:
            raise ValueError('Existing SVD protocol differs; use a new workspace')
        native.atomic_json(target, protocol)
    print('SVD initialization:', path)


if __name__ == '__main__':
    main()
