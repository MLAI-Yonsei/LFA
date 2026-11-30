from .common import *
import argparse
import fcntl
import numpy as np


def main():
    parser = argparse.ArgumentParser(); parser.add_argument('--dataset', choices=DATASETS, required=True)
    parser.add_argument('--seed', type=int, choices=[1, 2, 3], required=True); args = parser.parse_args()
    assert os.environ.get('LFA_ABL', '') == '' and os.environ.get('LFA_PROMPT', '') == ''
    protocol = read(ROOT / 'configs/protocol.json')
    verify_code(protocol)
    native.validate_source()
    locks = ROOT / 'state/group_locks'; locks.mkdir(exist_ok=True)
    group_lock = (locks / f'{args.dataset}_seed{args.seed}.lock').open('a')
    fcntl.flock(group_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    folder = ROOT / f'results/{args.dataset}/seed{args.seed}'; folder.mkdir(parents=True, exist_ok=True)
    status = {'state': 'running', 'dataset': args.dataset, 'seed': args.seed,
              'gpu': os.environ.get('CUDA_VISIBLE_DEVICES', 'default'), 'pid': os.getpid(), 'started': time.time(), 'heads': 8}

    def update(**fields):
        status.update(fields, updated=time.time()); native.atomic_json(folder / 'status.json', status)
        print(json.dumps(fields), flush=True)

    try:
        if (folder / 'group_result.json').exists():
            assert read(folder / 'group_result.json')['protocol_sha256'] == native.file_hash(ROOT / 'configs/protocol.json')
            update(state='complete'); return
        update(phase='building_models')
        cfg, m, loaders, heads, initial, projections = make_group(args.dataset, args.seed)
        identity = {'dataset': args.dataset, 'seed': args.seed, 'support_hash': m['support_hash'],
                    'test_order_hash': m['test_order_hash'], 'config_hash': hashlib.sha256(cfg.dump().encode()).hexdigest(),
                    'protocol_sha256': native.file_hash(ROOT / 'configs/protocol.json'), 'clip_sha256': native.CLIP_HASH,
                    'initial_head_sha256': initial,
                    'source_projections': {tag: payload['projection_sha256'] for tag, payload in projections.items()}}
        (folder / 'config.yaml').write_text(cfg.dump())
        checkpoint = ROOT / f'checkpoints/{args.dataset}/seed{args.seed}.pt'
        journal = folder / 'epochs'; journal.mkdir(exist_ok=True)
        first = 0
        if checkpoint.exists():
            first, row = restore_group(checkpoint, heads, identity)
            native.atomic_json(journal / f'epoch_{first:03d}.json', row)
        update(phase='training', completed_epochs=first, max_epochs=cfg.OPTIM.MAX_EPOCH,
               independent_models=8, initialized_from='saved ProLIP projectors')
        train = loaders[0]
        for epoch in range(first, cfg.OPTIM.MAX_EPOCH):
            for trainer in heads.values(): trainer.set_model_mode('train')
            totals = {key: {'loss': 0., 'accuracy': 0.} for key in heads}
            order = hashlib.sha256(); first_image = None; started = time.monotonic()
            for index, batch in enumerate(train):
                order.update(batch['index'].numpy().tobytes())
                if first_image is None: first_image = hashlib.sha256(batch['img'][0].numpy().tobytes()).hexdigest()
                metrics = shared_step(heads, batch, index, len(train))
                for key, value in metrics.items():
                    totals[key]['loss'] += value['loss']; totals[key]['accuracy'] += value['acc']
                if (index + 1) % 10 == 0 or index + 1 == len(train):
                    update(phase='training', epoch=epoch + 1, batch=index + 1, batches_per_epoch=len(train),
                           completed_head_updates=epoch * len(train) * 8 + (index + 1) * 8,
                           total_head_updates=cfg.OPTIM.MAX_EPOCH * len(train) * 8,
                           elapsed_epoch_seconds=time.monotonic() - started)
            row = {'epoch': epoch + 1, 'batches': len(train), 'seconds': time.monotonic() - started,
                   'minibatch_order_sha256': order.hexdigest(), 'first_augmented_image_sha256': first_image,
                   'heads': {key: {'loss': value['loss'] / len(train), 'support_accuracy': value['accuracy'] / len(train),
                                   'lr_next': heads[key].optim.param_groups[0]['lr']} for key, value in totals.items()}}
            save_group(checkpoint, heads, epoch + 1, identity, row)
            native.atomic_json(journal / f'epoch_{epoch+1:03d}.json', row)
            update(completed_epochs=epoch + 1, epoch_seconds=row['seconds'])
        for trainer in heads.values(): trainer.set_model_mode('eval')
        update(phase='evaluating', batch=0)
        logits = {key: [] for key in heads}; targets = []; indices = []
        with torch.no_grad():
            for index, batch in enumerate(loaders[1]):
                outputs = shared_logits(heads, batch['img'].cuda())
                for key, output in outputs.items():
                    assert torch.isfinite(output).all()
                    logits[key].append(output.cpu().numpy())
                targets.append(batch['label'].numpy()); indices.append(batch['index'].numpy())
                update(phase='evaluating', batch=index + 1, batches=len(loaders[1]))
        target = np.concatenate(targets); order = np.concatenate(indices)
        assert target.tolist() == [r[1] for r in m['test']]
        assert np.array_equal(order, np.arange(len(m['test'])))
        checkpoint_sha = native.file_hash(checkpoint); results = []
        for lr in RATES:
            for variant in VARIANTS:
                key = head_key(lr, variant); out = folder / rate_tag(lr) / variant; out.mkdir(parents=True, exist_ok=True)
                scores = np.concatenate(logits[key]); predictions = scores.argmax(1)
                with (out / 'predictions.npz.tmp').open('wb') as stream:
                    np.savez_compressed(stream, logits=scores, predictions=predictions, labels=target, indices=order)
                (out / 'predictions.npz.tmp').replace(out / 'predictions.npz')
                result = {'state': 'complete', 'dataset': args.dataset, 'seed': args.seed, 'source_lr': lr,
                          'variant': variant, 'head_key': key, 'group_identity': identity,
                          'initial_head_sha256': initial[key], 'epochs': cfg.OPTIM.MAX_EPOCH,
                          'accuracy': 100 * float((predictions == target).mean()),
                          'correct': int((predictions == target).sum()), 'total': len(target),
                          'trainable_parameters': 2490368, 'validation_used': False,
                          'selection': 'fixed final native LFA epoch; no validation or test selection',
                          'checkpoint': str(checkpoint.relative_to(ROOT)), 'checkpoint_sha256': checkpoint_sha,
                          'predictions_sha256': native.file_hash(out / 'predictions.npz'), 'completed': time.time()}
                native.atomic_json(out / 'result.json', result); results.append(result)
        native.atomic_json(folder / 'group_result.json', {'state': 'complete', 'dataset': args.dataset, 'seed': args.seed,
                           'models': 8, 'protocol_sha256': identity['protocol_sha256'],
                           'checkpoint_sha256': checkpoint_sha,
                           'peak_reserved_bytes': torch.cuda.max_memory_reserved(), 'completed': time.time(),
                           'accuracies': {r['head_key']: r['accuracy'] for r in results}})
        update(state='complete', phase='complete', completed_models=8)
    except BaseException as exc:
        update(state='error', error=repr(exc)); raise


if __name__ == '__main__':
    main()
