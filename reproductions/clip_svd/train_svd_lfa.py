from .common import *
import argparse
import fcntl
import numpy as np


def main():
    parser = argparse.ArgumentParser(); parser.add_argument('--dataset', choices=DATASETS, required=True)
    parser.add_argument('--seed', type=int, choices=[1, 2, 3], required=True); args = parser.parse_args()
    protocol = read(ROOT / 'configs/protocol_svd_lfa.json'); protocol_sha = native.file_hash(ROOT / 'configs/protocol_svd_lfa.json')
    assert read(ROOT / 'manifests/verification_svd_lfa.json')['state'] == 'passed'
    assert (ROOT / f'results/svd/{args.dataset}/seed{args.seed}/group_result.json').exists()
    verify_code(protocol)
    locks = ROOT / 'state/locks_svd_lfa'; locks.mkdir(exist_ok=True)
    lock = (locks / f'{args.dataset}_seed{args.seed}.lock').open('a'); fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    folder = ROOT / f'results/svd_lfa/{args.dataset}/seed{args.seed}'; folder.mkdir(parents=True, exist_ok=True)
    status = {'state': 'running', 'dataset': args.dataset, 'seed': args.seed, 'gpu': os.environ.get('CUDA_VISIBLE_DEVICES', 'default'),
              'pid': os.getpid(), 'started': time.time()}
    def update(**fields):
        status.update(fields, updated=time.time()); native.atomic_json(folder / 'status.json', status); print(json.dumps(fields), flush=True)
    try:
        if (folder / 'group_result.json').exists(): update(state='complete'); return
        update(phase='building_models'); native.validate_source()
        cfg, m, loaders, heads, initial, frozen, source_sha, source_identity = make_svd_lfa_group(args.dataset, args.seed)
        identity = {'dataset': args.dataset, 'seed': args.seed, 'support_hash': m['support_hash'], 'test_order_hash': m['test_order_hash'],
                    'protocol_sha256': protocol_sha, 'source_svd_checkpoint_sha256': source_sha,
                    'source_svd_identity': source_identity, 'initial_head_sha256': initial, 'frozen_svd_backbone_sha256': frozen,
                    'config_hash': hashlib.sha256(cfg.dump().encode()).hexdigest()}
        first_head = heads['full']; eval_loader = test_loader(cfg, m)
        bypass_path = folder / 'svd_bypass_verification.json'
        checkpoint = ROOT / f'checkpoints/svd_lfa/{args.dataset}/seed{args.seed}.pt'
        first = 0
        if checkpoint.exists(): first, _ = restore_group(checkpoint, heads, identity)
        if not bypass_path.exists():
            rng = native.rng_state(); first_head.set_model_mode('eval'); collected = []
            with np.load(ROOT / f'results/svd/{args.dataset}/seed{args.seed}/predictions.npz') as z:
                baseline_logits = z['logits']; baseline_predictions = z['predictions']
            offset = 0
            with torch.no_grad():
                for index, batch in enumerate(eval_loader):
                    first_head.model.image_encoder(batch['img'].cuda())
                    score = first_head.model.image_encoder.frozen_adapted.source_logits()
                    actual = score.cpu().numpy()
                    assert np.array_equal(actual, baseline_logits[offset:offset + len(actual)]), 'source SVD logits changed'
                    offset += len(actual)
                    collected.append(score.argmax(1).cpu().numpy()); update(phase='verifying_svd_bypass', batch=index + 1, batches=len(eval_loader))
            assert offset == len(baseline_logits) and np.array_equal(np.concatenate(collected), baseline_predictions)
            del baseline_logits, baseline_predictions
            native.restore_rng(rng)
            native.atomic_json(bypass_path, {'state': 'passed', 'prediction_mismatches': 0, 'logits_bitwise_source': True,
                               'source_checkpoint_sha256': source_sha,
                               'protocol_sha256': protocol_sha, 'completed': time.time()})
        else:
            saved = read(bypass_path); assert saved['source_checkpoint_sha256'] == source_sha and saved['protocol_sha256'] == protocol_sha
        journal = folder / 'epochs'; journal.mkdir(exist_ok=True)
        if checkpoint.exists():
            saved = torch.load(checkpoint, map_location='cpu', weights_only=False)
            native.atomic_json(journal / f'epoch_{first:03d}.json', saved['epoch_record']); del saved
        update(phase='training', completed_epochs=first, max_epochs=cfg.OPTIM.MAX_EPOCH)
        train = loaders[0]
        for epoch in range(first, cfg.OPTIM.MAX_EPOCH):
            for trainer in heads.values(): trainer.set_model_mode('train')
            started = time.monotonic(); totals = {v: {'loss': 0., 'accuracy': 0.} for v in VARIANTS}; order_hash = hashlib.sha256(); image_hash = None
            for index, batch in enumerate(train):
                order_hash.update(batch['index'].numpy().tobytes())
                if image_hash is None: image_hash = tensor_hash(batch['img'][0])
                metrics = shared_step(heads, batch, index, len(train))
                for variant, values in metrics.items(): totals[variant]['loss'] += values['loss']; totals[variant]['accuracy'] += values['acc']
                if (index + 1) % 10 == 0 or index + 1 == len(train):
                    update(epoch=epoch + 1, batch=index + 1, batches_per_epoch=len(train),
                           completed_head_updates=2 * (epoch * len(train) + index + 1), total_head_updates=2 * cfg.OPTIM.MAX_EPOCH * len(train))
            for trainer in heads.values():
                wrapper = trainer.model.image_encoder.frozen_adapted
                assert not wrapper.training and not wrapper.visual.training
                assert all(not p.requires_grad and p.grad is None for p in wrapper.parameters())
            row = {'epoch': epoch + 1, 'batches': len(train), 'seconds': time.monotonic() - started,
                   'minibatch_order_sha256': order_hash.hexdigest(), 'first_augmented_image_sha256': image_hash,
                   'heads': {v: {'loss': x['loss'] / len(train), 'support_accuracy': x['accuracy'] / len(train),
                                  'lr_next': heads[v].optim.param_groups[0]['lr']} for v, x in totals.items()}}
            save_group(checkpoint, heads, epoch + 1, identity, row); native.atomic_json(journal / f'epoch_{epoch+1:03d}.json', row)
            update(completed_epochs=epoch + 1, epoch_seconds=row['seconds'])
        for variant, trainer in heads.items():
            assert state_hash(trainer.model.image_encoder.frozen_adapted.state_dict()) == frozen[variant]
            trainer.set_model_mode('eval')
        assert native.file_hash(ROOT / f'checkpoints/svd/{args.dataset}/seed{args.seed}.pt') == source_sha
        update(phase='evaluating'); logits = {v: [] for v in VARIANTS}; labels = []; indices = []
        for index, batch in enumerate(eval_loader):
            outputs = shared_logits(heads, batch['img'].cuda())
            for variant in VARIANTS: logits[variant].append(outputs[variant].cpu().numpy())
            labels.append(batch['label'].numpy()); indices.append(batch['index'].numpy()); update(batch=index + 1, batches=len(eval_loader))
        target = np.concatenate(labels); order = np.concatenate(indices)
        assert target.tolist() == [r[1] for r in m['test']] and np.array_equal(order, np.arange(len(target)))
        checkpoint_sha = native.file_hash(checkpoint); results = []
        for variant in VARIANTS:
            out = folder / variant; out.mkdir(exist_ok=True); score = np.concatenate(logits[variant]); pred = score.argmax(1)
            assert np.isfinite(score).all()
            with (out / 'predictions.npz.tmp').open('wb') as stream: np.savez_compressed(stream, logits=score, predictions=pred, labels=target, indices=order)
            (out / 'predictions.npz.tmp').replace(out / 'predictions.npz')
            result = {'state': 'complete', 'dataset': args.dataset, 'seed': args.seed, 'variant': variant, 'identity': identity,
                      'accuracy': 100 * float((pred == target).mean()), 'correct': int((pred == target).sum()), 'total': len(target),
                      'epochs': cfg.OPTIM.MAX_EPOCH, 'trainable_parameters': 2490368, 'frozen_svd_unchanged': True,
                      'checkpoint_sha256': checkpoint_sha, 'predictions_sha256': native.file_hash(out / 'predictions.npz'),
                      'validation_used': False, 'completed': time.time()}
            native.atomic_json(out / 'result.json', result); results.append(result)
        native.atomic_json(folder / 'group_result.json', {'state': 'complete', 'models': 2, 'protocol_sha256': protocol_sha,
                           'accuracies': {x['variant']: x['accuracy'] for x in results}, 'completed': time.time()})
        update(state='complete', phase='complete', completed_models=2)
    except BaseException as exc:
        update(state='error', error=repr(exc)); raise


if __name__ == '__main__': main()
